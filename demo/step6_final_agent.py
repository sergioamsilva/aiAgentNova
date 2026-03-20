"""Step 6: Final Polished Weather Agent

a.k.a. "It's alive!" — the complete, production-ready version (almost)

The complete agent combining all previous steps:
- OpenRouter LLM calls via OpenAI SDK (the bridge between worlds)
- Tool definitions and Open-Meteo weather API (free — the best price)
- Agent loop with tool dispatch (the heart that never stops)
- Conversation memory with sliding window (selective memory, like all of us)
- Error handling, retries, and guardrails (parachute included)
- CLI --model flag to switch models live (because monogamy with LLMs is overrated)

Usage:
    python step6_final_agent.py
    python step6_final_agent.py --model openai/gpt-4.1
    python step6_final_agent.py --model meta-llama/llama-4-scout
"""

import os
import json
import time
import argparse
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# --- Configuration (the knobs you can turn without breaking anything) ---

DEFAULT_MODEL = "anthropic/claude-sonnet-4"
MAX_HISTORY = 20       # Messages in history — any more and the bill will hurt
MAX_ITERATIONS = 10    # Max iterations — prevents the agent from having an existential crisis
MAX_RETRIES = 3        # Retry attempts — 3 strikes and you're out

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

SYSTEM_PROMPT = """\
You are a helpful weather assistant. You can look up current weather conditions \
and forecasts for any city in the world.

Guidelines:
- Use the provided tools to get real weather data — never make up weather information.
- If a tool returns an error, explain the issue clearly and suggest alternatives.
- You can remember context from the conversation — resolve references like \
"that city" or "what about tomorrow?" from history.
- Present weather data in a friendly, readable format.
- When comparing cities, use a clear side-by-side format.
"""

# --- Weather codes (the final and definitive version, we promise) ---

WEATHER_CODES = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "fog", 48: "depositing rime fog",
    51: "light drizzle", 53: "moderate drizzle", 55: "dense drizzle",
    61: "slight rain", 63: "moderate rain", 65: "heavy rain",
    71: "slight snow", 73: "moderate snow", 75: "heavy snow",
    80: "slight rain showers", 81: "moderate rain showers", 82: "violent rain showers",
    95: "thunderstorm", 96: "thunderstorm with slight hail", 99: "thunderstorm with heavy hail",
}


def weather_description(code: int) -> str:
    return WEATHER_CODES.get(code, f"unknown ({code})")


# --- Tool Schemas (the contract between us and the LLM — it asks, we deliver) ---

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather for a city. Returns temperature, humidity, wind speed, and conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Tokyo' or 'Paris'"},
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_forecast",
            "description": "Get a 5-day weather forecast for a city. Returns daily high/low temperatures, conditions, and wind speed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Tokyo' or 'Paris'"},
                },
                "required": ["city"],
            },
        },
    },
]

# --- Weather API Functions (the real heroes of this story) ---


def geocode(city: str) -> dict:
    """Translates 'Lisbon' into numbers a satellite can understand."""
    resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en"},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("results"):
        raise ValueError(f"City not found: '{city}'")
    r = data["results"][0]
    return {"name": r["name"], "latitude": r["latitude"], "longitude": r["longitude"], "country": r.get("country", "")}


def get_current_weather(city: str) -> str:
    """The digital equivalent of sticking your head out the window."""
    geo = geocode(city)
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        },
        timeout=10,
    )
    resp.raise_for_status()
    c = resp.json()["current"]
    return json.dumps({
        "city": geo["name"],
        "country": geo["country"],
        "temperature": c["temperature_2m"],
        "feels_like": c["apparent_temperature"],
        "humidity": c["relative_humidity_2m"],
        "description": weather_description(c["weather_code"]),
        "wind_speed": c["wind_speed_10m"],
        "units": "metric",
    })


def get_forecast(city: str) -> str:
    """5-day forecast — weather spoilers, basically."""
    geo = geocode(city)
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": geo["latitude"],
            "longitude": geo["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,weather_code,wind_speed_10m_max",
            "timezone": "auto",
            "forecast_days": 5,
        },
        timeout=10,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    forecasts = [
        {
            "date": daily["time"][i],
            "temp_max": daily["temperature_2m_max"][i],
            "temp_min": daily["temperature_2m_min"][i],
            "description": weather_description(daily["weather_code"][i]),
            "wind_speed_max": daily["wind_speed_10m_max"][i],
        }
        for i in range(len(daily["time"]))
    ]
    return json.dumps({"city": geo["name"], "country": geo["country"], "forecasts": forecasts, "units": "metric"})


TOOL_FUNCTIONS = {
    "get_current_weather": get_current_weather,
    "get_forecast": get_forecast,
}

# --- Helper Functions (the backstage crew) ---


def call_llm(messages: list, model: str) -> object:
    """Call the LLM with retry — because persistence is a virtue (up to 3 times)."""
    for attempt in range(MAX_RETRIES):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools,
            )
        except Exception as e:
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt
            print(f"  ⚠️  API error (attempt {attempt + 1}/{MAX_RETRIES}): {e}")
            print(f"  ⏳ Retrying in {wait}s...")
            time.sleep(wait)


def execute_tool(name: str, raw_arguments: str) -> str:
    """Execute tools with more checks than an international airport."""
    if name not in TOOL_FUNCTIONS:
        return json.dumps({"error": f"Unknown tool: '{name}'. Available: {list(TOOL_FUNCTIONS.keys())}"})

    try:
        args = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON arguments: {e}"})

    if "city" not in args:
        return json.dumps({"error": "Missing required argument: 'city'"})

    try:
        return TOOL_FUNCTIONS[name](**args)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except requests.exceptions.HTTPError as e:
        return json.dumps({"error": f"Weather API error: {e}"})
    except requests.exceptions.Timeout:
        return json.dumps({"error": "Weather API timed out. Please try again."})
    except Exception as e:
        return json.dumps({"error": f"Tool execution failed: {e}"})


# --- Agent Class (Frankenstein's monster — all the pieces stitched together) ---


class WeatherAgent:
    """The final agent: memory, tools, error handling, and a healthy ego."""

    def __init__(self, model: str = DEFAULT_MODEL):
        self.model = model
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _trim_history(self):
        """KonMari the history — if it doesn't spark joy (or save tokens), out it goes."""
        if len(self.messages) > MAX_HISTORY + 1:
            self.messages = [self.messages[0]] + self.messages[-(MAX_HISTORY):]

    def chat(self, user_input: str) -> str:
        """The main method — where the magic happens (and the bugs hide)."""
        self.messages.append({"role": "user", "content": user_input})
        self._trim_history()

        for iteration in range(MAX_ITERATIONS):
            response = call_llm(self.messages, self.model)
            message = response.choices[0].message

            if not message.tool_calls:
                self.messages.append({"role": "assistant", "content": message.content})
                return message.content

            self.messages.append(message)

            for tool_call in message.tool_calls:
                print(f"  🔧 Calling {tool_call.function.name}({tool_call.function.arguments})")
                result = execute_tool(tool_call.function.name, tool_call.function.arguments)

                if "error" in result:
                    try:
                        print(f"  ❌ Error: {json.loads(result)['error']}")
                    except json.JSONDecodeError:
                        pass

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        # If we got here, the agent is stuck in a loop — time to cut the cord
        return "I've reached the maximum number of steps. Please try rephrasing your question."


# --- CLI Entry Point (the front door to this brave new world) ---


def main():
    parser = argparse.ArgumentParser(description="Weather Agent powered by OpenRouter")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"Model to use (default: {DEFAULT_MODEL}). Examples: openai/gpt-4.1, meta-llama/llama-4-scout",
    )
    args = parser.parse_args()

    agent = WeatherAgent(model=args.model)

    print(f"🌤️  Weather Agent")
    print(f"   Model: {args.model}")
    print(f"   Type 'quit' to exit, 'model <name>' to switch models")
    print("-" * 50)

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Hot-swap models at runtime — because we can
        if user_input.lower().startswith("model "):
            new_model = user_input[6:].strip()
            agent.model = new_model
            print(f"  ✅ Switched to model: {new_model}")
            continue

        try:
            response = agent.chat(user_input)
            print(f"\nAgent: {response}")
        except Exception as e:
            # The apocalypse — if we got here, pray to the uptime gods
            print(f"\n❌ Fatal error: {e}")
            print("The agent encountered an unrecoverable error. Please try again.")


if __name__ == "__main__":
    main()
