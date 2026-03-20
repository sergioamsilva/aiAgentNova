"""Step 5: Error Handling & Guardrails

a.k.a. "Murphy's Law Edition — everything that can go wrong, will go wrong"

Demonstrates:
- try/except around tool execution — errors go back as results, not as explosions
- Unknown tool name guard (no, LLM, "get_lottery_numbers" does not exist)
- Argument validation (yes, we need the city name — we're not psychic)
- Max iterations safety (prevents infinite loops — every developer's nightmare)
- API retry with exponential backoff (politely insisting)
"""

import os
import json
import time
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# --- Weather codes (bulletproof edition) ---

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


# --- Tool Schemas ---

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

# --- Weather functions (now with seatbelts) ---


def geocode(city: str) -> dict:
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
    geo = geocode(city)
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": geo["latitude"], "longitude": geo["longitude"],
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
        },
        timeout=10,
    )
    resp.raise_for_status()
    c = resp.json()["current"]
    return json.dumps({
        "city": geo["name"], "country": geo["country"],
        "temperature": c["temperature_2m"], "feels_like": c["apparent_temperature"],
        "humidity": c["relative_humidity_2m"], "description": weather_description(c["weather_code"]),
        "wind_speed": c["wind_speed_10m"], "units": "metric",
    })


def get_forecast(city: str) -> str:
    geo = geocode(city)
    resp = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": geo["latitude"], "longitude": geo["longitude"],
            "daily": "temperature_2m_max,temperature_2m_min,weather_code,wind_speed_10m_max",
            "timezone": "auto", "forecast_days": 5,
        },
        timeout=10,
    )
    resp.raise_for_status()
    daily = resp.json()["daily"]
    forecasts = [
        {"date": daily["time"][i], "temp_max": daily["temperature_2m_max"][i],
         "temp_min": daily["temperature_2m_min"][i],
         "description": weather_description(daily["weather_code"][i]),
         "wind_speed_max": daily["wind_speed_10m_max"][i]}
        for i in range(len(daily["time"]))
    ]
    return json.dumps({"city": geo["name"], "country": geo["country"], "forecasts": forecasts, "units": "metric"})


TOOL_FUNCTIONS = {
    "get_current_weather": get_current_weather,
    "get_forecast": get_forecast,
}

SYSTEM_PROMPT = (
    "You are a helpful weather assistant. Use the provided tools to answer weather questions. "
    "You can remember context from earlier in the conversation. "
    "If a tool returns an error, explain the issue to the user and suggest alternatives."
)

MAX_HISTORY = 20
MAX_ITERATIONS = 10  # Emergency brake — if we hit this, something's very wrong


def call_llm_with_retry(messages, max_retries=3):
    """Call the LLM with exponential backoff — because sometimes the API needs a coffee break."""
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(
                model="anthropic/claude-sonnet-4",
                messages=messages,
                tools=tools,
            )
        except Exception as e:
            if attempt == max_retries - 1:
                raise  # Ok, we give up. Even patience has limits.
            wait = 2 ** attempt
            print(f"  ⚠️  API error (attempt {attempt + 1}/{max_retries}): {e}")
            print(f"  ⏳ Retrying in {wait}s...")
            time.sleep(wait)


def execute_tool(name: str, raw_arguments: str) -> str:
    """Execute a tool call with validation and error handling.
    Basically the bouncer at the club — checks everything before letting you in."""

    # Guard: unknown tool — the LLM invented a tool that doesn't exist
    if name not in TOOL_FUNCTIONS:
        return json.dumps({"error": f"Unknown tool: '{name}'. Available tools: {list(TOOL_FUNCTIONS.keys())}"})

    # Try to parse the arguments — invalid JSON is more common than you'd think
    try:
        args = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        return json.dumps({"error": f"Invalid JSON arguments: {e}"})

    # Validate we have a city — we're not mind readers
    if "city" not in args:
        return json.dumps({"error": "Missing required argument: 'city'"})

    # Execute with a safety net — every possible error gets its own catch
    try:
        return TOOL_FUNCTIONS[name](**args)
    except ValueError as e:
        return json.dumps({"error": str(e)})
    except requests.exceptions.HTTPError as e:
        return json.dumps({"error": f"Weather API error: {e}"})
    except requests.exceptions.Timeout:
        return json.dumps({"error": "Weather API timed out. Please try again."})
    except Exception as e:
        # The catch-all — for the errors we didn't even imagine
        return json.dumps({"error": f"Tool execution failed: {e}"})


class WeatherAgent:
    """Weather agent now armored — survives almost anything."""

    def __init__(self):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _trim_history(self):
        if len(self.messages) > MAX_HISTORY + 1:
            self.messages = [self.messages[0]] + self.messages[-(MAX_HISTORY):]

    def chat(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})
        self._trim_history()

        for iteration in range(MAX_ITERATIONS):
            response = call_llm_with_retry(self.messages)
            message = response.choices[0].message

            if not message.tool_calls:
                self.messages.append({"role": "assistant", "content": message.content})
                return message.content

            self.messages.append(message)

            for tool_call in message.tool_calls:
                print(f"  🔧 Calling {tool_call.function.name}({tool_call.function.arguments})")
                result = execute_tool(tool_call.function.name, tool_call.function.arguments)

                if "error" in result:
                    print(f"  ❌ Error: {json.loads(result)['error']}")

                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            # If we got here, the agent was chasing its own tail like a confused dog
            return "I've reached the maximum number of steps. Please try rephrasing your question."


# --- Interactive chat with armor on ---

if __name__ == "__main__":
    agent = WeatherAgent()
    print("Weather Agent with Error Handling (type 'quit' to exit)")
    print("-" * 50)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        try:
            response = agent.chat(user_input)
            print(f"\nAgent: {response}")
        except Exception as e:
            # The last resort — if this fires, it's time to call a human
            print(f"\n❌ Fatal error: {e}")
            print("The agent encountered an unrecoverable error. Please try again.")
