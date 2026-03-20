"""Step 4: Agent with Conversation Memory

a.k.a. "Dory in reverse — this fish remembers everything"

Demonstrates:
- Refactoring to a WeatherAgent class (we got fancy)
- Persistent conversation history across turns (elephant memory)
- Sliding window to manage token budget (because memory costs money)
- Multi-turn conversations where context carries forward
"""

import os
import json
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# --- Weather codes (the Rosetta Stone of meteorology) ---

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


# --- Tool Schemas (the menu, version 3.0) ---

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

# --- Weather functions (the intern who fetches the data) ---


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
    "You can remember context from earlier in the conversation — if the user refers to "
    "'that city' or 'tomorrow', use the conversation history to resolve the reference."
)

# History message limit — any more than this and the API bill hurts worse than a hailstorm
MAX_HISTORY = 20


class WeatherAgent:
    """Weather agent with memory — finally, context between messages!"""

    def __init__(self):
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def _trim_history(self):
        """Sliding window: keep the system prompt + last N messages.
        Marie Kondo style — if it doesn't fit, it doesn't spark joy."""
        if len(self.messages) > MAX_HISTORY + 1:
            self.messages = [self.messages[0]] + self.messages[-(MAX_HISTORY):]

    def chat(self, user_input: str) -> str:
        """Process one user message. The loop that never sleeps."""
        self.messages.append({"role": "user", "content": user_input})
        self._trim_history()

        while True:
            response = client.chat.completions.create(
                model="anthropic/claude-sonnet-4",
                messages=self.messages,
                tools=tools,
            )
            message = response.choices[0].message

            # No tool calls = final answer. The LLM did its homework.
            if not message.tool_calls:
                self.messages.append({"role": "assistant", "content": message.content})
                return message.content

            self.messages.append(message)

            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                print(f"  🔧 Calling {func_name}({func_args})")

                result = TOOL_FUNCTIONS[func_name](**func_args)
                self.messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })


# --- Interactive chat: now you can have a real conversation ---

if __name__ == "__main__":
    agent = WeatherAgent()
    print("Weather Agent (type 'quit' to exit)")
    print("-" * 40)

    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not user_input:
            continue

        response = agent.chat(user_input)
        print(f"\nAgent: {response}")
