"""Step 3: The Agent Loop

a.k.a. "The hamster wheel — but productive"

Demonstrates:
- Tool dispatch: mapping tool names to Python functions (the switchboard operator)
- The core agent loop: call LLM -> check for tool_calls -> execute -> append results -> repeat
- Handles both single and parallel tool calls (multitasking, like an octopus)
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

# --- Weather codes (yes, again — DRY is for step 6) ---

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


# --- Tool Schemas (the instruction manual for the LLM) ---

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

# --- Functions that do the dirty work ---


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


# --- Tool Dispatch ---
# The receptionist who routes each call to the right department

TOOL_FUNCTIONS = {
    "get_current_weather": get_current_weather,
    "get_forecast": get_forecast,
}


def dispatch_tool(name: str, args: dict) -> str:
    """Takes the LLM's order and calls the right function. Like Uber Eats, but for data."""
    func = TOOL_FUNCTIONS[name]
    return func(**args)


# --- Agent Loop ---
# The heart of the agent: a while True that, for once in your life, is intentional


def run_agent(user_input: str) -> str:
    """Run the agent loop: ask -> tool call -> execute -> repeat until we have an answer."""
    messages = [
        {"role": "system", "content": "You are a helpful weather assistant. Use the provided tools to answer weather questions."},
        {"role": "user", "content": user_input},
    ]

    while True:
        response = client.chat.completions.create(
            model="anthropic/claude-sonnet-4",
            messages=messages,
            tools=tools,
        )
        message = response.choices[0].message

        # No tool calls? The LLM decided it knows enough. Final answer!
        if not message.tool_calls:
            return message.content

        # Append the assistant message (with tool requests) to history
        messages.append(message)

        # Execute each tool call — the LLM asks, we obey (for now...)
        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"  🔧 Calling {func_name}({func_args})")
            result = dispatch_tool(func_name, func_args)

            # Feed the result back to the LLM as a "tool" message
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })


# --- Main: time to take this machine for a spin ---

if __name__ == "__main__":
    print("=== Single tool call ===")
    answer = run_agent("What's the weather in Tokyo?")
    print(f"\n{answer}\n")

    # Now the multitasking test — two requests at once, can it handle the pressure?
    print("=== Parallel tool calls ===")
    answer = run_agent("Compare the weather in London and New York right now.")
    print(f"\n{answer}")
