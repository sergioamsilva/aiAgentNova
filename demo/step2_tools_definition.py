"""Step 2: Tool Definitions + Weather API Functions

a.k.a. "Teaching the LLM to look out the window (digitally)"

Demonstrates:
- Defining tool schemas in JSON Schema format (the restaurant menu for the AI)
- Calling Open-Meteo API (free, because good weather has no price)
- Sending tools to the LLM and executing the tool call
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

# --- Weather code descriptions ---
# Because "weather_code: 3" helps nobody decide whether to bring an umbrella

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
# The "menu" we hand to the LLM — it picks the dish, we do the cooking

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_current_weather",
            "description": "Get the current weather for a city. Returns temperature, humidity, wind speed, and conditions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Tokyo' or 'Paris'",
                    },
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
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Tokyo' or 'Paris'",
                    },
                },
                "required": ["city"],
            },
        },
    },
]

# --- Geocoding: from city name to coordinates ---
# Because the LLM knows Paris exists, but has no clue where it is (lat/lon)


def geocode(city: str) -> dict:
    """Figure out where on Earth this city actually is."""
    resp = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en"},
        timeout=10,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("results"):
        raise ValueError(f"City not found: '{city}'")
    result = data["results"][0]
    return {
        "name": result["name"],
        "latitude": result["latitude"],
        "longitude": result["longitude"],
        "country": result.get("country", ""),
    }


# --- Weather API Functions ---
# The heavy lifting — fetching data while the LLM sits on the couch


def get_current_weather(city: str) -> str:
    """Go peek at the weather outside (via API, of course — we don't have a window)."""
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
    current = resp.json()["current"]
    return json.dumps({
        "city": geo["name"],
        "country": geo["country"],
        "temperature": current["temperature_2m"],
        "feels_like": current["apparent_temperature"],
        "humidity": current["relative_humidity_2m"],
        "description": weather_description(current["weather_code"]),
        "wind_speed": current["wind_speed_10m"],
        "units": "metric",
    })


def get_forecast(city: str) -> str:
    """5-day forecast — more reliable than a horoscope, less reliable than your grandma."""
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
    forecasts = []
    for i in range(len(daily["time"])):
        forecasts.append({
            "date": daily["time"][i],
            "temp_max": daily["temperature_2m_max"][i],
            "temp_min": daily["temperature_2m_min"][i],
            "description": weather_description(daily["weather_code"][i]),
            "wind_speed_max": daily["wind_speed_10m_max"][i],
        })
    return json.dumps({"city": geo["name"], "country": geo["country"], "forecasts": forecasts, "units": "metric"})


# --- Time to watch the magic happen ---
# We ask the LLM about the weather and this time it can actually answer

if __name__ == "__main__":
    messages = [
        {"role": "user", "content": "What's the weather like in London?"}
    ]

    response = client.chat.completions.create(
        model="anthropic/claude-sonnet-4",
        messages=messages,
        tools=tools,
    )

    message = response.choices[0].message

    if message.tool_calls:
        for tc in message.tool_calls:
            print("Tool call requested:")
            print(f"  Function: {tc.function.name}")
            print(f"  Arguments: {tc.function.arguments}")
            print(f"  Tool Call ID: {tc.id}")

            # Execute the tool call — we are the LLM's arms and legs
            func_args = json.loads(tc.function.arguments)
            TOOL_FUNCTIONS = {
                "get_current_weather": get_current_weather,
                "get_forecast": get_forecast,
            }
            result = TOOL_FUNCTIONS[tc.function.name](**func_args)
            data = json.loads(result)

            print(f"\nRaw weather API result:")
            print(f"  Temperature: {data['temperature']}C, Conditions: {data['description']}, Humidity: {data['humidity']}%")
    else:
        # If the LLM didn't request any tools, something went wrong (or it's being stubborn)
        print(f"Content: {message.content}")
