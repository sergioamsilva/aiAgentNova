"""Step 1: Basic LLM Call via OpenRouter

a.k.a. "Hello World, but the World talks back"

Demonstrates:
- Loading API keys from .env (because hardcoding secrets is a career-limiting move)
- Creating an OpenAI client pointed at OpenRouter
- Making a simple chat completion request
"""

import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables — the vault of secrets
load_dotenv()

# Point the OpenAI SDK at OpenRouter — GPS recalculated
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# Our first conversation with an AI — spoiler: it won't ask to borrow money
response = client.chat.completions.create(
    model="anthropic/claude-sonnet-4",
    messages=[
        {"role": "user", "content": "What is an AI agent? Explain in 2 sentences."}
    ],
)

# Moment of truth: will it be poetry or will it be garbage?
print(response.choices[0].message.content)
