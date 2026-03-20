```
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║   🤖  B U I L D I N G   A I   A G E N T S                   ║
    ║       F R O M   S C R A T C H                                ║
    ║                                                              ║
    ║       "Because copy-pasting from ChatGPT                     ║
    ║        doesn't count as building an agent"                   ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝

         ┌─────────┐    ┌─────────┐    ┌─────────┐
         │  Human  │───▶│   LLM   │───▶│  Tool   │
         │ "What's │    │ "I need │    │ *calls  │
         │  the    │    │  to use │    │  actual │
         │weather?"│    │ a tool" │    │  API*   │
         └─────────┘    └────┬────┘    └────┬────┘
                             │              │
                             ◀──────────────┘
                          "Here's your answer,
                           you're welcome"
```

# Building AI Agents from Scratch

A 3-hour hands-on workshop for developers covering the fundamentals of building AI agents with tool calling. You'll go from "hello world but the world talks back" to a fully functional agent that actually does things — no smoke, no mirrors, just Python and a dream.

> **Warning:** Side effects may include an uncontrollable urge to give every script a `while True` loop and call it "autonomous."

## Project Structure

```
agentDemo/
├── README.md                 ← you are here (congratulations)
├── .env.example
├── .gitignore
├── slides/
│   ├── index.html            # Reveal.js presentation (~45 slides)
│   └── css/custom.css
└── demo/
    ├── requirements.txt      # the usual suspects
    ├── .env.example           # secrets go here (not in git, please)
    ├── step1_basic_call.py          # 🐣 baby's first API call
    ├── step2_tools_definition.py    # 🔧 teaching the LLM to use tools
    ├── step3_agent_loop.py          # 🔄 the hamster wheel of productivity
    ├── step4_memory.py              # 🧠 Dory in reverse
    ├── step5_error_handling.py      # 🛡️ Murphy's Law Edition
    └── step6_final_agent.py         # 🧟 it's alive!
```

## Prerequisites

- Python 3.10+ (if you're still on 2.7, we need to talk)
- An OpenRouter API key (free tier available — many models work without adding credits)

No other API keys are needed. The weather API (Open-Meteo) is completely free with no registration. Yes, free. No, it's not a trap.

## Quick Start

```bash
# Clone and enter the project
git clone <repo-url>
cd agentDemo

# Create a virtual environment (because we're civilized)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies (3 packages, not 847)
pip install -r demo/requirements.txt

# Set up your API key (the ONE secret you need)
cp demo/.env.example demo/.env
# Edit demo/.env and add your OpenRouter API key

# Run each step in order — resist the urge to skip to step 6:
python demo/step1_basic_call.py
python demo/step2_tools_definition.py
python demo/step3_agent_loop.py
python demo/step4_memory.py
python demo/step5_error_handling.py
python demo/step6_final_agent.py
```

## API Keys

### OpenRouter

1. Create an account at [openrouter.ai](https://openrouter.ai).
2. Navigate to the API Keys section in your dashboard.
3. Generate a new key and copy it into your `.env` file as `OPENROUTER_API_KEY`.
4. Free models are available (look for models with the `:free` suffix). You can start building without adding any credits.

> **Pro tip:** Don't hardcode your API key in the source code. We've all done it. We've all regretted it.

### Open-Meteo (Weather API)

No setup needed. Open-Meteo is a free, open-source weather API that requires no API key and no registration. It is used in steps 2-6 as the agent's tool. It's the friend who never asks you to pay for dinner.

## Demo Steps

```
  Step 1          Step 2          Step 3          Step 4          Step 5          Step 6
 ┌──────┐       ┌──────┐       ┌──────┐       ┌──────┐       ┌──────┐       ┌──────┐
 │ 🐣   │──────▶│ 🔧   │──────▶│ 🔄   │──────▶│ 🧠   │──────▶│ 🛡️   │──────▶│ 🧟   │
 │Hello │       │Tools │       │Agent │       │Memory│       │Error │       │Final │
 │World │       │      │       │ Loop │       │      │       │Guard │       │Agent │
 └──────┘       └──────┘       └──────┘       └──────┘       └──────┘       └──────┘
  "does it       "it has        "it can        "it              "it            "it
   talk?"        hands!"        think!"     remembers!"     doesn't die!"   LIVES!"
```

| Step | File | What You'll Build |
|------|------|-------------------|
| 1 | `step1_basic_call.py` | Your first LLM API call — proof that it talks back |
| 2 | `step2_tools_definition.py` | Give the LLM hands — define tools it can ask you to run |
| 3 | `step3_agent_loop.py` | The core loop — ask, execute, repeat (the productive hamster wheel) |
| 4 | `step4_memory.py` | Conversation memory — so it stops asking "which city?" every turn |
| 5 | `step5_error_handling.py` | Error handling — because Murphy was an optimist |
| 6 | `step6_final_agent.py` | Everything combined — Frankenstein's monster, fully assembled |

## Running the Slides

Open `slides/index.html` directly in your browser. The presentation uses Reveal.js loaded via CDN, so no build step or local server is required — just an internet connection on first load.

## Tech Stack

- **Python** — core language for all demo code (the lingua franca of AI)
- **OpenAI SDK** — client library for LLM API calls (yes, even for non-OpenAI models)
- **OpenRouter** — LLM API gateway, like a food court for language models
- **Open-Meteo** — free weather API, the unsung hero of this workshop
- **Reveal.js** — slide framework (CDN-loaded, zero config, maximum slides)

```
    ┌─────────────────────────────────────────────────┐
    │                                                 │
    │   "Any sufficiently advanced agent is           │
    │    indistinguishable from a developer           │
    │    who forgot to close the while loop."         │
    │                                                 │
    │                        — Definitely not Clarke  │
    │                                                 │
    └─────────────────────────────────────────────────┘
```
