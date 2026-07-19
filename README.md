# NVIDIA-Powered Research Agent

A Python AI agent that researches a topic on the web, pulls a summary from
Wikipedia, and returns a structured, cited response. Built with LangChain
and running on an NVIDIA-hosted LLM (via NIM) instead of OpenAI.

## What it does

Give the agent a research topic, and it will:

1. Decide which tools it needs (web search, Wikipedia, or both)
2. Gather information using those tools
3. Return a structured answer with a topic, summary, source list, and a
   record of which tools it used
4. Optionally save that output to a text file for later reference

## Tech stack

- **LangChain** (`langchain-classic` for agent construction) — orchestrates
  the agent's reasoning and tool use
- **NVIDIA NIM** (`ChatNVIDIA`, model: `meta/llama-3.3-70b-instruct`) — the
  language model powering the agent's decisions, run in non-streaming mode
  for reliability
- **DuckDuckGo Search** (via the `ddgs` package) — general web search tool
- **Wikipedia** — a small custom tool that queries Wikipedia's API directly
  (with a proper User-Agent header), rather than the unmaintained
  `wikipedia` PyPI package, which is currently broken against Wikipedia's
  API
- **Pydantic** — enforces a consistent, structured shape for the agent's
  final answer

## Project files

| File | Purpose |
|---|---|
| `main.py` | Sets up the model, prompt, output format, and agent loop |
| `tools.py` | Defines the search, Wikipedia, and save-to-file tools |
| `requirements.txt` | Python dependencies |
| `.env` | Holds the NVIDIA API key (not committed to version control) |

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create a file named `.env` in this same folder, containing:
   ```
   NVIDIA_API_KEY=nvapi-xxxxxxxx
   ```
   Get a key at https://build.nvidia.com if you don't have one yet.

## Running it

```bash
python main.py
```

You'll be prompted:
```
What can I help you with?
```

Type a research topic and hit enter. The agent will search, check
Wikipedia if useful, and print a structured response like:

```
topic='...' summary='...' sources=['...'] tools_used=['search', 'wikipedia']
```

## Known quirks / why the code looks the way it does

- **`langchain_classic`, not `langchain`, for agent building.** LangChain
  1.0 moved `create_tool_calling_agent` and `AgentExecutor` out of the main
  package. Import them from `langchain_classic.agents`.
- **`Tool` comes from `langchain_core.tools`,** not `langchain.tools` —
  another casualty of the same 1.0 restructuring.
- **`ddgs`, not `duckduckgo-search`,** is the current package name for
  DuckDuckGo search support.
- **The Wikipedia tool is custom-built**, not LangChain's built-in
  `WikipediaQueryRun`/`WikipediaAPIWrapper`. The underlying `wikipedia`
  package doesn't send a User-Agent header, which Wikipedia's servers now
  reject — causing a `JSONDecodeError`. The custom tool in `tools.py` calls
  Wikipedia's API directly instead.
- **`disable_streaming=True`** is set on `ChatNVIDIA`. Without it, the
  agent's internal `.stream()` calls could hang and time out against the
  NVIDIA endpoint; disabling streaming forces plain request/response calls,
  which are more reliable here.

## Adding your own tools

1. Write a function in `tools.py` that does the work.
2. Wrap it with `Tool(name=..., func=..., description=...)`.
3. Import it into `main.py` and add it to the `tools` list.

## Changing the model

Swap the `model` argument in `ChatNVIDIA(...)` for any other NVIDIA-hosted
model — browse options at https://build.nvidia.com/models. Not all hosted
models support tool calling, so check that before switching.

