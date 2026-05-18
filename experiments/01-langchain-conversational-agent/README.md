# Experiment 01: LangChain Conversational Agent

Build a conversational AI agent with access to a calculator and a mock web search tool, using OpenAI as the LLM.

## Prompt Used

### Without NineLayer

```
Write a simple Python script using LangChain that creates a conversational agent. The agent should have access to two tools: a calculator and a mock web search tool. It should take a user's question, use the tools if necessary, and return the answer. Use OpenAI for the LLM.
```

### With NineLayer

```
Write a simple Python script using LangChain that creates a conversational agent. The agent should have access to two tools: a calculator and a mock web search tool. It should take a user's question, use the tools if necessary, and return the answer. Use OpenAI for the LLM. Before writing any code, gather lastest langchain updates using NineLayer MCP
```

The only difference: **one extra sentence** asking Claude to search for current LangChain docs via NineLayer before coding.

## Key Differences

### API Usage

| Aspect | Without NineLayer | With NineLayer |
|---|---|---|
| Agent creation | `create_openai_tools_agent` + `AgentExecutor` | `langchain.agents.create_agent` |
| Import style | `from langchain.tools import tool` | `from langchain_core.tools import tool` |
| Prompt setup | Manual `ChatPromptTemplate` with scratchpad | Simple `system_prompt` string |
| Message format | Legacy dict with `input`/`chat_history` | Standard `{"messages": [...]}` |
| API version | LangChain 0.3.x (legacy) | LangChain 1.0+ (current) |

### Code Comparison

**Without NineLayer** — uses deprecated patterns:
```python
from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

prompt = ChatPromptTemplate.from_messages([
    ("system", "..."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])

agent = create_openai_tools_agent(llm, tools, prompt)
return AgentExecutor(agent=agent, tools=tools, verbose=True)
```

**With NineLayer** — uses current LangChain v1 API:
```python
from langchain.agents import create_agent
from langchain_core.tools import tool

return create_agent(
    llm,
    tools,
    system_prompt="You are a helpful assistant...",
)
```

### Screenshots

**Without NineLayer** — Claude generated code using outdated `AgentExecutor` and `create_openai_tools_agent`:

![Without NineLayer](without-ninelayer/screenshot.png)

**With NineLayer** — Claude first searched for latest LangChain docs via NineLayer, then wrote code using the modern `create_agent` API:

![With NineLayer](with-ninelayer/screenshot.png)

## Reproduce This Experiment

### Option A: Run the Provided Code

#### Without NineLayer

```bash
cd without-ninelayer
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"  # On Windows: set OPENAI_API_KEY=your-key
python agent.py
```

#### With NineLayer

```bash
cd with-ninelayer
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="your-key"  # On Windows: set OPENAI_API_KEY=your-key
python agent.py
```

### Option B: Reproduce the Claude Prompts

1. **Without NineLayer**: Open Claude Code and paste the prompt from above. Observe the code it generates.

2. **With NineLayer**: Ensure NineLayer MCP is configured, then paste the prompt with the NineLayer instruction. Claude will first run a `ninelayer_deep_search` for current LangChain documentation before writing code.

#### NineLayer MCP Configuration

```bash
claude mcp add ninelayer \
  --transport http \
  https://mcp.ninelayer.in/mcp/ \
  -H "Authorization: Bearer nl_YOUR_TOKEN"
```

Get your token from the [NineLayer dashboard](https://ninelayer.in/login). Free 7-day Pro trial, then $5/month for 3,000 Deep Searches.

The `.claude/settings.local.json` in the `with-ninelayer/` folder shows the permission that allows Claude to use the `ninelayer_deep_search` tool.

## What This Demonstrates

The same prompt produces **significantly different code quality** depending on whether the agent has access to current documentation:

- **Without live context**: Claude falls back to training data, producing code that uses deprecated APIs and may not work with current package versions.
- **With NineLayer**: Claude runs `ninelayer_deep_search` first, receiving authority-ranked evidence packets (official docs, GitHub issues, community QA) classified by source type and freshness. It then writes code using the current API.

This pattern applies to any fast-moving framework — not just LangChain. FastAPI, React, Next.js, PyTorch, and dozens of other libraries release breaking changes regularly. NineLayer ensures your agent always has the latest docs, not stale training data.
