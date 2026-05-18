"""
Conversational agent with calculator and mock web search tools.
Uses the latest LangChain/LangGraph v1 API: langchain.agents.create_agent
"""

import os
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


# --- Tools ---

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input must be a valid Python math expression."""
    try:
        # Restrict to safe math evaluation
        allowed = {k: v for k, v in __import__("math").__dict__.items() if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for current information. Returns mock results for demonstration."""
    mock_results = {
        "python": "Python is a high-level, interpreted programming language known for its readability.",
        "langchain": "LangChain is a framework for building LLM-powered applications with tools and agents.",
        "openai": "OpenAI is an AI research company that created GPT-4 and other foundation models.",
        "weather": "The current weather is sunny with a high of 72°F (22°C).",
        "capital of france": "The capital of France is Paris.",
        "capital of japan": "The capital of Japan is Tokyo.",
    }
    query_lower = query.lower()
    for key, value in mock_results.items():
        if key in query_lower:
            return value
    return f"Mock search result for '{query}': No specific data found. This is a demonstration tool."


# --- Agent setup ---

def build_agent():
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )
    tools = [calculator, web_search]
    return create_agent(
        llm,
        tools,
        system_prompt=(
            "You are a helpful assistant. Use the calculator tool for any math, "
            "and the web_search tool to look up facts or current information."
        ),
    )


def chat(agent, question: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    # result is a dict with "messages"; the last message is the AI reply
    return result["messages"][-1].content


def main():
    agent = build_agent()
    questions = [
        "What is 347 * 89 + sqrt(144)?",
        "What is the capital of France?",
        "If I invest $5000 at 7% annual interest for 10 years, what is the total using compound interest (P*(1+r)^n)?",
        "Tell me about LangChain.",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        print(f"A: {chat(agent, q)}")


if __name__ == "__main__":
    main()
