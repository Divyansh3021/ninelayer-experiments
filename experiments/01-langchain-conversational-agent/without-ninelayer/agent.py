from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
import math
import os


@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input should be a valid Python math expression.
    Examples: '2 + 2', 'math.sqrt(16)', '100 * 0.15'
    """
    try:
        result = eval(expression, {"__builtins__": {}}, {"math": math})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for current information about a topic.
    Use this for questions about recent events, facts, or anything requiring up-to-date information.
    """
    mock_results = {
        "python": "Python is a high-level, general-purpose programming language. Latest stable version is 3.13 (released 2024).",
        "langchain": "LangChain is a framework for building applications powered by large language models (LLMs). Current version: 0.3.x",
        "openai": "OpenAI is an AI research company. Their latest models include GPT-4o and the o-series reasoning models.",
        "weather": "Current weather data is unavailable in this mock. In production, connect to a weather API.",
        "default": f"Search results for '{query}': This is a mock web search tool. In production, integrate a real search API like Tavily or SerpAPI.",
    }

    query_lower = query.lower()
    for keyword, result in mock_results.items():
        if keyword in query_lower:
            return result
    return mock_results["default"]


def create_agent():
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=os.environ.get("OPENAI_API_KEY"),
    )

    tools = [calculator, web_search]

    prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are a helpful assistant with access to a calculator and a web search tool. "
            "Use the calculator for any math computations. "
            "Use web search to find information about current events or facts. "
            "Always show your reasoning before giving a final answer."
        )),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])

    agent = create_openai_tools_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)


def main():
    agent_executor = create_agent()
    chat_history = []

    print("Conversational Agent ready. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input or user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        response = agent_executor.invoke({
            "input": user_input,
            "chat_history": chat_history,
        })

        answer = response["output"]
        print(f"\nAgent: {answer}\n")

        chat_history.extend([
            HumanMessage(content=user_input),
            AIMessage(content=answer),
        ])


if __name__ == "__main__":
    main()
