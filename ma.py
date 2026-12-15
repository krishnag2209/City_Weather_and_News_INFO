
# ----> In This code, we are using Create_agents with using Runnables  <-----

import os

import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain.tools import tool
from langchain_core.messages import ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq
from rich import print
from tavily import TavilyClient


load_dotenv()

# Check configuration early so missing keys produce a clear error.
required_keys = [
    "GROQ_API_KEY",
    "OPENWEATHER_API_KEY",
    "TAVILY_API_KEY",
]

missing_keys = [key for key in required_keys if not os.getenv(key)]

if missing_keys:
    raise RuntimeError(
        f"Missing environment variables: {', '.join(missing_keys)}"
    )


tavily_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])


# ---------- Tools ----------

@tool
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={
                "q": city,
                "appid": os.environ["OPENWEATHER_API_KEY"],
                "units": "metric",
            },
            timeout=10,
        )

        # OpenWeatherMap can include a useful message on failed requests.
        data = response.json()

        if response.status_code != 200 or str(data.get("cod")) != "200":
            return (
                "Weather service error: "
                f"{data.get('message', 'Unable to fetch weather data')}"
            )

        temp = data["main"]["temp"]
        description = data["weather"][0]["description"]

        return (
            f"The current weather in {city} is "
            f"{temp}°C with {description}."
        )

    except requests.Timeout:
        return "The weather request timed out. Please try again."
    except requests.RequestException:
        return "Unable to connect to the weather service."
    except (ValueError, KeyError, IndexError, TypeError):
        return "The weather service returned an unexpected response."


@tool
def get_news(city: str) -> str:
    """Find recent news about a city and return source links."""
    response = tavily_client.search(
        query=f"news in {city}",
        topic="news",
        time_range="week",
        search_depth="basic",
        max_results=3,
    )

    results = response.get("results", [])

    if not results:
        return f"No recent news found for {city}."

    articles = []

    for result in results:
        title = result.get("title") or "Untitled"
        url = result.get("url") or ""
        content = result.get("content") or ""

        snippet = content[:300]
        if len(content) > 300:
            snippet += "..."

        articles.append(f"- {title}\n  {url}\n  {snippet}")

    return f"Recent news about {city}:\n\n" + "\n\n".join(articles)


# ---------- Human approval ----------

@wrap_tool_call
def human_approval(request, handler):
    """Ask for approval before executing a tool."""
    tool_name = request.tool_call["name"]
    tool_args = request.tool_call["args"]

    print(f"\n[bold]Requested tool:[/bold] {tool_name}")
    print(tool_args)

    confirmation = input("Execute this tool? (yes/no): ").strip().lower()

    if confirmation != "yes":
        return ToolMessage(
            content=(
                f"Tool '{tool_name}' was cancelled by the user. "
                "Do not retry this action unless the user asks."
            ),
            tool_call_id=request.tool_call["id"],
        )

    return handler(request)


# ---------- Agent ----------

llm = ChatGroq(
    model="openai/gpt-oss-120b",
   # temperature=0,
)

agent = create_agent(
    model=llm,
    tools=[get_weather, get_news],
    system_prompt=(
        "You are a helpful city assistant. "
        "Use tools for current weather and recent news. "
        "Include source links when reporting news. "
        "If a tool fails or the user declines it, explain that clearly. "
        "Never invent current weather or news."
    ),
  #  middleware=[human_approval],
)


# ---------- Runnables ----------

def prepare_input(query: str) -> dict:
    """Convert a nonempty string into the agent's input format."""
    # if not isinstance(query, str):
    #     raise TypeError("The query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Please enter a nonempty query.")

    return {
        "messages": [
            {"role": "user", "content": query}
        ]
    }


def extract_final_message(state: dict):
    """Extract the final message from the agent's returned state."""
    messages = state.get("messages", [])

    if not messages:
        raise ValueError("The agent returned no messages.")

    return messages[-1]


prepare_query = RunnableLambda(prepare_input)
extract_reply = RunnableLambda(extract_final_message)

# The | operator connects the output of one step to the next.
assistant_chain = (
    prepare_query
    | agent
    | extract_reply
    | StrOutputParser()
)


# ---------- CLI ----------

def main():
    print("[green]AI Assistant is ready! Type 'exit' to quit.[/green]")

    while True:
        # try:
            query = input("\nEnter your query: ").strip()

            if query.lower() == "exit":
                print("Goodbye!")
                break

            if not query:
                continue

            answer = assistant_chain.invoke(query)

            # Avoid interpreting generated text as Rich markup.
            print("AI Assistant:", answer)

        # except (KeyboardInterrupt, EOFError):
        #     print("\nGoodbye!")
        #     break
        # except Exception as error:
        #     # Catch at the CLI boundary so a failed request does not
        #     # terminate the entire interactive session.
        #     print(
        #         f"Unable to complete the request: {error}",
        #         markup=False,
        #     )


if __name__ == "__main__":
    main()