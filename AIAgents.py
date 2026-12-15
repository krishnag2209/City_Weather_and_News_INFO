
# ----> In This code, we are using Create_agents <-----
from dotenv import load_dotenv

import os
from langchain_core import tools
import requests
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print
from langchain.agents.middleware import wrap_tool_call
from langchain.tools import tool
from langchain.agents import create_agent




load_dotenv()  # Load environment variables from .env file

# OpenWeatherMap Tool
@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city"""
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

    response = requests.get(url)
    data = response.json()

   # print("DEBUG:", data)

    if str(data.get("cod")) != "200":
        return f"Error: {data.get('message', 'Unable to fetch weather data')}"

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"The current weather in {city} is {temp}°C with {desc}."


# Tavily news Tool
tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

#
@tool
def get_news(city: str) -> str:
    """Get the latest news of a city"""

    response = tavily_client.search(
        query=f"latest news in {city}",
        search_depth = "basic",
        max_results = 3
    )

    results = response.get("results", [])

    if not results:
        return f"No news found for {city}."

    news_list = []

    for r in results:
        title = r.get("title", "")
        url = r.get("url", "")
        snippet = r.get("content", "")

        news_list.append(f"- {title}\n {url}\n {snippet[:100]}...")

    return f"Latest news in {city}:\n" + "\n\n".join(news_list)


### WARP TOOL CALL :---
@wrap_tool_call
def human_approval(request, handler):
    """Middleware to ask for human approval before executing a tool call.
    """
    tool_name = request.tool_call["name"]
    confirm = input(f"Do you want to execute the tool '{tool_name}'? (yes/no): ")
    if confirm.lower() != "yes":
        return  ToolMessage(
            content = f"Tool '{tool_name}' execution was cancelled by the user.",
            tool_call_id = request.tool_call["id"],
        )

    return handler(request)



# LLM Setup :---

llm = ChatGroq(model="openai/gpt-oss-120b")

agent = create_agent(
    llm,
    tools=[get_weather, get_news],
    system_prompt="You are a helpful city assistant.",
    middleware = [human_approval]
)

print("AI Assistant is ready! Type 'exit' to quit.")
while True:
    User_input = input("Enter your query: ")

    if User_input.lower() == "exit":
        print("AI Assistant:", User_input)
        break

    result = agent.invoke({"messages": [{"role": "user", "content": User_input}]})

    print(result['messages'][-1].content)