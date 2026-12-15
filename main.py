# ----> In This code, we are using Human Approval and HUMANINLOOPPERMISSIONS <-----

from dotenv import load_dotenv

import os
import requests
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, ToolMessage
from tavily import TavilyClient
from rich import print
from langchain.tools import tool




load_dotenv()  # Load environment variables from .env file

# OpenWeatherMap Tool
@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city"""
    API_KEY = os.getenv("OPENWEATHER_API_KEY")
    url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={API_KEY}&units=metric"

    response = requests.get(url)
    data = response.json()

    print("DEBUG:", data)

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



llm = ChatGroq(model="openai/gpt-oss-120b")

tools = {
    "get_weather": get_weather,
    "get_news": get_news
}

llm_with_tools = llm.bind_tools([get_weather, get_news])

## Agents LOOP - Very important

messages = []


while True:
    
    User_input = input("Enter your query: ")
    if(User_input.lower() == "exit"):
        print("Exiting the program.")
        break

    messages.append(HumanMessage(content= User_input))
    while True:     

        result = llm_with_tools.invoke(messages)
        messages.append(result)

        # if tool is required
        if result.tool_calls:

            # Human-IN-THE-LOOP : 

            for tool_call in result.tool_calls:
                tool_name = tool_call["name"]

                confirm = input(f"Do you want to call the tool '{tool_name}'? (yes/no): ").strip().lower()

                if confirm != "yes":
                    print(f"Skipping tool '{tool_name}'.")
                    break

                #Excute the tool
                tool_result = tools[tool_name].invoke(tool_call["args"])

                #impt : use ToolMeassage
                messages.append(ToolMessage(content=tool_result, 
                                            tool_call_id = tool_call["id"])
                                            
                                    )
            continue

        #final answer  
        else:
             print("\n, Final answer: \n")
             print(result.content)
             print("\n\n")
            
             break
        
print(messages)