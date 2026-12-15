"""
City Desk: a Streamlit front end for the weather + news agent.

Run:
    pip install streamlit python-dotenv requests tavily-python langchain langchain-groq
    streamlit run app.py

.env keys needed:
    GROQ_API_KEY=...
    OPENWEATHER_API_KEY=...
    TAVILY_API_KEY=...
"""

import html
import os

import requests
import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage
from langchain_groq import ChatGroq
from tavily import TavilyClient

load_dotenv()

st.set_page_config(
    page_title="City Desk",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Data helpers (used by both the agent tools and the sidebar brief)
# ----------------------------------------------------------------------------


def fetch_weather(city: str) -> dict:
    """Return structured weather data, or {'error': ...}."""
    api_key = os.getenv("OPENWEATHER_API_KEY")
    if not api_key:
        return {"error": "OPENWEATHER_API_KEY is missing from your .env file."}

    try:
        response = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        data = response.json()
    except requests.RequestException:
        return {"error": "Could not reach OpenWeatherMap. Check your connection."}

    if str(data.get("cod")) != "200":
        message = data.get("message", "Unable to fetch weather data")
        return {"error": message.capitalize()}

    return {
        "city": data.get("name", city),
        "country": data.get("sys", {}).get("country", ""),
        "temp": data["main"]["temp"],
        "feels_like": data["main"]["feels_like"],
        "humidity": data["main"]["humidity"],
        "wind": data.get("wind", {}).get("speed", 0),
        "desc": data["weather"][0]["description"],
        "icon": data["weather"][0]["icon"],
    }


@st.cache_data(ttl=600, show_spinner=False)
def fetch_news(city: str, limit: int = 3):
    """Return a list of news dicts, or {'error': ...}."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return {"error": "TAVILY_API_KEY is missing from your .env file."}

    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=f"latest news in {city}",
            search_depth="basic",
            max_results=limit,
        )
    except Exception as exc:  # Tavily raises several different exception types
        return {"error": f"News search failed: {exc}"}

    return [
        {
            "title": r.get("title", "Untitled"),
            "url": r.get("url", ""),
            "snippet": r.get("content", ""),
        }
        for r in response.get("results", [])
    ]


# ----------------------------------------------------------------------------
# Agent tools (same behaviour as your original script)
# ----------------------------------------------------------------------------


@tool
def get_weather(city: str) -> str:
    """Get the current weather of a city"""
    w = fetch_weather(city)
    if "error" in w:
        return f"Error: {w['error']}"
    return f"The current weather in {city} is {w['temp']}°C with {w['desc']}."


@tool
def get_news(city: str) -> str:
    """Get the latest news of a city"""
    results = fetch_news(city)
    if isinstance(results, dict):
        return f"Error: {results['error']}"
    if not results:
        return f"No news found for {city}."

    items = [f"- {r['title']}\n {r['url']}\n {r['snippet'][:100]}..." for r in results]
    return f"Latest news in {city}:\n" + "\n\n".join(items)


@st.cache_resource(show_spinner=False)
def build_agent():
    llm = ChatGroq(model="openai/gpt-oss-120b")
    return create_agent(
        llm,
        tools=[get_weather, get_news],
        system_prompt=(
            "You are a helpful city assistant. Use get_weather for current "
            "conditions and get_news for headlines. Keep answers short and "
            "friendly, and include article links when you mention news."
        ),
    )


def message_text(content) -> str:
    """Model content can be a string or a list of blocks; always return text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def run_agent(history: list[dict]):
    """Invoke the agent with the full chat history. Returns (reply, tools_used)."""
    result = build_agent().invoke({"messages": history})
    messages = result["messages"]

    last_human = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    tools_used = []
    for m in messages[last_human + 1 :]:
        if isinstance(m, AIMessage) and m.tool_calls:
            for call in m.tool_calls:
                args = ", ".join(str(v) for v in call["args"].values())
                tools_used.append(f"{call['name']}({args})")

    return message_text(messages[-1].content), tools_used


# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;700;800&family=Instrument+Sans:wght@400;500;600&display=swap');

:root {
  --mist: #EAF0F3;
  --paper: #FFFFFF;
  --ink: #12263A;
  --ink-soft: #4A6075;
  --line: #C9D6DE;
  --teal: #0B6E6E;
  --amber: #F4B400;
}

#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

.stApp {
  background: var(--mist);
  color: var(--ink);
  font-family: 'Instrument Sans', system-ui, sans-serif;
}
.stApp p, .stApp li, .stApp label, [data-testid="stMarkdownContainer"] { color: var(--ink); }
.stApp a { color: var(--teal); }

.block-container { padding-top: 2rem; max-width: 880px; }

/* Masthead */
.masthead {
  background: var(--ink);
  border-radius: 14px;
  padding: 1.6rem 1.8rem;
  margin-bottom: 1.4rem;
  border-bottom: 5px solid var(--amber);
}
.masthead h1 {
  font-family: 'Bricolage Grotesque', sans-serif;
  font-weight: 800;
  font-size: 2.3rem;
  letter-spacing: -0.02em;
  margin: 0;
  color: #FFFFFF;
}
.masthead p {
  margin: 0.35rem 0 0;
  color: #B9C9D6 !important;
  font-size: 1.02rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: #DCE6EC;
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] h3 {
  font-family: 'Bricolage Grotesque', sans-serif;
  color: var(--ink);
  margin-bottom: 0.2rem;
}

/* Weather card */
.wx {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 1rem 1.1rem;
  margin: 0.8rem 0;
}
.wx-top { display: flex; align-items: center; justify-content: space-between; }
.wx-city { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 700; font-size: 1.15rem; color: var(--ink); }
.wx-desc { color: var(--ink-soft) !important; text-transform: capitalize; font-size: 0.92rem; }
.wx-temp { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 3rem; line-height: 1; color: var(--ink); }
.wx-icon { width: 64px; height: 64px; margin: -6px -6px -6px 0; }
.wx-stats { display: flex; gap: 1.1rem; margin-top: 0.8rem; padding-top: 0.7rem; border-top: 1px solid var(--line); }
.wx-stat b { display: block; font-size: 0.98rem; color: var(--ink); }
.wx-stat span { font-size: 0.78rem; color: var(--ink-soft); }

/* News list */
.news-item {
  background: var(--paper);
  border: 1px solid var(--line);
  border-left: 4px solid var(--teal);
  border-radius: 8px;
  padding: 0.65rem 0.8rem;
  margin-bottom: 0.55rem;
}
.news-item a { font-weight: 600; text-decoration: none; color: var(--ink) !important; font-size: 0.93rem; line-height: 1.3; }
.news-item a:hover { color: var(--teal) !important; text-decoration: underline; }
.news-item p { margin: 0.25rem 0 0; font-size: 0.8rem; color: var(--ink-soft) !important; }

.notice {
  background: #FFF4D6; border: 1px solid #E9CF85; border-radius: 8px;
  padding: 0.6rem 0.8rem; font-size: 0.88rem; color: #5A4500 !important;
}

/* Chat */
[data-testid="stChatMessage"] {
  background: var(--paper);
  border: 1px solid var(--line);
  border-radius: 12px;
  padding: 0.9rem 1.1rem;
  margin-bottom: 0.7rem;
}
[data-testid="stChatMessage"] p { line-height: 1.55; }
.chips { margin-top: 0.5rem; display: flex; flex-wrap: wrap; gap: 0.35rem; }
.chip {
  background: #E1F0EF; color: var(--teal); border: 1px solid #B6D8D6;
  border-radius: 999px; padding: 0.12rem 0.65rem; font-size: 0.78rem; font-weight: 500;
}

/* Buttons */
.stButton > button {
  background: var(--paper);
  color: var(--ink);
  border: 1px solid var(--line);
  border-radius: 8px;
  font-weight: 500;
  transition: border-color 0.15s, background 0.15s;
}
.stButton > button:hover { border-color: var(--teal); color: var(--teal); background: #F4FAFA; }
.stButton > button:focus-visible { outline: 3px solid var(--amber); outline-offset: 2px; }

[data-testid="stBottom"] > div { background: transparent; }
[data-testid="stChatInput"] { border-radius: 12px; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "tools"}]
if "city" not in st.session_state:
    st.session_state.city = "London"


def set_city(name: str):
    st.session_state.city = name


clicked_prompt = None  # set by any suggestion / quick-action button

# ----------------------------------------------------------------------------
# Sidebar: city brief
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### City brief")
    st.caption("Live weather and headlines for the city you pick.")

    st.text_input("City", key="city", placeholder="e.g. Tokyo")

    quick = ["London", "Tokyo", "New York", "Mumbai"]
    cols = st.columns(2)
    for i, name in enumerate(quick):
        cols[i % 2].button(name, key=f"chip_{name}", on_click=set_city, args=(name,), use_container_width=True)

    city = st.session_state.city.strip()

    if city:
        weather = fetch_weather(city)
        if "error" in weather:
            st.markdown(f'<div class="notice">{html.escape(weather["error"])}</div>', unsafe_allow_html=True)
        else:
            place = html.escape(f'{weather["city"]}, {weather["country"]}'.strip(", "))
            st.markdown(
                f"""
                <div class="wx">
                  <div class="wx-top">
                    <div>
                      <div class="wx-city">{place}</div>
                      <div class="wx-desc">{html.escape(weather["desc"])}</div>
                    </div>
                    <img class="wx-icon" alt="" src="https://openweathermap.org/img/wn/{weather["icon"]}@2x.png">
                  </div>
                  <div class="wx-temp">{weather["temp"]:.0f}°C</div>
                  <div class="wx-stats">
                    <div class="wx-stat"><b>{weather["feels_like"]:.0f}°C</b><span>Feels like</span></div>
                    <div class="wx-stat"><b>{weather["humidity"]}%</b><span>Humidity</span></div>
                    <div class="wx-stat"><b>{weather["wind"]:.1f} m/s</b><span>Wind</span></div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("**Headlines**")
        news = fetch_news(city)
        if isinstance(news, dict):
            st.markdown(f'<div class="notice">{html.escape(news["error"])}</div>', unsafe_allow_html=True)
        elif not news:
            st.caption(f"No news found for {city}.")
        else:
            for item in news:
                title = html.escape(item["title"])
                url = html.escape(item["url"], quote=True)
                snippet = html.escape(item["snippet"][:110])
                st.markdown(
                    f'<div class="news-item"><a href="{url}" target="_blank" rel="noopener">{title}</a>'
                    f"<p>{snippet}…</p></div>",
                    unsafe_allow_html=True,
                )

        if st.button(f"Ask the assistant about {city}", use_container_width=True):
            clicked_prompt = f"Give me the current weather and the top news in {city}."

    st.divider()
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# ----------------------------------------------------------------------------
# Main: masthead + chat
# ----------------------------------------------------------------------------

st.markdown(
    """
    <div class="masthead">
      <h1>City Desk</h1>
      <p>Ask about the weather or the news in any city, in plain language.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

missing = [k for k in ("GROQ_API_KEY", "OPENWEATHER_API_KEY", "TAVILY_API_KEY") if not os.getenv(k)]
if missing:
    st.markdown(
        f'<div class="notice">Missing in your .env file: <b>{", ".join(missing)}</b>. '
        "Add them and restart the app.</div>",
        unsafe_allow_html=True,
    )


def render_message(msg: dict):
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🌤️"):
        st.markdown(msg["content"])
        if msg.get("tools"):
            chips = "".join(f'<span class="chip">{html.escape(t)}</span>' for t in msg["tools"])
            st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)


for message in st.session_state.messages:
    render_message(message)

# Suggestions on an empty chat
if not st.session_state.messages:
    st.markdown("**Try asking**")
    suggestions = [
        "What's the weather in Paris right now?",
        "Latest news in Tokyo",
        "Is it warmer in Dubai or Singapore today?",
        "Weather and news for Berlin",
    ]
    cols = st.columns(2)
    for i, text in enumerate(suggestions):
        if cols[i % 2].button(text, key=f"sugg_{i}", use_container_width=True):
            clicked_prompt = text

prompt = st.chat_input("Ask about weather or news in any city…") or clicked_prompt

if prompt:
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)
    render_message(user_msg)

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    with st.chat_message("assistant", avatar="🌤️"):
        try:
            with st.spinner("Checking the latest…"):
                reply, tools_used = run_agent(history)
        except Exception as exc:
            reply, tools_used = f"Something went wrong: {exc}", []

        st.markdown(reply)
        if tools_used:
            chips = "".join(f'<span class="chip">{html.escape(t)}</span>' for t in tools_used)
            st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)

    st.session_state.messages.append({"role": "assistant", "content": reply, "tools": tools_used})