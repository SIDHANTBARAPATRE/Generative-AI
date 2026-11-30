import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import (
    ArxivAPIWrapper,
    WikipediaAPIWrapper,
    DuckDuckGoSearchAPIWrapper,
)
from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchRun,
)
## Streamlit callback handler - shows hows the llm agent thinks and runs.
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler
from langchain.agents import create_agent

## Tools
arxiv = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)
wiki = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)
## tool - for web search
search = DuckDuckGoSearchRun(
    name="Search",
    api_wrapper=DuckDuckGoSearchAPIWrapper(backend="duckduckgo"),
)
tools = [search, arxiv, wiki]

## Page
st.title("🔎 LangChain - Chat with search")

st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter your Groq API key:", type="password")

## Chat history (survives Streamlit re-runs)
## the streamlit cannot hold the state so whenever we type the response or do other thing it gets refresh
## so we need to keep the history se we use session state...assume it just like an array
## which stores all the data and when page refreshers it prints all the data dfrom the history.
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I'm a chatbot who can search the web. How can I help you?"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

## Chat input
if prompt := st.chat_input(placeholder="What is machine learning?"):
    if not api_key:
        st.warning("Please enter your Groq API key in the sidebar.")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    llm = ChatGroq(groq_api_key=api_key, model_name="openai/gpt-oss-120b", streaming=True)

    search_agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt="You are a helpful assistant. Use the tools when you need up-to-date or factual information.",
    )

    with st.chat_message("assistant"):

        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)
        try:
            result = search_agent.invoke(
                {"messages": st.session_state.messages},
                config={"callbacks": [st_cb]},
            )
            response = result["messages"][-1].content
        except Exception as e:
            response = f"Sorry, something failed: {e}"

        st.session_state.messages.append({"role": "assistant", "content": response})
        st.write(response)