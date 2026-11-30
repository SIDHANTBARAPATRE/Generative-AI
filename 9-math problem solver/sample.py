import numexpr
import streamlit as st
from langchain.agents import create_agent
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langchain_groq import ChatGroq

## Set up the Streamlit app
st.set_page_config(
    page_title="Text to math problem solver and data search assistant",
    page_icon="🧮",
)

st.title("Text to Math Solver using Groq")

groq_api_key = st.sidebar.text_input(label="GROQ API KEY", type="password")

if not groq_api_key:
    st.info("Please add your Groq API key")
    st.stop()


@st.cache_resource(show_spinner=False)
def build_agent(api_key: str):
    llm = ChatGroq(model="openai/gpt-oss-120b", api_key=api_key)

    ## Wikipedia tool
    wikipedia_wrapper = WikipediaAPIWrapper()

    @tool
    def wikipedia(query: str) -> str:
        """Search Wikipedia to find information on a topic."""
        return wikipedia_wrapper.run(query)

    ## Calculator tool
    @tool
    def calculator(expression: str) -> str:
        """Evaluate a mathematical expression such as '(5 - 2) + 12 + 2 * 25'.
        Only pass the mathematical expression, nothing else."""
        try:
            return str(numexpr.evaluate(expression.strip()).item())
        except Exception as e:
            return f"Could not evaluate the expression: {e}"

    ## Reasoning tool
    prompt_template = PromptTemplate(
        input_variables=["question"],
        template=(
            "You are an agent tasked with solving the user's mathematical question. "
            "Logically arrive at the solution and provide a detailed explanation, "
            "displayed point-wise, for the question below.\n"
            "Question: {question}\nAnswer:"
        ),
    )

    reasoning_chain = prompt_template | llm | StrOutputParser()

    @tool
    def reasoning_tool(question: str) -> str:
        """Answer logic-based and reasoning questions with step-by-step explanation."""
        return reasoning_chain.invoke({"question": question})

    return create_agent(
        model=llm,
        tools=[wikipedia, calculator, reasoning_tool],
        system_prompt=(
            "You are a helpful math and reasoning assistant. "
            "ALWAYS use the calculator tool for any arithmetic, even simple sums. "
            "Never do calculations in your head. "
            "Use Wikipedia for factual lookups and the reasoning tool for logic problems. "
            "Give a clear, point-wise final explanation."
        ),
    )


assistant_agent = build_agent(groq_api_key)

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I am a math chatbot who can answer all your questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

## Begin the interaction
question = st.text_area(
    "Enter your question:",
    "I have 5 bananas and 7 grapes. I eat 2 bananas and give away 3 grapes. "
    "Then I buy a dozen apples and 2 packs of blueberries. Each pack of blueberries "
    "contains 25 berries. How many total pieces of fruit do I have at the end?",
)

if st.button("Find my answer"):
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        st.chat_message("user").write(question)

        final_answer = ""
        tool_used = False
        try:
            with st.status("Thinking...", expanded=True) as status:
                # skip the greeting so the history starts with the user
                history = st.session_state.messages[1:]
                for chunk in assistant_agent.stream(
                    {"messages": history}, stream_mode="updates"
                ):
                    ## node is the name of the step: "model" or "tools".
                    ## update is what that step produced.
                    ## if not update: continue skips steps that produced nothing (some internal steps return empty).
                    for node, update in chunk.items():
                        if not update:
                            continue
                        for m in update.get("messages", []):
                            if node == "model":
                                if m.tool_calls:
                                    tool_used = True
                                    for tc in m.tool_calls:
                                        st.write(f"🔧 **{tc['name']}** → `{tc['args']}`")
                                else:
                                    final_answer = m.text
                            elif node == "tools":
                                st.write(f"📎 **{m.name}** → `{str(m.content)[:500]}`")

                if not tool_used:
                    st.write("ℹ️ The model answered directly without using any tool.")

                status.update(label="Done!", state="complete", expanded=True)

            st.session_state.messages.append({"role": "assistant", "content": final_answer})
            st.write("### Response")
            st.success(final_answer)

        except Exception as e:
            # remove the unanswered user message so history stays clean
            st.session_state.messages.pop()
            st.error(f"Something went wrong: {e}")

    else:
        st.warning("Please enter the question")