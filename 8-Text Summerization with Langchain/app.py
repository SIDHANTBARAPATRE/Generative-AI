import validators
import streamlit as st
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import YoutubeLoader, UnstructuredURLLoader

## Streamlit app
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader("Summarize URL")

## Groq API key and URL
with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", value="", type="password")

generic_url = st.text_input("URL", label_visibility="collapsed")

# CHANGE 1: removed the top-level llm = ChatGroq(...) line

# CHANGE 3: added the English instruction
prompt_template = """
Provide a summary of the following content in 300 words.
Write the summary in English, even if the content is in another language.
Content: {text}
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["text"])

if st.button("Summarize the Content from YT or Website"):
    if not groq_api_key.strip() or not generic_url.strip():
        st.error("Please provide the information to get started")
    elif not validators.url(generic_url):
        st.error("Please enter a valid URL. It may be a YT video URL or a website URL")
    else:
        try:
            with st.spinner("Waiting..."):
                llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=groq_api_key)

                ## Load the website or YouTube data
                if "youtube.com" in generic_url or "youtu.be" in generic_url:
                    # CHANGE 2: accept English or Hindi transcripts
                    loader = YoutubeLoader.from_youtube_url(
                        generic_url,
                        add_video_info=False,
                        language=["en", "hi"],
                    )
                else:
                    loader = UnstructuredURLLoader(
                        urls=[generic_url],
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 13_5_1) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/116.0.0.0 Safari/537.36"},
                    )
                docs = loader.load()

                ## Summarization chain
                chain = load_summarize_chain(llm, chain_type="stuff", prompt=prompt)
                output_summary = chain.invoke({"input_documents": docs})["output_text"]

            st.success(output_summary)
        except Exception as e:
            st.exception(e)