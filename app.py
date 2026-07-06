import validators,streamlit as st
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_community.document_loaders import YoutubeLoader,UnstructuredURLLoader


## streamlit APP
st.set_page_config(page_title="LangChain: Summarize Text From YT or Website", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")
st.subheader('Summarize URL')


with st.sidebar:
    hf_api_key=st.text_input("Huggingface API Token",value="",type="password")

generic_url=st.text_input("URL",label_visibility="collapsed")

llm = HuggingFaceEndpoint(
    repo_id="deepseek-ai/DeepSeek-R1-0528",
    provider="auto",
    task="text-generation",
    max_new_tokens=512,
    do_sample=False,
    repetition_penalty=1.03,
    huggingfacehub_api_token=hf_api_key,
)

chat = ChatHuggingFace(llm=llm)

prompt = ChatPromptTemplate.from_template("""
Provide a summary of the following content in about 300 words.

Content:
{text}
""")

if st.button("Summarize the Content from YT or Website"):
    ## Validate all the inputs
    if not hf_api_key.strip() or not generic_url.strip():
        st.error("Please provide the information to get started")
    elif not validators.url(generic_url):
        st.error("Please enter a valid Url. It can may be a YT video url or website url")
    else:
        try:
            with st.spinner("Waiting..."):
                ## loading the website or yt video data
                if "youtube.com" in generic_url:
                    loader=YoutubeLoader.from_youtube_url(generic_url,add_video_info=False,
                    language=["en", "hi"])
                else:
                    #Think of it like this: your code uses `UnstructuredURLLoader` to load the URL stored in `generic_url` (for example, `https://en.wikipedia.org/wiki/Artificial_intelligence`). When it tries to read that webpage, it sends an HTTP request to Wikipedia's server. Without headers, the request is roughly, *"Hi Wikipedia, give me this webpage."* With `headers={"User-Agent": "...Chrome..."}`, the request becomes, *"Hi Wikipedia, give me this webpage. I'm a Chrome browser running on macOS."* Wikipedia reads this **User-Agent** before sending the page. Some websites think, *"This looks like Chrome. I'll send the page,"* while others think, *"This looks like a bot or script. I'll block it or send a limited page."* So, the header is simply **pretending your Python program is a normal web browser**. **The browser mentioned in the header is not your actual browser**—it is just a piece of text sent to **the website whose URL is in `generic_url`**. The header is only used when your code requests data from the website.
                    from langchain_community.document_loaders import WebBaseLoader
                    loader = WebBaseLoader(
                        web_paths=(generic_url,),
                        requests_kwargs={
                            "headers": {
                                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/138.0.0.0 Safari/537.36"
                            } 
                        }
                    )
                st.write("Before load")
                docs = loader.load()
                st.write("After load")

                ## Chain For Summarization
                #You need to use text splitter for websites with vast content.
                text = "\n\n".join(doc.page_content for doc in docs)

                chain = (
                    prompt
                    | chat
                    | StrOutputParser()
                )

                output_summary = chain.invoke({
                    "text": text
                })

                st.success(output_summary)
        except Exception as e:
            import traceback
            st.code(traceback.format_exc())
                    