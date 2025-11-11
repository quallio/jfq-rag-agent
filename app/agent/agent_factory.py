import os
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from app.agent.tools.retrieve_tool import retrieve
from app.agent.tools.summarize_tool import summarize_document
from app.agent.tools.list_docs_tool import list_documents

def build_agent():
    llm = init_chat_model(
        model=os.getenv("LLM_MODEL", "llama3.2:1b"),
        model_provider="ollama",
        temperature=0.0,
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
    )

    tools = [retrieve, summarize_document, list_documents]

    prompt = ChatPromptTemplate.from_template("""
You are an intelligent assistant capable of retrieving information from documents, summarizing content, and listing available files.
Use the most appropriate tools according to the user's intent.

User question:
{input}
""")

    agent = create_agent(model=llm, tools=tools)
    chain = prompt | agent
    return chain
