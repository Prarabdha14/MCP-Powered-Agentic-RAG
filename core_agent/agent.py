from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from loguru import logger
from config import config

llm = ChatMistralAI(
    model=config.mistral_model, 
    api_key=config.mistral_api_key, 
    temperature=0
)
def generate_rag_answer(query: str, sources: list, system_prompt: str) -> str:
    """Uses the LLM to generate an answer based purely on the provided sources."""
    logger.info("Formatting context for the Mistral LLM...")
    
    if not sources:
        context_text = "No sources were found."
    else:
        context_text = "\n\n".join([
            f"[Source: {s.url_or_doc_id}]\n{s.snippet}" for s in sources
        ])
    
    formatted_sys_prompt = system_prompt.format(context=context_text)
    
    messages = [
        SystemMessage(content=formatted_sys_prompt),
        HumanMessage(content=query)
    ]
    
    logger.info("Calling Mistral API...")
    response = llm.invoke(messages)
    return response.content
