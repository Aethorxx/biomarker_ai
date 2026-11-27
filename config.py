import os

from dotenv import load_dotenv
from langchain_gigachat.chat_models import GigaChat

load_dotenv()


def create_llm() -> GigaChat:
    return GigaChat(
        credentials=os.environ["GIGACHAT_CREDENTIALS"],
        scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS"),
        model=os.getenv("GIGACHAT_MODEL", "GigaChat-3-Pro"),
        verify_ssl_certs=False,
        temperature=0.1,
    )
