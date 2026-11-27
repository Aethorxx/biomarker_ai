from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from config import create_llm
from prompts import SYSTEM_PROMPT
from tools import TOOLS


def create_agent():
    llm = create_llm()
    memory = MemorySaver()

    return create_react_agent(
        model=llm,
        tools=TOOLS,
        checkpointer=memory,
        prompt=SYSTEM_PROMPT,
    )
