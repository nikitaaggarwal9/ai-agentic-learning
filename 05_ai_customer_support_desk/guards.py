from langchain.agents.middleware import before_agent
from langchain.messages import AIMessage, HumanMessage

@before_agent(can_jump_to=["end"])
def block_passwords(state, runtime):

    last_message = state["messages"][-1]

    if isinstance(last_message, HumanMessage):
        if "password" in last_message.content.lower():
            return {
                "messages": [
                    AIMessage(
                        content="Please do not share passwords."
                    )
                ],
                "jump_to": "end"
            }

    return None
