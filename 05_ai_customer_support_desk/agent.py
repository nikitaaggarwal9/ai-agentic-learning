from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from tools import (
    Customer, lookup_order, get_policy, refund_order
)

from langchain.agents.middleware import HumanInTheLoopMiddleware
from guards import block_passwords

from langchain.agents.middleware import (
    PIIMiddleware,
    ModelCallLimitMiddleware
)


load_dotenv()

model = init_chat_model(
    model="openai/gpt-oss-20b",
    model_provider="groq",
    temperature=0.1
)

agent = create_agent(
    model=model,
    tools=[lookup_order, get_policy, refund_order],
    system_prompt=(
        "You are a customer support assistant. "
        "Use tools to answer order and policy questions. "
        "Never invent order information."
    ),
    context_schema=Customer,
    checkpointer=InMemorySaver(),
    middleware=[
        block_passwords,
        PIIMiddleware(
            "credit_card",
            strategy="mask",
            apply_to_input=True
        ),
        ModelCallLimitMiddleware(run_limit=5),
        HumanInTheLoopMiddleware(
            interrupt_on={
                "refund_order": {
                    "allowed_decisions": ["approve", "reject"]
                }
            }
        )
    ]
)
