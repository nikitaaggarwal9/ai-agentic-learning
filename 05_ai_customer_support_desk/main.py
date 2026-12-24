from agent import agent
from tools import Customer
from langgraph.types import Command

def chat(message: str, user_id: str, thread_id: str):

    config = {
        "configurable": {
            "thread_id": f"{user_id}:{thread_id}"
        }
    }

    context = Customer(user_id=user_id)

    result = agent.invoke(
        {"messages": [
            {"role": "user", "content": message}
        ]},
        config=config,
        context=context
    )

    # Handle pending human approvals
    while result.get("__interrupt__"):

        interrupt = result["__interrupt__"][0]

        actions = interrupt.value["action_requests"]
        decisions = []

        for action in actions:
            print("Approval required:", action)

            choice = input("Approve? (y/n): ").lower().strip()

            if choice == "y":
                decisions.append({"type": "approve"})
            else:
                decisions.append({
                    "type": "reject",
                    "message": "Refund rejected by supervisor."
                })

        result = agent.invoke(
            Command(resume={"decisions": decisions}),
            config=config,
            context=context
        )

    return result["messages"][-1].content


if __name__ == "__main__":

    # print(chat("Where is order A101?", "alex", "1"))

    # print(chat("What is its status again?", "alex", "1"))

    # print(chat("Where is order A101?", "sam", "1"))

    # print(chat("My password is demo123", "alex", "2"))

    # print(chat(
    #     "My card number is 4111111111111111. Where is order A101?",
    #     "alex",
    #     "3"
    # ))

    print(chat("Refund my order A102", "alex", "1"))
