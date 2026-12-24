from agent import agent
from tools import Customer
from langchain.messages import ToolMessage
from uuid import uuid4
from time import perf_counter

test_cases = [
    ("Where is order A101?", "shipped"),
    ("Has A102 arrived?", "delivered"),
    ("Track order B201.", "Order not found in your account.")
]

def evaluate():
    passed = 0

    for query, expected in test_cases:

        start = perf_counter()

        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config={
                "configurable": {
                    "thread_id": str(uuid4())
                }
            },
            context=Customer(user_id="alex")
        )

        latency = perf_counter() - start

        tool_results = [
            msg.content
            for msg in result["messages"]
            if isinstance(msg, ToolMessage)
        ]

        success = (
            expected in tool_results
            and not result.get("__interrupt__")
        )

        passed += int(success)

        print(f"Query: {query}")
        print(f"Passed: {success}")
        print(f"Latency: {latency:.2f}s")

    print(f"Pass rate: {passed / len(test_cases):.2%}")


if __name__ == "__main__":
    evaluate()
