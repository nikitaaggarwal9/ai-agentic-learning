from langchain.tools import tool
from langgraph.types import interrupt

ORDERS = {
    "A101": {
        "status": "shipped",
        "amount": 5000
    },
    "A102": {
        "status": "delivered",
        "amount": 2500
    },
    "A103": {
        "status": "processing",
        "amount": 1200
    }
}


@tool
def lookup_order(order_id: str) -> str:
    """Retrieve order status and amount."""

    order = ORDERS.get(order_id.upper())

    if not order:
        return "Order not found."

    return (
        f"Status: {order['status']}, "
        f"Amount: Rs. {order['amount']}"
    )


@tool
def get_policy() -> str:
    """Retrieve the store's refund policy."""

    return (
        "Delivered orders are eligible for refunds "
        "after human approval."
    )



@tool
def refund_order(order_id: str) -> str:
    """Process a refund for an eligible order after human approval."""

    order_id = order_id.upper()
    order = ORDERS.get(order_id)

    if not order:
        return "Order not found."

    if order["status"] == "refunded":
        return "Order has already been refunded."

    if order["status"] != "delivered":
        return "Order is not eligible for a refund."

    # This node restarts on resume: keep the mutation after approval.
    # Pause execution and request human approval
    decision = interrupt({
        "action": "refund",
        "order_id": order_id,
        "amount": order["amount"],
        "question": "Approve this refund?"
    })

    if decision is not True:
        return "Refund rejected by human reviewer."

    # Simulate refund only after approval
    order["status"] = "refunded"

    return f"Refund processed for order {order_id}."


tools = [lookup_order, get_policy, refund_order]



if __name__ == "__main__":

    print(lookup_order.invoke({"order_id": "A101"}))

    print(lookup_order.invoke({"order_id": "A999"}))

    print(get_policy.invoke({}))
