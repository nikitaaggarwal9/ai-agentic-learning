from dataclasses import dataclass
from langchain.tools import tool, ToolRuntime

ORDERS = {
    "A101": {"owner": "alex", "status": "shipped"},
    "A102": {"owner": "alex", "status": "delivered"},
    "B201": {"owner": "sam", "status": "delivered"},
}


@dataclass
class Customer:
    user_id: str


@tool
def lookup_order(
    order_id: str,
    runtime: ToolRuntime[Customer]
) -> str:
    """Check the status of a customer's order."""

    order = ORDERS.get(order_id)

    if not order or order["owner"] != runtime.context.user_id:
        return "Order not found in your account."

    return order["status"]



@tool
def get_policy() -> str:
    """Get the store's refund policy."""

    return (
        "Delivered orders are eligible for refunds "
        "subject to human approval."
    )


@tool
def refund_order(
    order_id: str,
    runtime: ToolRuntime[Customer]
) -> str:
    """Process a simulated refund for a delivered order."""

    order = ORDERS.get(order_id)

    if not order or order["owner"] != runtime.context.user_id:
        return "Order not found in your account."

    if order["status"] != "delivered":
        return "Order is not eligible for a refund."

    order["status"] = "refunded"

    return f"Order {order_id} refunded successfully."
