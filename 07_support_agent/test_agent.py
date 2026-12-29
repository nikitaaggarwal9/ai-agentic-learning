from tools import lookup_order, get_policy, refund_order
import pytest

from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from tools import ORDERS


class RefundState(TypedDict):
    order_id: str
    result: str


@pytest.mark.parametrize("approved", [True, False])
def test_refund_approval(approved):

    original_status = ORDERS["A102"]["status"]
    ORDERS["A102"]["status"] = "delivered"

    try:
        def refund_node(state):
            return {
                "result": refund_order.invoke({
                    "order_id": state["order_id"]
                })
            }

        builder = StateGraph(RefundState)

        builder.add_node("refund", refund_node)
        builder.add_edge(START, "refund")
        builder.add_edge("refund", END)

        graph = builder.compile(
            checkpointer=InMemorySaver()
        )

        config = {
            "configurable": {
                "thread_id": "test_refund"
            }
        }

        result = graph.invoke(
            {"order_id": "A102"},
            config=config
        )

        assert result.get("__interrupt__")
        assert ORDERS["A102"]["status"] == "delivered"

        result = graph.invoke(
            Command(resume=approved),
            config=config
        )

        expected = "refunded" if approved else "delivered"

        assert ORDERS["A102"]["status"] == expected
        expected_result = (
            "Refund processed for order A102." if approved
            else "Refund rejected by human reviewer."
        )
        assert result["result"] == expected_result

    finally:
        ORDERS["A102"]["status"] = original_status


def test_valid_order():
    result = lookup_order.invoke({
        "order_id": "A101"
    })

    assert "shipped" in result
    assert "5000" in result


def test_invalid_order():
    result = lookup_order.invoke({
        "order_id": "A999"
    })

    assert result == "Order not found."


def test_refund_policy():
    result = get_policy.invoke({})

    assert "human approval" in result


def test_ineligible_refund():
    result = refund_order.invoke({
        "order_id": "A101"
    })

    assert "not eligible" in result


def test_invalid_refund():
    result = refund_order.invoke({
        "order_id": "A999"
    })

    assert result == "Order not found."
