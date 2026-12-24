from types import SimpleNamespace
from tools import lookup_order, Customer

runtime = SimpleNamespace(
    context=Customer(user_id="alex")
)

# Valid order
assert lookup_order.func("A101", runtime) == "shipped"

# Another customer's order
assert lookup_order.func("B201", runtime) == (
    "Order not found in your account."
)

# Non-existent order
assert lookup_order.func("X999", runtime) == (
    "Order not found in your account."
)

print("All unit tests passed.")
