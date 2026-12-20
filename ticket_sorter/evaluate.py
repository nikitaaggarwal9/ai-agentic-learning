import time
from main import classify_ticket
from dataset import TICKETS


def evaluate(few_shot=True):
    correct = 0
    input_tokens = 0
    output_tokens = 0

    start = time.perf_counter()

    for ticket, expected in TICKETS:

        result, usage = classify_ticket(ticket, few_shot)

        if result.category == expected:
            correct += 1

        if usage is None:
            raise RuntimeError("Token usage unavailable")

        input_tokens += usage.prompt_tokens
        output_tokens += usage.completion_tokens

        print(f"Expected: {expected}")
        print(f"Predicted: {result.category}\n")

    elapsed = time.perf_counter() - start

    accuracy = correct / len(TICKETS) * 100

    cost = (
        input_tokens * 0.17
        + output_tokens * 0.36
    ) / 1_000_000

    return {
        "accuracy": accuracy,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": round(cost, 6),
        "avg_latency": round(elapsed / len(TICKETS), 3)
    }


if __name__ == "__main__":
    print("Zero-shot results:")
    print(evaluate(few_shot=False))

    print("\nFew-shot results:")
    print(evaluate(few_shot=True))