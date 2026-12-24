# Milestone 05: AI Customer Support Desk

A small LangChain support agent using Groq and mock orders.

## What we built and why

- `tools.py`: mock orders and customer context. Tools check ownership before returning status or simulating a refund.
- `agent.py`: connects the model and tools. In-memory checkpoints keep conversation history; middleware blocks password messages, masks detected card numbers, limits model calls, and pauses refunds for human approval.
- `main.py`: calls the agent with customer context and a conversation ID, then handles approval or rejection before resuming.
- `test_desk.py`: direct assertions check a valid order, another customer's order, and a missing order.
- `evaluate.py`: runs three order queries, compares tool results with expected values, and reports pass rate and latency. A main guard prevents evaluation requests when this module is imported.

## Run

From the project root, activate the existing environment and install dependencies:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python 05_ai_customer_support_desk/test_desk.py
python 05_ai_customer_support_desk/main.py
python 05_ai_customer_support_desk/evaluate.py
```

Keep `GROQ_API_KEY` in the ignored root `.env`. Main runs a refund example and asks for approval. Evaluation makes live model requests. The direct assertions are not pytest test functions.

## Tracing lesson

LangSmith tracing required the correct account endpoint and agent environment. Use the values from your dashboard, including `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_ENDPOINT`, `LANGSMITH_AGENT_ID`, and `LANGSMITH_AGENT_ENVIRONMENT`. Never commit the key.

Read a trace as: model requests a tool → Python executes it → model produces an answer. The outer LangGraph run contains these steps; child runs are not all separate model calls.

## Current limits

- Orders and memory reset when the process restarts; customer identity and approval are local demonstrations.
- Evaluation checks tool results, not the correctness of the final answer.
- Guardrails are basic examples; they do not guarantee that sensitive input is excluded from traces. Use synthetic data.
- Refund approvals, rejection, and guardrails still need automated coverage.
