# Milestone 07 — Support Agent

A LangGraph support assistant with order lookup, a refund policy, and human approval for simulated refunds.

## Files and flow

| File | Responsibility |
| --- | --- |
| `tools.py` | Mock orders, lookup, policy, and the refund approval interrupt. |
| `graph.py` | Model/tool loop, eligible model-call retries, and graph compilation. |
| `main.py` | Terminal chat, SQLite checkpoints, streamed step names, and approval/resume. |
| `test_agent.py` | Local tool and refund approval/rejection tests; no LLM calls. |

Flow: user message → agent → requested tools → agent → final answer.
If the model requests no tool, the graph ends. For an eligible refund, the tool pauses with `interrupt()`. The terminal asks for approval and resumes the same conversation with `Command(resume=...)`.

## What we learned

- `MessagesState` accumulates the conversation; `ToolNode` executes requested tools.
- `tools_condition` chooses tool execution or completion.
- `RetryPolicy(max_attempts=3)` allows up to three attempts for eligible failures. It does not retry incorrect answers.
- `SqliteSaver` stores conversation checkpoints in this folder's `memory.db`; the thread ID selects the conversation.
- `stream_mode="updates"` exposes completed node updates. The terminal prints their names, not token-by-token output.
- `interrupt()` restarts the interrupted node on resume. Refund mutation stays after approval.
- The main guard starts terminal input only when the file is run directly.

## Run

From the project root, use the existing environment and ignored root `.env` with your Groq key:

```bash
source .venv/bin/activate
python 07_support_agent/main.py
python -m pytest 07_support_agent/test_agent.py -q
```

Type `exit` to stop chatting. The chat makes live model calls and may send configured LangSmith traces; tests run locally.

## Current scope

This is a learning demo. Refunds only change the in-memory order dictionary; no money moves. That dictionary resets on restart even though SQLite retains conversation history. All terminal runs currently share one fixed thread ID. Unlike milestone 05, this project has no customer ownership checks or authenticated supervisor role. The operator is trusted.

Tests cover lookup, policy, missing/ineligible orders, and approval/rejection. Full model behavior, persistent restart recovery, and customer authentication remain outside the current implementation.
