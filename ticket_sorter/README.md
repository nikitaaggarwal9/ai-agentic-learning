# Ticket sorter

This project uses an LLM to classify support tickets as `billing`, `shipping`, or `other`, and assign a priority from 1 to 5. It builds on the first Groq API lesson.

## How we built it

1. **Schema:** In `schemas.py`, a Pydantic model defines the allowed categories and priority range. It helps check that a response has the expected structure and no extra fields.
2. **Dataset:** In `dataset.py`, nine tickets each have an expected category. These labels give us a way to compare the model's predictions with our answers.
3. **Prompts:** In `prompts.py`, the system prompt explains the task and examples show the desired responses. [Notes](NOTES.md) explain zero-shot, one-shot, and few-shot prompting. The decision rules currently written as Python comments are not included in the message sent to the model.
4. **Groq integration:** In `main.py`, `classify_ticket()` builds the messages, optionally adds examples, requests structured JSON, and validates the answer. It also returns token usage for evaluation.
5. **Evaluation:** In `evaluate.py`, we compare predicted categories with labels, count input and output tokens, estimate cost, and measure average elapsed time. The script runs both zero-shot and few-shot so we can compare them.

## Run

Follow the setup in the [project README](../README.md), including the `.env` key. From the project root:

```bash
source .venv/bin/activate
python ticket_sorter/main.py
python ticket_sorter/evaluate.py
```

The first command sends one request. The evaluation sends 18 requests: nine tickets each for zero-shot and few-shot. Requests may incur charges or hit rate limits.

## Understanding the results

Accuracy is the percentage of category predictions matching our labels. The dataset is small, and it has no priority labels, so it does not measure priority accuracy. Some labels may also involve judgment.

The cost is an estimate using the rates hard-coded in `evaluate.py`; check current Groq pricing and account usage for actual charges. Average latency is total elapsed time divided by the number of tickets, including local processing. Results can vary between runs.

## Next step

Run the evaluation, inspect any mismatches, and compare the two approaches. Then consider adding the commented decision rules to the actual system prompt and measuring the effect.
