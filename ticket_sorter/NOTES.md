# Prompt examples

The number of examples included in a prompt gives these approaches their names:

- **Zero-shot:** give an instruction without examples. Example: “Classify: My refund is late.”
- **One-shot:** include one example before the new ticket. Example: “Charged twice → billing. Classify: My refund is late.”
- **Few-shot:** include a few examples before the new ticket. Example: “Charged twice → billing; package missing → shipping. Classify: My refund is late.”

The pairs in `prompts.py` are few-shot examples. They show the model the desired categories and response format; they do not guarantee a correct answer.
