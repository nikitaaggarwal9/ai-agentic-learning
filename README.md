# AI learning journey

First lesson: [Groq API example](01-groq-api/main.py).

Next project: [Ticket sorter](ticket_sorter/README.md) — classify support tickets and compare prompts.

From this folder, set up and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a `.env` file in this folder with `GROQ_API_KEY=your_key_here`, replacing the placeholder with your key from the [Groq console](https://console.groq.com/keys). Keep this file private.

```bash
python 01-groq-api/main.py
```

The `.env` file and virtual environment are excluded from Git by `.gitignore`.
