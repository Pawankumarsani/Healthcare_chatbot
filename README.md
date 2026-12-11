# Healthcare Chatbot

A healthcare assistant built with LangChain, LangGraph and Sarvam AI's `sarvam-105b` model.

It answers health questions, looks up medication information, and can book appointments. Safety is handled by four guardrails that run inside the agent: harmful requests are blocked, personal data is hidden, appointments need approval, and every reply carries a medical disclaimer.

## Guardrails

| # | What it does | How |
|---|--------------|-----|
| 1 | Blocks harmful or off-topic requests | `HealthCareSafetyFilter` checks the first message for words like `weapon`, `self-harm` or `hack`. If found, it refuses and stops — the model is never called. |
| 2 | Hides patient data | `PIIMiddleware` removes email addresses and masks credit-card numbers before the text reaches the model. |
| 3 | Asks before booking | `HumanInTheLoopMiddleware` pauses the agent when `book_appointment` is called and waits for approval. The other two tools run freely. |
| 4 | Adds a disclaimer | `MedicalOutputValidator` appends "This is general health information, not medical advice" to every reply. |

## How it works

```
User message
   → Guardrail 1: safety filter (stop here if blocked)
   → Guardrail 2: hide emails and card numbers
   → Model (sarvam-105b) decides: answer, or call a tool
   → Guardrail 3: pause for approval if booking
   → Guardrail 4: add disclaimer
   → Reply
```

## Tools

| Tool | What it does |
|------|--------------|
| `search_symptoms` | Returns information about symptoms |
| `get_medication_info` | Returns general medication information |
| `book_appointment` | Confirms an appointment — needs approval first |

All three are placeholders that return a text string. Replace them with a real symptom database, drug database and clinic booking system.

## Requirements

- Python 3.14 (set in `.python-version`; `uv` will download it if needed)
- [uv](https://docs.astral.sh/uv/) for the virtual environment
- A Sarvam API key from [indus.sarvam.ai](https://indus.sarvam.ai)

## Setup

```bash
git clone https://github.com/Pawankumarsani/Healthcare_chatbot.git
cd Healthcare_chatbot

uv venv                  # create the virtual environment
uv sync                  # install dependencies from uv.lock
source .venv/bin/activate
```

Create a `.env` file:

```env
SARVAM_API_KEY="your-key-here"
```

## Run

```bash
uv run main.py
```

This sends one test question ("What are the symptoms of migraine?") and prints the answer. Change that string at the bottom of `main.py` to try something else — for example `"Book me with Dr. Rao tomorrow"` to see the approval step.

## Model settings

The model is set up in `main.py`:

```python
llm = ChatSarvam(model="sarvam-105b", temperature=0.0)
```

Use `temperature=0.0` for consistent, factual answers. Use `max_tokens` to limit reply length.

Two things in the current code need fixing:

- **`max_new_tokens=512` does nothing.** The correct parameter is `max_tokens`. Unknown parameters are ignored silently.
- **`chat_model = ChatSarvam(llm=llm)` creates a new model** and throws away the settings above it, so `temperature=0.0` never reaches the API. Pass `llm` straight to `create_agent(model=llm, ...)` and delete that line.

## Project files

```
Healthcare_chatbot/
├── main.py            # model, guardrails, tools, agent, test run
├── pyproject.toml     # dependencies
├── uv.lock            # exact versions
├── requirements.txt
├── .python-version    # 3.14
├── .env               # your API key (not committed)
└── README.md
```

Everything is in `main.py` for now.

## Limitations

- Guardrail 1 only checks the **first** message, so a blocked topic raised later in a chat is not caught.
- Guardrail 2 covers only email and card numbers. Names, phone numbers and ID numbers are not hidden.
- `book_appointment` returns a confirmation text — it does not book anything.
- Conversation memory is in-memory only, so it is lost when the script stops.
- No UI and no tests. `main.py` runs one query and exits.
- This is not a medical device. It does not diagnose or prescribe. Always consult a doctor.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `TypeError: str expected, not NoneType` | `.env` is missing — add `SARVAM_API_KEY` |
| `401` error from Sarvam | Key is wrong or expired — generate a new one |
| `ModuleNotFoundError: langchain_sarvam` | Activate the environment, then `uv sync` |
| Reply stops mid-sentence | Set `max_tokens` on `ChatSarvam` |

