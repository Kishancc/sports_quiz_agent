# 🏆 AI-Powered Sports Quiz Generation Agent

A Streamlit web app that generates fresh, factually-grounded multiple-choice
sports quizzes using **Retrieval-Augmented Generation (RAG)** — combining a
local **ChromaDB** vector store of historic sports facts with **live web
search** for recent news, then handing both to an LLM to write the quiz.

## How it works

```
User picks Sport + Difficulty
        │
        ▼
 ┌─────────────────────────┐
 │   RAG Orchestration      │
 │   (src/generator.py)     │
 └─────────────────────────┘
    │                    │
    ▼                    ▼
ChromaDB query      DuckDuckGo search
(historic facts,    (recent tournament
 semantic search,    news, live results)
 filtered by sport)
    │                    │
    └────────┬───────────┘
             ▼
   Merged context → LLM prompt
   (JSON-mode response for
    reliable parsing)
             │
             ▼
   Structured QuizQuestion objects
             │
             ▼
   Rendered in Streamlit UI
   (click-to-reveal answers)
```

This keeps the model **grounded**: it's explicitly instructed to only use
facts present in the retrieved context, which reduces hallucination compared
to asking it to generate trivia from memory alone.

## Project structure

```
sports-quiz-agent/
├── .env.example          # Template for your API key — copy to .env
├── .gitignore
├── requirements.txt
├── README.md
├── data/
│   └── sports_facts.json # Offline knowledge base (5 sports, 27 facts)
├── chroma_db/             # Auto-created vector store (persisted to disk)
├── src/
│   ├── config.py          # Env vars, paths, constants
│   ├── database.py        # ChromaDB: populate + query
│   ├── search.py           # Live DuckDuckGo web search
│   └── generator.py       # RAG orchestration + LLM call + JSON parsing
└── app.py                  # Streamlit dashboard (entry point)
```

## Setup

**1. Prerequisites:** Python 3.9–3.11 (ChromaDB's native dependencies are
most reliable on these versions).

**2. Create a virtual environment:**

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

**3. Install dependencies:**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. Add your API key:**

```bash
cp .env.example .env
# then edit .env and paste your real OPENAI_API_KEY
```

**5. Run the app:**

```bash
streamlit run app.py
```

The app will open in your browser. On first launch, it automatically
vectorizes `data/sports_facts.json` into `chroma_db/` — you don't need to run
a separate ingestion script.

## Using the app

1. Pick a **sport** and **difficulty** in the sidebar.
2. Click **Generate Fresh Quiz** — the agent retrieves historic facts +
   live news, then generates 4–5 MCQs grounded in that context.
3. Click **Show Answer** under any question to reveal the correct option
   and explanation.
4. Click **Regenerate** to get a *different* set of questions for the same
   sport/difficulty — the model is told to avoid repeating what's on screen.
5. Expand **Inspect Ground Truth** to audit exactly what context the model
   was given (useful for verifying factual accuracy).
6. Use **Download quiz as text** to grab a copy-paste-ready version for
   social posting.

## Adding more sports / facts

Edit `data/sports_facts.json` and add objects in the form:

```json
{ "sport": "Hockey", "fact": "Your fact here." }
```

Then also add `"Hockey"` to `SUPPORTED_SPORTS` in `src/config.py`. The next
time the app starts, `setup_and_populate_db()` will detect the new fact count
and index the additions automatically.

## Design notes / choices made

- **JSON mode over regex parsing:** the LLM is asked to return
  `response_format={"type": "json_object"}` rather than a free-text template.
  This avoids the classic RAG pitfall where the model writes `A.` instead of
  `A)` and breaks a regex parser.
- **Metadata-filtered vector search:** ChromaDB facts are tagged with a
  `sport` field and queried with a `where` filter, so a Football quiz can
  never accidentally pull in Cricket facts even if the embeddings are close.
- **Fail-soft web search:** if DuckDuckGo is rate-limited or unreachable,
  `search.py` returns a placeholder string instead of crashing the whole
  pipeline — the quiz can still be generated from ChromaDB facts alone.
- **Regeneration avoids repeats:** the previous quiz's questions are passed
  back into the prompt as an explicit "do not repeat" list.

## Troubleshooting

| Problem | Fix |
|---|---|
| `sqlite3` version error from ChromaDB | `pip install pysqlite3-binary` — `src/database.py` already has a shim that swaps it in automatically if the package is present. |
| `No OpenAI API key found` warning | Make sure `.env` exists (not `.env.example`) and contains a valid `OPENAI_API_KEY`. |
| Web search returns "No recent search engine updates" | DuckDuckGo occasionally rate-limits or blocks requests from cloud/shared IPs. This is handled gracefully — the quiz still generates using ChromaDB facts. Retry after a minute, or reduce `WEB_SEARCH_MAX_RESULTS`. |
| Model returns unparseable output | `generator.py` raises a clear `QuizGenerationError` shown in the UI rather than crashing silently. Retrying (or switching to a stronger model like `gpt-4o`) usually resolves it. |
| First run is slow | ChromaDB downloads a small embedding model (MiniLM, ~90MB) the first time it runs. Subsequent runs use the cached copy. |

## Tech stack

`streamlit` · `chromadb` · `ddgs` (DuckDuckGo search) · `openai` ·
`python-dotenv`
