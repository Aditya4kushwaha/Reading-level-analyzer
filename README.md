# 📚 Reading Level Analyzer

An AI-powered web application that analyses the reading difficulty of any text, classifying it as **Easy**, **Medium**, or **Advanced** — with confidence scores, detailed explanations, 15+ readability statistics, and actionable simplification suggestions.

Built with **Python · Streamlit · LangChain · Google Gemini**.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🤖 AI Classification | Gemini 1.5 Flash via LangChain classifies text as Easy / Medium / Advanced |
| 📊 Confidence Score | 0-100% confidence with animated gauge |
| 🧠 AI Explanation | Detailed reasoning for the classification |
| 📈 15+ Statistics | Flesch, Kincaid, Gunning Fog, SMOG, Dale-Chall, TTR, and more |
| 💡 Suggestions | Actionable tips to simplify the text |
| 📄 File Upload | Supports `.txt` and `.pdf` files |
| ⚖️ Text Comparison | Side-by-side analysis of two texts |
| 🕒 History | Session-based analysis history |
| ⬇️ Reports | Download JSON or plain-text reports |
| 🌙 Dark Mode | Dark-mode friendly Streamlit UI |

---

## 🗂️ Project Structure

```
reading-level-analyzer/
├── app.py            ← Streamlit UI (tabs: Analyze / Compare / History)
├── analyzer.py       ← LangChain + Gemini integration (core engine)
├── prompts.py        ← LangChain PromptTemplates
├── utils.py          ← Text statistics, PDF extraction, helpers
├── requirements.txt  ← Python dependencies
├── .env              ← API key (not committed to git)
└── README.md
```

---

## 🚀 Quick Start

### 1 — Prerequisites

- Python 3.10+
- A free Google AI Studio API key → https://aistudio.google.com/app/apikey

### 2 — Clone / Download

```bash
git clone https://github.com/your-username/reading-level-analyzer.git
cd reading-level-analyzer
```

### 3 — Create a virtual environment

```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 4 — Install dependencies

```bash
pip install -r requirements.txt
```

### 5 — Set your API key

Open `.env` and replace the placeholder:

```env
GOOGLE_API_KEY=AIzaSy...your_real_key_here
```

### 6 — Run the app

```bash
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**.

---

## 🏗️ Architecture

```
User Input
    │
    ▼
Streamlit UI  (app.py)
    │
    ├─ Text statistics ──► utils.py  (textstat + NLTK)
    │
    └─ AI Analysis ──────► analyzer.py
                                │
                        LangChain Chain:
                        PromptTemplate (prompts.py)
                             │
                        ChatGoogleGenerativeAI
                        (gemini-1.5-flash)
                             │
                        _GeminiJsonParser
                             │
                        Validated Result Dict
```

### LangChain Chain

```python
chain = READING_LEVEL_PROMPT | ChatGoogleGenerativeAI(...) | _GeminiJsonParser()
result = chain.invoke({"text": user_text})
```

The pipe `|` operator builds a **RunnableSequence**:
1. `READING_LEVEL_PROMPT` formats the text into the system prompt
2. `ChatGoogleGenerativeAI` sends it to Gemini and returns an AIMessage
3. `_GeminiJsonParser` strips markdown fences and parses the JSON

---

## 📊 Readability Metrics

| Metric | Description |
|--------|-------------|
| Flesch Reading Ease | 0–100; higher = easier (90+ = very easy) |
| Flesch-Kincaid Grade | US school grade level |
| Gunning Fog Index | Years of education needed |
| SMOG Index | Grade level based on polysyllabic words |
| Dale-Chall Score | Difficulty vs a list of common words |
| Auto Readability Index | Grade level from chars per word + words per sentence |
| Vocabulary Richness (TTR) | Unique words / total words |

---

## 🔧 Configuration

All configuration lives in `.env`:

```env
GOOGLE_API_KEY=your_key   # Required
```

Model settings can be adjusted in `analyzer.py`:

```python
MODEL_NAME  = "gemini-1.5-flash"   # or gemini-1.5-pro for higher quality
TEMPERATURE = 0.2                   # 0 = deterministic, 1 = creative
MAX_TOKENS  = 1024
```

---

## 🛡️ Error Handling

| Scenario | Behaviour |
|----------|-----------|
| Empty text | Friendly warning, no API call |
| Text < 10 words | Friendly warning |
| Invalid API key | Clear error message in sidebar |
| API quota exceeded | Detected and shown as readable error |
| PDF extraction failure | Error with instructions |
| Malformed JSON from API | Fence-stripping + fallback parser |

---

## 🧪 Sample Texts

**Easy:**
> The cat sat on the mat. It was a big cat. The mat was red. The cat liked to sleep.

**Medium:**
> Climate change refers to long-term shifts in global temperatures and weather patterns. While some changes are natural, human activities since the 1800s have been the primary driver.

**Advanced:**
> The epistemological implications of quantum superposition challenge classical notions of determinism, suggesting that the act of measurement itself collapses probabilistic wave functions into discrete observable states.

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `streamlit` | Web UI |
| `langchain` | LLM chain orchestration |
| `langchain-google-genai` | Gemini integration |
| `google-generativeai` | Google AI SDK |
| `python-dotenv` | `.env` file loading |
| `pydantic` | Data validation |
| `textstat` | Readability formulas |
| `nltk` | Sentence tokenisation |
| `pypdf` | PDF text extraction |

---

## 📄 License

MIT — free to use, modify, and distribute.
