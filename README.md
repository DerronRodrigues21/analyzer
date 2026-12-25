# Analyzer

A **100% local-first NLP & conversational dynamics pipeline** for analyzing sentiment, multi-label emotions, and interaction patterns in timestamped chat logs (`.txt`, `.html`, or `.csv`).

No cloud APIs. No telemetry. All inference runs locally on your machine using Apple Silicon **MPS**, CUDA, or CPU—and every chart below is generated from the synthetic `data/sample/demo_chat.txt` fixture.

---

## Why Informal Chat Logs Need a Custom Pipeline

Standard sentence-level sentiment tools break down on asynchronous messaging threads:

1. **Rapid-fire message bursts:** Speakers frequently split a single thought across 2–4 short lines within seconds. Merging consecutive messages from the same speaker within a configurable turn window (`--turn-gap 2` minutes) restores context before scoring.
2. **Slang & emoji nuance (Two-Stage Cascade):** Rule-based lexicons like VADER—and even social transformers like RoBERTa and GoEmotions—frequently misread casual shorthand (`u`, `rn`, `ngl`, `icl`) and context-dependent banter/emojis (`tf`, `na`, `😭😭`, `💀`).
   - **Stage 1 (Deterministic Shorthand Normalization):** Expands unambiguous shorthand on a scoring copy (`config/nuance_glossary.json`, plus optional private JSON overrides) without blindly rewriting context-dependent emojis like `😭` or `💀`.
   - **Stage 2 (Local LLM Cascade Judge — Joint Sentiment & Emotion Calibration):** Automatically routes ambiguous turns (VADER vs. RoBERTa disagreements, RoBERTa vs. GoEmotions polarity conflicts such as banter/mock anger, context-dependent emojis `😭`/`💀`, `tf`/`na`, or custom nuance terms) along with surrounding turns and nuance notes to a local Ollama model (e.g., `gemma3:12b`) for context-aware structured JSON re-scoring of both sentiment and emotion.
3. **Export noise:** System notices, empty placeholders, and shared link blocks skew polarity scores if treated as dialogue. The parser classifies them separately so they feed **engagement metrics** (media, links, reactions) without polluting NLP scores.
4. **Beyond positive/negative:** Scoring each merged turn with **`SamLowe/roberta-base-go_emotions`** captures 28 nuanced emotions (*approval, admiration, curiosity, amusement, joy, excitement, gratitude, annoyance, confusion*, etc.).

---

## Privacy-First Design

- **Fully offline after initial model download:** Once Hugging Face caches the two RoBERTa models locally, future runs work completely offline (`HF_HUB_OFFLINE=1`).
- **Speaker anonymization (`--anonymize`):** Maps speakers to `Speaker A`, `Speaker B`, ... across both message senders **and** reaction strings (longest-name-first scrubbing to prevent partial substring leaks).
- **Safe `.gitignore`:** Blocks `data/private/`, `outputs/`, `*.html`, `.venv/`, and caches out of the box.

---

## Sample Outputs (Synthetic Demo Chat)

Generated from [demo_chat.txt](data/sample/demo_chat.txt) (375 synthetic messages across 60 sessions between two fictional collaborators, Jan–Apr 2026):

| Metric | Value |
| --- | --- |
| Merged text turns | 313 |
| Session-level emotional mirroring | `r = 0.464` (`p = 0.0002`, `n = 60` sessions) |
| VADER vs. Twitter-RoBERTa agreement | 68.1% (`r = 0.648`, 100 disagreements) |

### Sentiment Trajectory & Volume
![Sentiment Timeline](docs/sample_outputs/01_sentiment_timeline.png)

### Emotion Breakdown (GoEmotions)
![Emotion Breakdown](docs/sample_outputs/02_emotion_breakdown.png)

### Activity & Sentiment Heatmap (Day × Hour)
![Activity Heatmap](docs/sample_outputs/03_activity_heatmap.png)

### Conversational Dynamics & Emotional Mirroring
![Conversational Dynamics](docs/sample_outputs/04_conversational_dynamics.png)

### Baseline vs. Transformer Model Comparison
![Model Comparison](docs/sample_outputs/05_model_comparison.png)

---

## Project Structure

```text
analyzer/
├── app.py                      # Local interactive Streamlit dashboard
├── pyproject.toml              # Package metadata, deps & `analyzer` CLI entry point
├── config/
│   └── nuance_glossary.json    # Public shorthand normalizations & nuance notes
├── data/
│   └── sample/
│       └── demo_chat.txt       # Synthetic multi-month demo transcript
├── docs/
│   └── sample_outputs/         # Charts, metrics.json & summary.md from demo_chat.txt
├── src/
│   └── analyzer/
│       ├── parser.py           # Parses .txt transcripts, HTML exports & .csv logs
│       ├── preprocess.py       # Anonymizer, session splitter & burst-turn merger
│       ├── nuance.py           # Stage 1 shorthand normalizer & Stage 2 Ollama cascade judge
│       ├── sentiment.py        # VADER + Twitter-RoBERTa + GoEmotions (MPS/CUDA/CPU)
│       ├── dynamics.py         # Initiations, latency, mirroring, heatmaps & model diff
│       ├── visualize.py        # High-DPI PNG charts, summary.md & metrics.json
│       ├── tracker.py          # Local gitignored run snapshots & cross-run comparison graph
│       ├── rag.py              # Local BM25 hybrid RAG + Ollama streaming client
│       └── cli.py              # `analyzer run` and `analyzer convert` commands
└── tests/
    └── test_pipeline.py        # Unit & end-to-end tests
```

---

## Quickstart

### 1. Install in a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,dashboard]"
```
*(Tip for macOS + Python 3.14 inside iCloud-synced folders like `Desktop`/`Documents`: if macOS flags `.pth` files in `.venv` as hidden, use `pip install ".[dev,dashboard]"` non-editable instead.)*

### 2. Run the CLI pipeline

```bash
# Full transformer pipeline (VADER + Twitter-RoBERTa + GoEmotions)
analyzer run \
  --input data/sample/demo_chat.txt \
  --output docs/sample_outputs \
  --anonymize

# Fast baseline-only smoke test (VADER only, no model download)
analyzer run \
  --input data/sample/demo_chat.txt \
  --output outputs/fast_demo \
  --fast
```

#### Useful flags
- `--anonymize` — scrub speaker names from senders and reactions (`Speaker A`, `Speaker B`, ...)
- `--fast` — skip transformer models and run VADER only
- `--session-gap 180` — silence gap in minutes defining a new session (default: `180`)
- `--turn-gap 2` — max gap in minutes to merge rapid-fire messages into one turn (default: `2`)
- `--batch-size 32` — transformer inference batch size (default: `32`)
- `--glossary path/to/custom.json` — merge a private slang/nuance glossary with `config/nuance_glossary.json`
- `--no-normalize` — disable Stage 1 shorthand normalization before scoring
- `--llm-judge` — run Stage 2 local Ollama cascade judge on ambiguous/conflicting turns (`--ollama-model gemma3:12b`, `--max-judge-turns 150`)
- `--track` / `--tag <label>` — save a local run snapshot to gitignored `outputs/runs/` and refresh `run_comparison.png`
- `--no-csv` — skip writing `turns_scored.csv` (write only charts, `metrics.json`, and `summary.md`)

### 3. Convert HTML chat exports to chronological `.txt`

```bash
analyzer convert --input /path/to/html_export_or_folder
```

### 4. Launch the local Streamlit dashboard

```bash
streamlit run app.py
```

Upload any `.txt`, `.html`, or `.csv` log locally in your browser (or click **Load Demo Chat**). Uploaded files are processed in a temporary local file and deleted immediately after parsing.

In addition to the 5 chart tabs, the dashboard includes three verification, chat, and experiment-tracking tabs:
- **Inspect & Audit** — Run the **Local LLM Nuance Judge** on flagged ambiguous/conflicting turns (with live progress + sentiment/emotion override explanations), browse turn predictions, and run a blind random spot-check comparing `RoBERTa + LLM`, `Raw RoBERTa`, and `VADER` accuracy %.
- **Ask the Model** — Connect to a local [Ollama](https://ollama.com) server (`localhost:11434`) to ask questions about the chat and classifier outputs using stdlib BM25 + temporal/sentiment/emotion hybrid RAG (`src/analyzer/rag.py`) and your nuance glossary. Zero data leaves your machine.
- **Run History** — Tracks every local run (gitignored in `outputs/runs/`) and auto-updates a 2×2 `run_comparison.png` comparing sentiment, label shifts, mirroring `r`, LLM flips, and saved human-audit accuracy across runs.

### 5. Run offline (after models are cached once)

```bash
HF_HUB_OFFLINE=1 analyzer run --input /path/to/chat.txt --output outputs/run1 --anonymize
```

### 6. Run tests

```bash
pytest -v
```

---

## Supported Input Formats

- **`.txt` transcript:** Optional metadata header ending in `====...`, followed by `[Mon DD, YYYY H:MM am/pm] Sender: message` entries (with indented continuations for multiline text, reactions, media references, and shared link blocks).
- **`.html` / folder of `message_*.html`:** Parsed directly via stdlib `HTMLParser` and reversed into chronological order.
- **`.csv`:** Must include `timestamp`, `sender`, and `text` columns.

---

## License

MIT — see [LICENSE](LICENSE).
