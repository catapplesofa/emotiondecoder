# Emotion Decoder

Analyzing the hidden emotions behind a behavior.

Describe something you did, such as *"I've been scrolling my phone for two hours,"* and Emotion Decoder suggests the emotional patterns that may be driving it, such as avoidance coping or uncertainty anxiety. Each pattern comes with a short explanation and a confidence score.

Built with Mindful Makers in Cambridge, MA (March 2026).

## How it works

There was no ready-made dataset or model that maps behaviors to the emotions behind them, so Emotion Decoder treats the task as **zero-shot classification**. It uses [facebook/bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli), a model trained on natural language inference, to score a free-text description against 20 emotional patterns written in plain English. These patterns fall into three groups:

- **Core emotional drivers**, such as fear response, shame reaction and overwhelm
- **Coping patterns**, such as avoidance coping, people-pleasing and rumination
- **Cognitive mechanisms**, such as catastrophizing and black-and-white thinking

Patterns that score at least 70% of the top score are returned, each with a strength band (Very strong / Strong / Moderate / Weak).

## Project structure

```
backend/      FastAPI service (main.py) and classifier (model.py)
frontend/     Single-page React UI (index.html)
notebooks/    Original Colab prototype
eval/         Evaluation datasets and experiments (planned)
render.yaml   Render deployment config
```

## Running locally

**Backend** (Python 3.12):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The first run downloads the model (about 1.6 GB). The API is then available at `http://localhost:8000`:

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I have been scrolling my phone for two hours"}'
```

**Frontend**: open `frontend/index.html` in a browser while the backend is running. It sends requests to `http://localhost:8000` by default (`API_BASE` in `index.html`).

## Roadmap

**Level 2: Functional MVP**
- [ ] Backend hardening: health check, timeouts, clearer errors, logging, restricted CORS
- [ ] Configurable API URL, plus loading, error and empty states in the frontend
- [ ] Tests (API and model) with CI on GitHub Actions
- [ ] Docker setup and a public deployment (the model needs more memory than Render's free tier)

**Level 3: Technical deep dive**
- [ ] Redesign the label set into three separate groups
- [ ] Build a hand-labeled evaluation set plus a mapped proxy dataset (EmpatheticDialogues)
- [ ] Compare against baselines: keyword lexicon, BART-MNLI, DeBERTa-v3 zero-shot, embedding similarity, LLM prompting
- [ ] Measure macro-F1, top-3 accuracy, calibration and latency; run error analysis
- [ ] Write up results and limitations

## Disclaimer

Emotion Decoder is a self-reflection tool, not a clinical or diagnostic instrument.
