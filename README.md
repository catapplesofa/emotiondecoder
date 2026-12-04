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

### Closing the loop: suggestions

Knowing the pattern is only half of it, so for the top two patterns the app also offers a next step from a curated library (`backend/data/suggestions.json`):

- **A reflective question**, such as "What feeling are you stepping away from when you avoid this?"
- **A small practice of about two minutes**, such as "the 5-minute start" for avoidance coping
- **What it's based on**: an established technique from CBT, DBT, ACT or self-compassion research, with a free "learn more" link from CCI, NHS Every Mind Matters, self-compassion.org or Greater Good in Action
- **A "Did this help?" vote.** Only the pattern and the vote are stored, never the person's text.

### Safety

Before any analysis, the text is checked for crisis language, such as mentions of suicide or self-harm. If it's found, the app skips the analysis and shows support resources instead (988 in the US, Samaritans in the UK and Ireland, and findahelpline.com elsewhere). This works even while the model is still loading. The check is a broad keyword list, which favors showing resources when in doubt, but it can still miss indirect wording.

## Project structure

```
backend/      FastAPI service (main.py), settings (config.py), classifier (model.py),
              suggestions and crisis check (suggestions.py), feedback storage (feedback.py),
              suggestion library (data/suggestions.json), tests/
frontend/     Single-page React UI (index.html) and backend address (config.js)
notebooks/    Original Colab prototype
eval/         Evaluation datasets and experiments (planned)
deploy/       Hugging Face Space page (README with Space settings)
scripts/      dev.sh: start the API and page together
.devcontainer/  GitHub Codespaces / dev container setup
```

## Run it in GitHub Codespaces (nothing installed on your computer)

1. On the repo page, click **Code → Codespaces → Create codespace on main**.
2. Wait for setup to finish. The first time takes several minutes, because it installs PyTorch and downloads the model; later starts are quick.
3. In the codespace terminal, run:

   ```bash
   bash scripts/dev.sh
   ```

4. Open the link it prints (the forwarded port 8000 address ending in `/app/`). The page shows a warming-up notice for about a minute while the model loads.

Stop the codespace when you're done (**Codespaces → ⋯ → Stop codespace**) so it doesn't use up your free monthly hours, and delete it if you won't need it again.

`scripts/dev.sh` also works on any machine with the dependencies installed. It serves the page and the API together at `http://localhost:8000/app/`.

## Running locally

**Backend** (Python 3.12):

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

The server starts right away and loads the model in the background. The first run downloads it (about 1.6 GB). Check progress with:

```bash
curl http://localhost:8000/health
```

It returns `200 {"status": "ok"}` once the model is ready, and `503` with `"loading"` or `"error"` before that. Then try an analysis:

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "I have been scrolling my phone for two hours"}'
```

**Frontend**: open `frontend/index.html` in a browser while the backend is running, or serve the folder (`python -m http.server 5500` inside `frontend/`). On load, the page checks `/health`:

- While the model warms up, it shows a loading notice and keeps checking every few seconds.
- If the server can't be reached or the model failed to load, it says so and offers a Retry button.

The backend address comes from `frontend/config.js` (default `http://localhost:8000`); change `apiBase` there when deploying. For local testing you can override it with `?api=<url>`, e.g. `index.html?api=http://localhost:9000`. The override only works when the page itself is opened locally, so a shared link can't redirect someone's text to another server.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | `200` when the model is ready; `503` while it loads or if it failed |
| `POST /analyze` | Body `{"text": "..."}`. Returns `patterns` (name, description, score, band), `suggestions` for the top two patterns (question, practice, based_on, learn_more), and `crisis`, which is `null` unless crisis language was detected; in that case it holds support resources and `patterns` is empty |
| `POST /feedback` | Body `{"pattern": "Overwhelm", "helpful": true}`. Records a "Did this help?" vote |
| `GET /feedback/summary` | Vote counts per pattern |

Every error response has the form `{"detail": "<readable message>"}`:

| Status | When |
|---|---|
| `422` | Empty, missing or too-long text, or invalid JSON |
| `503` | Model still loading or failed to load, or the server is busy |
| `504` | Analysis took longer than the timeout |
| `500` | Unexpected error; details are logged on the server, not returned |

Each response carries an `X-Request-ID` header that matches the server log line. The text people submit is never logged.

## Configuration

Set these environment variables to change the defaults:

| Variable | Default | Purpose |
|---|---|---|
| `ALLOWED_ORIGINS` | localhost dev ports and `null` | Comma-separated origins allowed to call the API (CORS). `null` allows `index.html` opened from disk. Set this to the frontend's URL in production. |
| `MODEL_NAME` | `facebook/bart-large-mnli` | Hugging Face zero-shot model to load |
| `MAX_TEXT_LENGTH` | `2000` | Maximum characters per request |
| `INFERENCE_TIMEOUT_SECONDS` | `30` | Time limit per analysis, including waiting for a free slot |
| `MAX_CONCURRENT_INFERENCES` | `2` | Analyses that can run at once |
| `LOG_LEVEL` | `INFO` | Python log level |
| `SERVE_FRONTEND_DIR` | empty (off) | Also serve the page at `/app/` from this folder, so the page and API share one address. Used by `scripts/dev.sh`; leave unset in production. |
| `FEEDBACK_PATH` | a file in the system temp folder | Where votes are appended, as JSON lines. A free Hugging Face Space wipes its disk on restart, so votes there are short-term. |

## Tests

The tests replace the model with a stub, so they run in seconds without installing PyTorch:

```bash
cd backend
pip install -r requirements-dev.txt
python -m pytest
```

They also run on every push and pull request through GitHub Actions.

## Deployment

- **Backend:** a [Hugging Face Space](https://huggingface.co/docs/hub/spaces-sdks-docker) built from `backend/Dockerfile`. The free CPU tier has enough memory for BART-large.
- **Frontend:** GitHub Pages, at `https://catapplesofa.github.io/emotiondecoder/`.

Both deploy through GitHub Actions on every push to `main` that touches their folder. Each workflow skips itself until it's configured. The backend workflow runs the tests before deploying.

### One-time setup

1. **Create the Space.** Sign in at huggingface.co and choose **New Space**.
   - Name it, e.g. `emotion-decoder`
   - SDK: **Docker**, template **Blank**
   - Hardware: **CPU basic** (free), visibility **Public**
2. **Allow the frontend to call it.** In the Space's **Settings → Variables and secrets**, add a variable named `ALLOWED_ORIGINS` with the value `https://catapplesofa.github.io`.
3. **Create a token.** In Hugging Face, go to **Settings → Access Tokens** and create a token with write access to that Space.
4. **Add the settings in GitHub.** In this repo, go to **Settings → Secrets and variables → Actions**:
   - Secret `HF_TOKEN`: the token from step 3
   - Variable `HF_SPACE`: `<your-hf-username>/emotion-decoder`
   - Variable `API_BASE`: the Space's direct URL, e.g. `https://<your-hf-username>-emotion-decoder.hf.space`. To get the exact URL, open the Space's **⋯ → Embed this Space** menu and copy **Direct URL**.
5. **Turn on Pages.** In this repo's **Settings → Pages**, set **Source** to **GitHub Actions**.
6. **Deploy.**
   - In the **Actions** tab, run **Deploy backend to Hugging Face**. The first build takes about 10 minutes, because it installs PyTorch and downloads the model.
   - When `<API_BASE>/health` returns `{"status": "ok"}`, run **Deploy frontend to GitHub Pages**.

### Things to know

- A free Space goes to sleep after about 48 hours without visitors. The next visit wakes it, which takes a minute or two.
- While the Space is building or waking up, the page may say it can't reach the server. Click **Retry** after a moment.
- To run the backend image locally: `docker build -t emotiondecoder backend && docker run -p 7860:7860 emotiondecoder`. It needs about 4 GB of disk space.

## Roadmap

**Level 2: Functional MVP**
- [x] Backend hardening: health check, timeouts, clearer errors, logging, restricted CORS
- [x] Configurable API URL, plus loading, error and empty states in the frontend
- [x] Backend tests (API, model logic, settings) with CI on GitHub Actions
- [ ] Frontend tests and a smoke test against the real model
- [x] Docker setup and deploy workflows (Hugging Face Spaces backend, GitHub Pages frontend)
- [ ] Complete the one-time deployment setup and verify the live app
- [x] Suggestions for the top patterns, a crisis-language safety check, and "Did this help?" feedback
- [ ] Have the suggestion library reviewed by a qualified mental-health professional
- [ ] Store feedback somewhere persistent (e.g. a Hugging Face dataset), and add a model-based crisis check alongside the keyword list

**Level 3: Technical deep dive**
- [ ] Redesign the label set into three separate groups
- [ ] Build a hand-labeled evaluation set plus a mapped proxy dataset (EmpatheticDialogues)
- [ ] Compare against baselines: keyword lexicon, BART-MNLI, DeBERTa-v3 zero-shot, embedding similarity, LLM prompting
- [ ] Measure macro-F1, top-3 accuracy, calibration and latency; run error analysis
- [ ] Write up results and limitations

## Disclaimer

Emotion Decoder is a self-reflection tool, not a clinical or diagnostic instrument.
