# Emotion Decoder

Analyzing the hidden emotions behind a behavior.

Describe something you did, such as *"I've been scrolling my phone for two hours,"* and Emotion Decoder suggests the emotional patterns that may be driving it, such as avoidance coping or uncertainty anxiety. Each pattern comes with a short explanation and a confidence score.

Built with Mindful Makers in Cambridge, MA (March 2026).

## How it works

There was no ready-made dataset or model that maps behaviors to the emotions behind them, so Emotion Decoder treats the task as **zero-shot classification**. It uses [facebook/bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli), a model trained on natural language inference, to score a free-text description against 20 emotional patterns written in plain English. These patterns fall into three groups:

- **Core emotional drivers**, such as fear response, shame reaction and overwhelm
- **Coping patterns**, such as avoidance coping, people-pleasing and rumination
- **Cognitive mechanisms**, such as catastrophizing and black-and-white thinking

Zero-shot models prefer some labels regardless of the text; BART, for example, rates *Avoidance coping* highly even for *"I bought groceries on the way home."* So before ranking, the app subtracts each label's **usual score**: its average on 24 everyday, neutral sentences, measured once per model and stored in `shared/label_baselines.json`. Labels are then ranked by how much more the description points to them than everyday behavior does.

The app shows the **top 3 patterns in order** ("Most likely", then "Also possible"), without percentages. Raw zero-shot scores proved badly overconfident in testing, and corrected scores aren't percentages. On the held-out test set, this correction raised top-3 accuracy from 45% to 71% for BART and from 37% to 47% for the in-browser model (see `eval/README.md`).

### Two ways to run the model

| | In the browser (public site) | On a server (`backend/`) |
|---|---|---|
| Model | [DeBERTa-v3-xsmall zero-shot](https://huggingface.co/MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33), 8-bit (about 96 MB download, cached after the first visit) | BART-large-MNLI (about 1.6 GB) |
| Runs on | The visitor's device, via [transformers.js](https://huggingface.co/docs/transformers.js) in a Web Worker | A server with about 3 GB of RAM |
| Privacy | The text never leaves the device | The text is sent to the server (never logged) |
| Speed | About 1–2 s per analysis on a laptop after loading | About 1–3 s on a small CPU |
| Feedback votes | Not collected (no server) | Stored by `/feedback` |

Both use the same labels, suggestions and crisis phrases from `shared/`, and the same post-processing: `frontend/engine.js` mirrors `backend/model.py` and `backend/suggestions.py`.

**Why the public site doesn't use BART on a server:** cost. BART-large needs a machine with about 3 GB of memory running around the clock, and free hosting no longer covers it:
- Hugging Face Spaces' free CPU tier has no quota on new accounts (as of late 2026), so the Space stays paused.
- Render's free tier has only 512 MB of memory.
- Paid options cost real money for a portfolio project. Hugging Face's smallest paid CPU is about $0.03/hour, roughly $22 a month if always on.

Running a smaller model in the visitor's browser costs nothing and is always available. The trade-off is accuracy. The backend, Dockerfile and deploy workflow are all ready, so hosting BART is a future step that only needs paid or sponsored hardware (see [Deployment](#deployment)).

**Accuracy:** the small browser model is clearly less accurate than BART. With both corrected, BART's top-3 accuracy on the test set is 71% versus 47% for the browser model. Measuring this properly was part of Level 3; see `eval/README.md`.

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
shared/       Labels, suggestion library, crisis phrases, and shared test cases
              (read by both the backend and the page)
backend/      FastAPI service (main.py), settings (config.py), classifier (model.py),
              suggestions and crisis check (suggestions.py), feedback storage (feedback.py),
              shared/ loader (shared_data.py), tests/
frontend/     Page (index.html), engine choice (config.js), browser and server engines
              (engine.js), in-browser model runner (worker.js), tests/
notebooks/    Original Colab prototype
eval/         Hand-labeled evaluation set, labeling guide, experiment harness (run_eval.py)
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

**Frontend**: the easiest way is `bash scripts/dev.sh`, which serves the page from the backend at `http://localhost:8000/app/` using the server engine. To try the in-browser engine locally, serve the page together with `shared/`, the same way the Pages workflow does:

```bash
mkdir -p /tmp/site/shared && cp frontend/*.js frontend/index.html /tmp/site/ && cp shared/*.json /tmp/site/shared/
python -m http.server 5500 --directory /tmp/site   # then open http://localhost:5500/
```

`frontend/config.js` chooses the engine: `browser` by default, and `server` when the page is served at `/app/`. For local testing you can override it with `?engine=browser`, or with `?api=<backend url>` for the server engine. Overrides only work when the page itself is opened locally, so a shared link can't send someone's text to another server.

Either way, the page shows the model's status: a download progress bar (browser), or a warming-up notice with checks every few seconds (server). On failure it shows a Retry button.

## API

| Endpoint | Description |
|---|---|
| `GET /health` | `200` when the model is ready; `503` while it loads or if it failed |
| `POST /analyze` | Body `{"text": "..."}`. Returns `patterns`, the top 3 after label-bias correction (name, description, rank), `suggestions` for the top two patterns (question, practice, based_on, learn_more), and `crisis`, which is `null` unless crisis language was detected; in that case it holds support resources and `patterns` is empty |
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

The in-browser engine's logic (label building, correction and ranking, suggestions, crisis check) has its own tests, run with Node 22 or later:

```bash
node --test frontend/tests/*.test.mjs
```

The crisis-check cases (`shared/test_cases/crisis_cases.json`) and ranking cases (`shared/test_cases/ranking_cases.json`, the expected top 3 under each model's correction) are run by both test suites, so the Python and JavaScript versions can't drift apart. All tests run on every push and pull request through GitHub Actions.

## Deployment

**Public site:** GitHub Pages at `https://catapplesofa.github.io/emotiondecoder/`, running the model **in the visitor's browser**. It needs no server, so it's free and always on.

The Pages workflow tests the engine, then publishes the page plus `shared/` on every push to `main` that touches `frontend/` or `shared/`. One-time setup: in this repo's **Settings → Pages**, set **Source** to **GitHub Actions**.

### Optional: hosting the BART backend

The backend can also run as a [Hugging Face Space](https://huggingface.co/docs/hub/spaces-sdks-docker) built from `backend/Dockerfile`, for example to demo the full-size model. **Note:** as of late 2026, new free Hugging Face accounts often have no free CPU quota, so the Space stays paused ("Quota exceeded for flavor cpu-basic") unless you upgrade or pay for hardware. The deploy workflow mirrors `backend/` and `shared/` to the Space on every push to `main` that touches them, and skips itself until it's configured.

#### One-time setup

1. **Create the Space.** Sign in at huggingface.co and choose **New Space**.
   - Name it, e.g. `emotion-decoder`
   - SDK: **Docker**, template **Blank**
   - Hardware: **CPU basic** (free), visibility **Public**
2. **Allow the frontend to call it.** In the Space's **Settings → Variables and secrets**, add a variable named `ALLOWED_ORIGINS` with the value `https://catapplesofa.github.io`.
3. **Create a token.** In Hugging Face, go to **Settings → Access Tokens** and create a token with write access to that Space.
4. **Add the settings in GitHub.** In this repo, go to **Settings → Secrets and variables → Actions**:
   - Secret `HF_TOKEN`: the token from step 3
   - Variable `HF_SPACE`: `<your-hf-username>/emotion-decoder`
5. **Deploy.** In the **Actions** tab, run **Deploy backend to Hugging Face**. The first build takes about 10 minutes, because it installs PyTorch and downloads the model. Check that `https://<your-hf-username>-<space-name>.hf.space/health` returns `{"status": "ok"}`.
6. **Point a page at it (optional).** Open a locally served page with `?api=<that URL>`, or set `engine: "server"` and `apiBase` in `frontend/config.js`.

#### Things to know

- A free Space goes to sleep after about 48 hours without visitors. The next visit wakes it, which takes a minute or two.
- While the Space is building or waking up, the page may say it can't reach the server. Click **Retry** after a moment.
- To run the backend image locally: `docker build -t emotiondecoder backend && docker run -p 7860:7860 emotiondecoder`. It needs about 4 GB of disk space.

## Roadmap

**Level 2: Functional MVP**
- [x] Backend hardening: health check, timeouts, clearer errors, logging, restricted CORS
- [x] Configurable API URL, plus loading, error and empty states in the frontend
- [x] Backend tests (API, model logic, settings) with CI on GitHub Actions
- [x] Frontend engine tests (Node), with crisis cases shared between both test suites
- [x] In-browser version: free, always-on public site where the text never leaves the device
- [x] Docker setup and deploy workflows (Hugging Face Spaces backend, GitHub Pages frontend)
- [x] Verify the live public site
- [x] Suggestions for the top patterns, a crisis-language safety check, and "Did this help?" feedback
- [ ] Have the suggestion library reviewed by a qualified mental-health professional
- [ ] Future: host the BART backend (paid or sponsored hardware) so the public site can offer the more accurate model, e.g. as a "full model" option, or by default if the browser model can't load
- [ ] Store feedback somewhere persistent (e.g. a Hugging Face dataset), and add a model-based crisis check alongside the keyword list

**Level 3: Technical deep dive**
- [ ] Compare the in-browser model (DeBERTa-v3-xsmall) with BART on the labeled test set: accuracy versus size and speed
- [ ] Redesign the label set into three separate groups
- [ ] Build a hand-labeled evaluation set plus a mapped proxy dataset (EmpatheticDialogues)
- [x] Hand-labeled evaluation set (208 rows, dev/test split) and labeling guide
- [x] Experiment harness: random and word-overlap floors, zero-shot models (BART, DeBERTa-v3 xsmall/base/large), embedding similarity; dev-tuned thresholds; Colab notebook
- [x] Run the experiments in Colab and record the results (see `eval/README.md`)
- [x] Label-bias correction (`--debias`): on test, BART improves from 32% to 49% top-1 and from 45% to 75% top-3
- [x] Neutral-sentence correction re-run in Colab: it clearly improves top-3 for every model and needs no evaluation data
- [x] Correction added to the app: label baselines per model (BART measured in PyTorch, the in-browser model measured in the browser at 8-bit), top-3 ranked display without percentages
- [x] Error analysis (`eval/ERROR_ANALYSIS.md`): *Cognitive distortion* needs redesigning, the correction over-penalizes each model's former favorites, and models label the visible reaction rather than the underlying driver
- [x] Partial correction (α × baseline, tuned on dev): tried, no gain beyond noise, so the app keeps the full correction
- [ ] Label redesign, as recommended by the error analysis
- [x] LLM-prompting baseline in the harness: an open model (Qwen3-4B, free on Colab) and Claude (optional, paid), with short or labeling-guide definitions
- [ ] Run the LLM baselines in Colab and record the results
- [ ] Measure macro-F1, top-3 accuracy, calibration and latency; run error analysis
- [ ] Write up results and limitations

## Disclaimer

Emotion Decoder is a self-reflection tool, not a clinical or diagnostic instrument.
