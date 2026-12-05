// Analysis engines for the page. Both expose the same interface:
//
//   engine.start(onStatus)    begin loading; onStatus({ state, message?, progress? })
//                             with state "checking" | "loading" | "ready" | "error" | "offline"
//   engine.retry()            try again after "error" / "offline"
//   engine.analyze(text)      -> { patterns, suggestions, crisis }
//   engine.supportsFeedback   whether sendFeedback() stores votes anywhere
//   engine.sendFeedback(pattern, helpful)
//
// BrowserEngine runs a zero-shot model in the visitor's browser (in a Web
// Worker), so no server is needed and the text never leaves the device.
// ServerEngine calls the FastAPI backend in backend/.
//
// The pure helpers below mirror backend/model.py and backend/suggestions.py,
// and both sides read the same files in shared/.

// ---------------------------------------------------------------- helpers

export const MAX_SUGGESTIONS = 2;

export class ApiError extends Error {
  constructor(message, { status = null, requestId = null, offline = false } = {}) {
    super(message);
    this.status = status;
    this.requestId = requestId;
    this.offline = offline;
  }
}

/** "<emoji> <name>: <description>", exactly as backend/model.py builds them. */
export function buildLabels(labelsJson) {
  return labelsJson.labels.map(l => `${l.emoji} ${l.name}: ${l.description}`);
}

/** "😨 Fear response" -> "Fear response" */
export function plainName(name) {
  return name.replace(/^[^A-Za-z]+/, "").trim();
}

/** How many patterns the app shows, strongest first (same as backend/model.py). */
export const TOP_K = 3;
const EPS = 1e-6;

const logit = p => {
  const q = Math.min(Math.max(p, EPS), 1 - EPS);
  return Math.log(q / (1 - q));
};

/**
 * Each label's score minus its usual score on neutral sentences
 * (shared/label_baselines.json), so labels rank by how unusually high they
 * score for this text. Mirrors corrected_scores() in backend/model.py.
 * With no baselines, the raw scores are used.
 */
export function correctedScores(labels, scores, baselines) {
  const out = {};
  labels.forEach((label, i) => {
    if (!baselines) { out[label] = scores[i]; return; }
    const f = baselines.space === "logit" ? logit : (p => p);
    out[label] = f(scores[i]) - baselines.baselines[plainName(label.split(":")[0])];
  });
  return out;
}

/** The top patterns, strongest first, as { name, description, rank }. Same as backend/model.py. */
export function toPatterns(labels, scores, baselines = null, topK = TOP_K) {
  const adjusted = correctedScores(labels, scores, baselines);
  return Object.keys(adjusted)
    .sort((a, b) => (adjusted[b] - adjusted[a]) || (a < b ? -1 : a > b ? 1 : 0))
    .slice(0, topK)
    .map((label, i) => {
      const colon = label.indexOf(":");
      const name = colon === -1 ? label : label.slice(0, colon);
      const description = colon === -1 ? "" : label.slice(colon + 1);
      return { name: name.trim(), description: description.trim(), rank: i + 1 };
    });
}

export function suggestionsFor(patterns, library, limit = MAX_SUGGESTIONS) {
  const out = [];
  for (const p of patterns) {
    const name = plainName(p.name);
    const entry = library.labels[name];
    if (!entry) continue;
    out.push({ pattern: name, question: entry.question, practice: entry.practice, based_on: entry.based_on, learn_more: entry.learn_more });
    if (out.length === limit) break;
  }
  return out;
}

/** Builds the crisis check from shared/crisis_patterns.json (same list as the backend). */
export function makeCrisisCheck(patternsJson) {
  const re = new RegExp(patternsJson.patterns.join("|"), "i");
  return text => re.test(text.replace(/[‘’]/g, "'").replace(/\s+/g, " "));
}

export async function fetchWithTimeout(url, options = {}, timeoutMs = 45000, unreachableMessage = null) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } catch (e) {
    if (e.name === "AbortError") throw new ApiError("The server took too long to respond. Please try again.");
    // fetch only throws a TypeError when the server can't be reached at all.
    throw new ApiError(unreachableMessage || `Can't reach ${url}.`, { offline: true });
  } finally {
    clearTimeout(timer);
  }
}

async function readJson(res) {
  try { return await res.json(); } catch { return null; }
}

// ---------------------------------------------------------- browser engine

export const DEFAULT_BROWSER_MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33";
const BROWSER_TIMEOUT_MS = 60000;

export class BrowserEngine {
  constructor({ model = DEFAULT_BROWSER_MODEL, dataBase = "shared/", workerUrl = "worker.js" } = {}) {
    this.model = model;
    this.dataBase = dataBase.endsWith("/") ? dataBase : dataBase + "/";
    this.workerUrl = workerUrl;
    this.supportsFeedback = false;  // no server to store votes in
    this.state = "checking";
    this.pending = new Map();
    this.nextId = 1;
  }

  async start(onStatus) {
    this.onStatus = onStatus;
    this._set({ state: "checking", message: "Preparing the analysis…" });
    try {
      const [labels, library, crisis, baselines] = await Promise.all(
        ["labels.json", "suggestions.json", "crisis_patterns.json", "label_baselines.json"].map(async name => {
          const res = await fetch(this.dataBase + name);
          if (!res.ok) throw new Error(`${name}: HTTP ${res.status}`);
          return res.json();
        }));
      this.labels = buildLabels(labels);
      this.library = library;
      this.mentionsCrisis = makeCrisisCheck(crisis);
      this.baselines = baselines.models[this.model] || null;
      if (!this.baselines) console.warn(`No label baselines for ${this.model}; ranking by raw scores.`);
    } catch (e) {
      this._set({ state: "error", message: "Couldn't load the app's data files. Please reload the page." });
      return;
    }
    this._loadModel();
  }

  retry() {
    if (!this.labels) return this.start(this.onStatus);
    if (this.state === "error") this._loadModel();
  }

  _set(status) {
    this.state = status.state;
    this.onStatus?.(status);
  }

  _loadModel() {
    this.worker?.terminate();
    this.worker = new Worker(this.workerUrl, { type: "module" });
    const files = {};
    this._set({ state: "loading", message: "Downloading the model (first visit only)…", progress: 0 });

    this.worker.onmessage = ({ data }) => {
      if (data.type === "progress") {
        files[data.file] = data;
        const all = Object.values(files);
        const loaded = all.reduce((s, f) => s + (f.loaded || 0), 0);
        const total = all.reduce((s, f) => s + (f.total || 0), 0);
        const progress = total ? Math.min(99, Math.round((loaded / total) * 100)) : 0;
        const mb = Math.round(total / 1e6);
        this._set({ state: "loading", progress,
          message: `Downloading the model${mb ? ` (${mb} MB, first visit only)` : ""}… ${progress}%` });
      } else if (data.type === "ready") {
        this._set({ state: "ready" });
      } else if (data.type === "load-error") {
        console.error("Model failed to load:", data.message);
        this._set({ state: "error", message: "The model couldn't be loaded in this browser. Check your connection and retry." });
      } else if (data.type === "result" || data.type === "classify-error") {
        const job = this.pending.get(data.id);
        if (!job) return;
        this.pending.delete(data.id);
        clearTimeout(job.timer);
        if (data.type === "result") job.resolve(data);
        else job.reject(new ApiError("Something went wrong while analyzing. Please try again."));
      }
    };
    this.worker.onerror = e => {
      console.error("Worker error:", e.message);
      this._set({ state: "error", message: "The model couldn't be loaded in this browser. Check your connection and retry." });
    };
    this.worker.postMessage({ type: "load", model: this.model });
  }

  _classify(text) {
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new ApiError("Analysis took too long. Please try a shorter description."));
      }, BROWSER_TIMEOUT_MS);
      this.pending.set(id, { resolve, reject, timer });
      this.worker.postMessage({ type: "classify", id, text, labels: this.labels });
    });
  }

  async analyze(rawText) {
    const text = rawText.trim();
    if (!text) throw new ApiError("Text must not be empty.");
    // Checked before the model, and even while it's still downloading.
    if (this.mentionsCrisis?.(text)) {
      return { patterns: [], suggestions: [], crisis: this.library.crisis };
    }
    if (this.state !== "ready") {
      throw new ApiError("The model is still downloading. Please try again in a moment.", { status: 503 });
    }
    const { labels, scores } = await this._classify(text);
    const patterns = toPatterns(labels, scores, this.baselines);
    return { patterns, suggestions: suggestionsFor(patterns, this.library), crisis: null };
  }

  async sendFeedback() {
    throw new ApiError("Feedback isn't collected in this version.");
  }
}

// ----------------------------------------------------------- server engine

const STATUS_MESSAGES = {
  422: "That description couldn't be analyzed. Please check it and try again.",
  500: "Something went wrong while analyzing. Please try again.",
  503: "The analysis server isn't ready yet. Please try again in a minute.",
  504: "Analysis took too long. Please try a shorter description.",
};
const HEALTH_POLL_MS = 3000;

export class ServerEngine {
  constructor(apiBase) {
    this.apiBase = apiBase.replace(/\/+$/, "");
    this.supportsFeedback = true;
    this.unreachable = `Can't reach the analysis server at ${this.apiBase}.`;
  }

  start(onStatus) {
    this.onStatus = onStatus;
    return this.retry();
  }

  async retry() {
    clearInterval(this.poll);
    this.onStatus({ state: "checking" });
    const state = await this._health();
    this.onStatus({ state });
    if (state === "loading") {
      // Keep checking while the model warms up.
      this.poll = setInterval(async () => {
        const next = await this._health();
        if (next !== "loading") {
          clearInterval(this.poll);
          this.onStatus({ state: next });
        }
      }, HEALTH_POLL_MS);
    }
  }

  async _health() {
    try {
      const res = await fetchWithTimeout(`${this.apiBase}/health`, {}, 10000, this.unreachable);
      const body = await readJson(res);
      if (res.ok) return "ready";
      return body && body.status === "loading" ? "loading" : "error";
    } catch {
      return "offline";
    }
  }

  async analyze(text) {
    let res;
    try {
      res = await fetchWithTimeout(`${this.apiBase}/analyze`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      }, 45000, this.unreachable);
    } catch (e) {
      if (e.offline) this.onStatus({ state: "offline" });
      throw e;
    }
    const body = await readJson(res);
    const requestId = res.headers.get("X-Request-ID");
    if (!res.ok) {
      if (res.status === 503) this.retry();  // the server restarted or is overloaded
      const detail = body && typeof body.detail === "string" ? body.detail : null;
      throw new ApiError(detail || STATUS_MESSAGES[res.status] || `Analysis failed (error ${res.status}).`,
                         { status: res.status, requestId });
    }
    if (!body || !Array.isArray(body.patterns)) {
      throw new ApiError("The server sent an unexpected response. Please try again.", { requestId });
    }
    return {
      patterns: body.patterns,
      suggestions: Array.isArray(body.suggestions) ? body.suggestions : [],
      crisis: body.crisis || null,
    };
  }

  async sendFeedback(pattern, helpful) {
    const res = await fetchWithTimeout(`${this.apiBase}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pattern, helpful }),
    }, 10000, this.unreachable);
    if (!res.ok) throw new ApiError("Couldn't save feedback.", { status: res.status });
  }
}
