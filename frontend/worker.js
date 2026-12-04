// Runs the zero-shot model off the main thread so the page stays responsive.
// Messages in:  { type: "load", model }  and  { type: "classify", id, text, labels }
// Messages out: progress / ready / load-error  and  result / classify-error
import { pipeline, env } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";

// Always fetch model files from the Hugging Face Hub; the browser caches them
// after the first visit.
env.allowLocalModels = false;

let classifier = null;

self.onmessage = async ({ data }) => {
  if (data.type === "load") {
    try {
      classifier = await pipeline("zero-shot-classification", data.model, {
        dtype: "q8",  // 8-bit quantized weights: about a quarter of the full size
        progress_callback: p => {
          if (p.status === "progress") {
            self.postMessage({ type: "progress", file: p.file, loaded: p.loaded, total: p.total });
          }
        },
      });
      self.postMessage({ type: "ready" });
    } catch (e) {
      self.postMessage({ type: "load-error", message: String(e?.message || e) });
    }
  } else if (data.type === "classify") {
    try {
      // Same settings as the backend: each label scored independently.
      const out = await classifier(data.text, data.labels, { multi_label: true });
      self.postMessage({ type: "result", id: data.id, labels: out.labels, scores: out.scores });
    } catch (e) {
      self.postMessage({ type: "classify-error", id: data.id, message: String(e?.message || e) });
    }
  }
};
