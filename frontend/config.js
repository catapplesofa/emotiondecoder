// How the page analyzes text.
//
//   engine: "browser"  run the model in the visitor's browser (no server needed;
//                      the text never leaves the device). Used on GitHub Pages.
//   engine: "server"   call the FastAPI backend at apiBase (full-size BART model).
//
// When the backend itself serves this page at /app/ (scripts/dev.sh, Codespaces),
// the server engine at the same address is used. For local testing you can
// override with ?engine=browser or ?api=<backend url> in the page address.
(function () {
  const servedByBackend = window.location.pathname.startsWith("/app/");
  window.APP_CONFIG = {
    engine: servedByBackend ? "server" : "browser",
    apiBase: servedByBackend ? window.location.origin : "http://localhost:8000",
    // Browser engine: any Hugging Face zero-shot model with ONNX weights.
    browserModel: "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
  };
})();
