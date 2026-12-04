// Where the frontend sends requests. Change apiBase to the deployed backend URL
// when publishing the page (the GitHub Pages workflow rewrites this file from
// the API_BASE variable). For a one-off test you can instead add ?api=<url>
// to the page address, e.g. index.html?api=http://localhost:9000
window.APP_CONFIG = {
  // When the backend itself serves this page at /app/ (SERVE_FRONTEND_DIR,
  // used in Codespaces), call the same address the page came from.
  apiBase: window.location.pathname.startsWith("/app/")
    ? window.location.origin
    : "http://localhost:8000",
};
