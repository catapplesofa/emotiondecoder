#!/usr/bin/env bash
# Start the API and serve the web page from it, at one address:
#   local:       http://localhost:8000/app/
#   Codespaces:  open the forwarded port 8000 link, then add /app/ to the end
set -euo pipefail
cd "$(dirname "$0")/../backend"

export SERVE_FRONTEND_DIR="${SERVE_FRONTEND_DIR:-../frontend}"
PORT="${PORT:-8000}"

if [ -n "${CODESPACE_NAME:-}" ]; then
  echo "Open: https://${CODESPACE_NAME}-${PORT}.${GITHUB_CODESPACES_PORT_FORWARDING_DOMAIN:-app.github.dev}/app/"
else
  echo "Open: http://localhost:${PORT}/app/"
fi
echo "The model takes about a minute to load; the page shows a warming-up notice until then."
echo

exec python -m uvicorn main:app --host 0.0.0.0 --port "$PORT"
