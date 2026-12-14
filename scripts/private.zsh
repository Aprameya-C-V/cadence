#!/bin/zsh
set -eu
cd "${0:A:h:h}"
if [[ -z ${GEMINI_API_KEY:-} && -z ${GROQ_API_KEY:-} ]]; then
  read -rs 'GEMINI_API_KEY?Personal Gemini API key: '
  printf '\n'
  [[ -n "$GEMINI_API_KEY" ]] || exit 1
  export GEMINI_API_KEY
fi
exec uv run --no-sync uvicorn cadence.api:app --host 127.0.0.1 --port 7861 --ws-max-queue 16 --ws-max-size 8192
