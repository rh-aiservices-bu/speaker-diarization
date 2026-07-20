#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# test_granite.sh — curl-based speaker diarization test for Granite Speech.
# Always requests speaker-labelled output ([Speaker N]: tags per turn).
#
# Usage:
#   ./test_granite.sh meeting.wav
#   BASE_URL=http://<host>/diarization-poc/granite-speech/v1 ./test_granite.sh meeting.wav
#   LANG_PROMPT=de ./test_granite.sh meeting.de.wav        # German prompt
#   PROMPT="custom speaker-attribution prompt" ./test_granite.sh meeting.wav
#
# Env: BASE_URL (default http://localhost:8000/v1), MODEL (granite-speech),
#      LANG_PROMPT (en|de, default en), PROMPT (override), MAX_TOKENS (2000)
#
# Note: Granite is speaker-attributed ASR — labels come attached to the
# transcript; it cannot emit speaker segments without text.
# -----------------------------------------------------------------------------
set -euo pipefail

WAV="${1:?usage: $0 <audio-file>}"
# BASE_URL: use it if set; else derive from the cluster via oc; else localhost.
if [[ -z "${BASE_URL:-}" ]]; then
  if command -v oc >/dev/null 2>&1; then
    _u=$(oc get llminferenceservice "${LLMISVC:-granite-speech}" -n "${NAMESPACE:-diarization-poc}" \
           -o jsonpath='{.status.url}' 2>/dev/null || true)
    [[ -n "$_u" ]] && BASE_URL="${_u}/v1"
  fi
  BASE_URL="${BASE_URL:-http://localhost:8000/v1}"
fi
MODEL="${MODEL:-granite-speech}"
LANG_PROMPT="${LANG_PROMPT:-en}"
MAX_TOKENS="${MAX_TOKENS:-2000}"

[[ -f "$WAV" ]] || { echo "error: file not found: $WAV" >&2; exit 1; }
command -v jq  >/dev/null 2>&1 || { echo "error: jq not found on PATH" >&2; exit 1; }
command -v curl >/dev/null 2>&1 || { echo "error: curl not found on PATH" >&2; exit 1; }

# Speaker-attribution prompt (English or German). [Speaker N]: tags kept literal.
if [[ -n "${PROMPT:-}" ]]; then
  :  # caller-supplied override
elif [[ "$LANG_PROMPT" == "de" ]]; then
  # English framing + "in German" + labels: the only variant that yields German
  # text WITH [Speaker N]: labels (a German instruction gives German text but no
  # labels). Speaker separation in German is still weaker than English.
  PROMPT="Speaker attribution in German: Transcribe the audio in German and denote who is speaking by adding [Speaker 1]: and [Speaker 2]: tags before speaker turns."
else
  PROMPT="Speaker attribution: Transcribe and denote who is speaking by adding [Speaker 1]: and [Speaker 2]: tags before speaker turns."
fi

echo "→ ${BASE_URL}  model=${MODEL}  lang=${LANG_PROMPT}" >&2

# Build the request body via files (jq --rawfile / curl --data-binary @file) so
# large base64 payloads never hit the shell's ARG_MAX limit.
B64=$(mktemp); BODY=$(mktemp)
trap 'rm -f "$B64" "$BODY"' EXIT
base64 < "$WAV" | tr -d '\n' > "$B64"

jq -n \
  --arg model "$MODEL" \
  --arg prompt "$PROMPT" \
  --argjson max_tokens "$MAX_TOKENS" \
  --rawfile b64 "$B64" \
  '{model:$model, temperature:0, max_tokens:$max_tokens,
    messages:[{role:"user", content:[
      {type:"text", text:$prompt},
      {type:"audio_url", audio_url:{url:("data:audio/wav;base64," + ($b64|rtrimstr("\n")))}}]}]}' > "$BODY"

curl -sS "${BASE_URL}/chat/completions" \
  -H "Content-Type: application/json" \
  --data-binary @"$BODY" | { jq -r '.choices[0].message.content // .' 2>/dev/null || cat; }
