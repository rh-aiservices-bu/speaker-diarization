#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# prep-audio.sh — convert any audio/video file to the format Granite Speech wants:
#                 mono, 16 kHz, 16-bit PCM WAV.
#
# Usage:
#   ./prep-audio.sh meeting.mp3                 # -> meeting.wav
#   ./prep-audio.sh meeting.mp3 out.wav         # explicit output
#
# For long recordings, also see chunking guidance in the README:
#   ~9 min max for ASR / speaker-attributed ASR
#   ~3.5 min max when requesting word-level timestamps
# -----------------------------------------------------------------------------
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <input-audio> [output.wav]" >&2
  exit 1
fi

command -v ffmpeg >/dev/null 2>&1 || { echo "error: ffmpeg not found on PATH" >&2; exit 1; }

IN="$1"
OUT="${2:-${IN%.*}.wav}"

[[ -f "$IN" ]] || { echo "error: input file not found: $IN" >&2; exit 1; }

echo "Converting: $IN -> $OUT  (mono, 16 kHz, 16-bit PCM)"
ffmpeg -hide_banner -loglevel error -y \
  -i "$IN" \
  -ac 1 \
  -ar 16000 \
  -c:a pcm_s16le \
  "$OUT"

DUR=$(ffprobe -v error -show_entries format=duration -of default=nw=1:nk=1 "$OUT" 2>/dev/null || echo "?")
echo "Done. Duration: ${DUR}s"
if awk "BEGIN{exit !(${DUR:-0} > 540)}" 2>/dev/null; then
  echo "⚠️  >9 min: split into 2-5 min chunks (5-10s overlap) — see README." >&2
fi
