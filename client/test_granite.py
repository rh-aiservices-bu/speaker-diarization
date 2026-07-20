#!/usr/bin/env python3
"""
Speaker diarization (speaker-attributed ASR) test client for Granite Speech
4.1 2B Plus on vLLM.

Always requests speaker-labelled output: the transcript is returned with
[Speaker N]: tags before each speaker turn. (Granite is a speaker-attributed
ASR model — its labels come attached to transcribed words; it cannot emit
speaker segments without the text. For a words-free speaker timeline you'd need
a dedicated diarization pipeline such as pyannote.)

Endpoint note (OpenShift AI / KServe LLMInferenceService):
  The base URL is the LLMInferenceService `.status.url` + `/v1`, e.g.
      http://<host>/diarization-poc/granite-speech/v1
  (this route serves `/v1` directly; some KServe setups use `/openai/v1` instead
   — confirm with `curl <status.url>/v1/models`).
  Locally (port-forward or `vllm serve`) it's:
      http://localhost:8000/v1

Usage:
  python test_granite.py meeting.wav                     # English prompt
  python test_granite.py meeting.de.wav --lang de        # German prompt
  python test_granite.py meeting.wav --prompt "custom speaker-attribution prompt"
  python test_granite.py meeting.wav \
      --base-url http://<host>/diarization-poc/granite-speech/v1

Env overrides: GRANITE_BASE_URL, GRANITE_MODEL, GRANITE_API_KEY, GRANITE_PROMPT
"""
import argparse
import base64
import os
import sys
from pathlib import Path

from openai import OpenAI

# Speaker-attribution prompts. The prompt is what makes the model emit speaker
# labels (model behaviour, not an API flag). Labels are kept in the English
# "[Speaker N]:" form even for German, which the model attributes most reliably.
SAA_PROMPTS = {
    "en": (
        "Speaker attribution: Transcribe and denote who is speaking by adding "
        "[Speaker 1]: and [Speaker 2]: tags before speaker turns."
    ),
    # English framing but "in German" + labels — empirically the only variant
    # that yields German text WITH [Speaker N]: labels. A German-language
    # instruction produces German text but NO labels; a plain English prompt
    # produces labels but English text. Speaker separation in German is still
    # weaker than English (IBM validated SAA on English only).
    "de": (
        "Speaker attribution in German: Transcribe the audio in German and "
        "denote who is speaking by adding [Speaker 1]: and [Speaker 2]: tags "
        "before speaker turns."
    ),
}


def build_audio_data_url(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:audio/wav;base64,{b64}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path, help="path to a mono 16 kHz WAV file")
    ap.add_argument("--lang", choices=SAA_PROMPTS.keys(), default="en",
                    help="speaker-attribution prompt language (default: en)")
    ap.add_argument("--prompt", default=os.environ.get("GRANITE_PROMPT"),
                    help="override the speaker-attribution prompt text entirely")
    ap.add_argument("--base-url",
                    default=os.environ.get("GRANITE_BASE_URL", "http://localhost:8000/v1"),
                    help="OpenAI-compatible base URL (on OpenShift: status.url + /v1)")
    ap.add_argument("--model", default=os.environ.get("GRANITE_MODEL", "granite-speech"))
    ap.add_argument("--api-key", default=os.environ.get("GRANITE_API_KEY", "EMPTY"))
    ap.add_argument("--max-tokens", type=int, default=2000)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    if not args.audio.is_file():
        print(f"error: file not found: {args.audio}", file=sys.stderr)
        return 1

    prompt = args.prompt or SAA_PROMPTS[args.lang]
    client = OpenAI(base_url=args.base_url, api_key=args.api_key)

    print(f"→ {args.base_url}  model={args.model}  lang={args.lang}", file=sys.stderr)
    resp = client.chat.completions.create(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio_url",
                     "audio_url": {"url": build_audio_data_url(args.audio)}},
                ],
            }
        ],
    )
    print(resp.choices[0].message.content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
