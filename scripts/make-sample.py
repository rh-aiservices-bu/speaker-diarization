#!/usr/bin/env python3
"""
Generate a short 2-speaker sample WAV (mono, 16 kHz) for smoke-testing the
Granite Speech client — no real recording or ffmpeg needed.

Uses macOS `say` (two distinct voices = two speakers) and stdlib `wave` to
stitch the turns together with brief silences. Output is already in Granite's
required format (mono / 16 kHz / 16-bit PCM), so no prep-audio step is needed.

NOTE: synthetic TTS voices are a WEAK test of speaker separation (they lack the
natural characteristics the model keys on) — good for proving the pipeline works
end-to-end, not for judging accuracy. Use real recordings (see README) for that.

Usage:
  python scripts/make-sample.py                    # English -> sample.wav
  python scripts/make-sample.py --lang de          # German  -> sample.de.wav
  python scripts/make-sample.py --lang de out.wav
"""
import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

# Per-language: (speaker_a_voice, speaker_b_voice, fallbacks, dialogue turns).
# Each dialogue alternates A, B, A, B, A.
LANGS = {
    "en": {
        "voices": ("Fred", "Samantha"),
        "fallbacks": ("Samantha", "Alex", "Daniel", "Flo", "Fred"),
        "dialogue": [
            "A|Hi Sam, thanks for joining the call. How are you doing today?",
            "B|I'm doing well, thanks. I looked over the deployment notes you sent.",
            "A|Great. Did the model come up okay on the GPU node?",
            "B|It did. The speaker labels are showing up correctly now.",
            "A|Perfect. Let's walk through the results together.",
        ],
    },
    "de": {
        "voices": ("Anna", "Reed"),
        "fallbacks": ("Anna", "Rocko", "Sandy", "Flo", "Shelley"),
        "dialogue": [
            "A|Hallo Stefan, danke, dass du an dem Meeting teilnimmst. Wie geht es dir heute?",
            "B|Mir geht es gut, danke. Ich habe mir die Bereitstellungsnotizen angesehen.",
            "A|Sehr gut. Ist das Modell auf dem Grafikprozessor korrekt gestartet?",
            "B|Ja. Die Sprecherkennzeichnungen werden jetzt richtig angezeigt.",
            "A|Perfekt. Lass uns die Ergebnisse gemeinsam durchgehen.",
        ],
    },
}

SAMPLE_RATE = 16000
GAP_SECONDS = 0.35  # silence between turns


def resolve_voice(preferred: str, fallbacks: tuple) -> str:
    """Return `preferred` if installed, else the first available fallback."""
    out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True).stdout
    installed = {line.split()[0] for line in out.splitlines() if line.strip()}
    if preferred in installed:
        return preferred
    for fb in fallbacks:
        if fb in installed:
            print(f"note: voice '{preferred}' not found, using '{fb}'", file=sys.stderr)
            return fb
    raise SystemExit(f"error: no usable voice found (wanted {preferred})")


def say_to_wav(voice: str, text: str, path: Path) -> None:
    # LEI16@16000 = little-endian 16-bit PCM at 16 kHz; --channels=1 = mono.
    subprocess.run(
        ["say", "-v", voice, "-o", str(path),
         "--file-format=WAVE", "--data-format=LEI16@16000", "--channels=1",
         text],
        check=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", type=Path, default=None,
                    help="output WAV (default: sample.wav / sample.<lang>.wav)")
    ap.add_argument("--lang", choices=LANGS.keys(), default="en",
                    help="dialogue language (default: en)")
    args = ap.parse_args()

    cfg = LANGS[args.lang]
    out_path = args.out or Path("sample.wav" if args.lang == "en" else f"sample.{args.lang}.wav")

    va = resolve_voice(cfg["voices"][0], cfg["fallbacks"])
    vb = resolve_voice(cfg["voices"][1], cfg["fallbacks"])
    voices = {"A": va, "B": vb}

    silence = b"\x00\x00" * int(SAMPLE_RATE * GAP_SECONDS)  # 16-bit mono silence

    turns = [t.split("|", 1) for t in cfg["dialogue"]]
    frames = bytearray()
    with tempfile.TemporaryDirectory() as td:
        for i, (spk, line) in enumerate(turns):
            seg = Path(td) / f"seg_{i}.wav"
            say_to_wav(voices[spk], line, seg)
            with wave.open(str(seg), "rb") as w:
                assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1, \
                    "unexpected format from say"
                frames += w.readframes(w.getnframes())
            if i < len(turns) - 1:
                frames += silence

    with wave.open(str(out_path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)           # 16-bit
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes(frames))

    dur = len(frames) / 2 / SAMPLE_RATE
    order = "".join(spk for spk, _ in turns)
    print(f"Wrote {out_path}  ({dur:.1f}s, mono 16 kHz, lang={args.lang})  "
          f"speakers: {va} + {vb}")
    print(f"Expected turn order: {order}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
