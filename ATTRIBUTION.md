# Attribution — bundled audio test fixtures

The audio fixtures committed to this repo are third-party works reused under
Creative Commons Attribution 4.0 (CC BY 4.0). Both `ami_sample.wav` and
`de_panel.mp3` are **excerpts** (trimmed segments) of longer recordings.

## ami_sample.wav (English, real multi-speaker)

- **Work:** AMI Meeting Corpus — meeting **ES2002a**, Mix-Headset recording.
- **Excerpt:** first ~180 seconds, trimmed for context-length limits.
- **Author / source:** AMI Meeting Corpus, The University of Edinburgh —
  <https://groups.inf.ed.ac.uk/ami/corpus/>
- **License:** CC BY 4.0 — <https://creativecommons.org/licenses/by/4.0/>
- **Changes:** trimmed to the first 180 s; otherwise unmodified.

## de_panel.mp3 (German, real multi-speaker)

- **Work:** *OSR172 Podiumsdiskussion "Wissenschaft, öffne dich!" — WMDE (DE)*
- **Excerpt:** ~3-minute segment from the middle of the recording.
- **Author:** Matthias Fromm / Wikimedia Deutschland.
- **Source:** Wikimedia Commons —
  <https://commons.wikimedia.org/wiki/File:OSR172_Podiumsdiskussion_%22Wissenschaft,_%C3%B6ffne_dich!%22_-WMDE_(DE)_(IA_osr172-podiumsdiskus).mp3>
- **License:** CC BY 4.0 — <https://creativecommons.org/licenses/by/4.0/>
- **Changes:** extracted a ~3-minute segment (byte-range excerpt); otherwise
  unmodified.

## sample.de.wav (German, synthetic)

Generated locally by `scripts/make-sample.py --lang de` (macOS `say`). Not a
third-party work; no attribution required. Included only as a lightweight
pipeline-smoke-test fixture.
