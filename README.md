# Speaker Diarization POC — Granite Speech 4.1 2B Plus on OpenShift AI 3.4

A proof-of-concept for **Speaker-Attributed ASR (SAA)** — transcription plus
diarization-style `[Speaker N]:` labels — using IBM's
[`ibm-granite/granite-speech-4.1-2b-plus`](https://huggingface.co/ibm-granite/granite-speech-4.1-2b-plus)
served by **vLLM** on **OpenShift AI 3.4** via a KServe **`LLMInferenceService`**.

> **Terminology:** IBM calls this *Speaker-Attributed ASR*, not full diarization.
> It assigns each word/turn to a speaker (numbered in order of appearance) but
> does **not** produce the precise segment boundaries of a dedicated pipeline
> like pyannote. Good enough for "who said what" on clean conversational audio.

---

## ⚠️ Read this first — the vLLM version blocker

`granite-speech-4.1-2b-plus` **requires vLLM ≥ 0.23.0** (per the IBM model card).
The `-plus` model is the one trained to emit speaker labels — the base
`granite-speech-4.1-2b` is ASR/translation only.

**RHOAI 3.4 / RHAIIS ships an older vLLM (~0.18.0 GA).** On that version the model
will not emit speaker labels and may silently drop the audio. So this POC
**overrides the serving image** in [`manifests/02-llminferenceservice.yaml`](manifests/02-llminferenceservice.yaml)
with an upstream community image (`docker.io/vllm/vllm-openai:v0.23.0`).

- A community vLLM image is **not Red Hat supported** — acceptable for a POC only.
- Verify the tag before deploying:
  ```bash
  podman run --rm docker.io/vllm/vllm-openai:v0.23.0 \
      python -c "import vllm; print(vllm.__version__)"
  ```
- When a RHAIIS image reaches ≥ 0.23.0, swap `image:` for the supported tag.

---

## Layout

```
manifests/
  00-namespace.yaml                  # diarization-poc project
  01-gateway.yaml                    # GatewayClass + Gateway for the router
  02-llminferenceservice.yaml        # the model server (edit image/args here)
  03-hf-token-secret.example.yaml    # optional; granite-speech is ungated
scripts/
  prep-audio.sh                      # ffmpeg to mono 16 kHz WAV
client/
  test_granite.py                    # Python (openai SDK) test client
  test_granite.sh                    # curl test client
  requirements.txt
```

---

## Prerequisites

### Cluster / platform
- **OpenShift AI 3.4** (self-managed or managed) with the **KServe / LLM serving**
  stack enabled (the `LLMInferenceService` CRD, `serving.kserve.io/v1alpha1`).
- **NVIDIA GPU Operator** installed and a GPU-capable node available.
- **Gateway API** wired to OpenShift ingress — a `GatewayClass` + `Gateway`
  ([`manifests/01-gateway.yaml`](manifests/01-gateway.yaml) provides these).
- **Red Hat Connectivity Link (RHCL) operator** — verified with
  **`rhcl-operator.v1.3.5`** (Kuadrant-based). The LLMInferenceService router
  attaches an **`AuthPolicy`** to its route and will sit at
  `GatewayPreconditionNotMet: AuthPolicy CRD is not available` without it. RHCL
  provides the `authpolicies.kuadrant.io` CRD. (The community `kuadrant-operator`
  package supplies the same CRD if RHCL isn't available.)
  > **Gotcha:** if you install RHCL *after* the KServe controllers are already
  > running, they won't discover the new CRD until restarted — the precondition
  > stays stuck even though the CRD exists. Bounce them:
  > ```bash
  > oc rollout restart deploy/llmisvc-controller-manager deploy/kserve-controller-manager \
  >   -n redhat-ods-applications
  > ```
- **`oc` CLI** logged in with rights to create a project and apply CRs
  (installing the Gateway/Connectivity Link operators needs **cluster-admin**).
- Cluster egress to pull the model from Hugging Face and the vLLM image
  (`docker.io/vllm/vllm-openai`). Mirror both if the cluster is disconnected.
- If your GPU nodes are **tainted** (common with autoscaled/Kueue-managed pools,
  e.g. `nvidia.com/gpu=NVIDIA-L40S-PRIVATE:NoSchedule`), the pod needs a matching
  toleration or it stays `Pending`. The manifest already includes a
  `tolerations:` block for the `nvidia.com/gpu` key
  ([`manifests/02-llminferenceservice.yaml`](manifests/02-llminferenceservice.yaml)) —
  adjust it if your taint key differs.

### GPU requirements

The model is **2B parameters in BF16** (~4–5 GB weights); vLLM reserves the rest
of the card for KV cache. A **single GPU** is enough — no tensor parallelism.

| Tier | GPU (1×) | VRAM | Good for |
|------|----------|------|----------|
| **Minimum** | NVIDIA **L4** or **A10 / A10G** | **24 GB** | `--max-model-len 8192`, 2–5 min chunks, one request at a time |
| **Recommended** | NVIDIA **L40S** (or A100 / H100) | **48 GB+** | Longer `--max-model-len` (~9 min audio), word-level timestamps, concurrent requests |

- **Architecture:** needs a **BF16-capable** GPU — Ampere, Ada, Hopper, or newer
  (compute capability **≥ 8.0**). Turing **T4** / Volta **V100** lack native BF16;
  they'd require forcing `--dtype float16` and run much slower — not recommended.
- **VRAM vs. context:** audio tokens **and** the generated transcript share the
  `--max-model-len` budget. Longer recordings/timestamps need more context, which
  needs more VRAM — this is the main reason to size up from 24 GB.
- **Node resources:** the manifest requests **16–24 Gi RAM** and **4–8 CPU** for
  the serving pod, plus ~**5–10 GB** ephemeral/PVC space for the model download.

### Local tooling (client side)
- **`oc`** for the deploy and port-forward.
- **Python 3.9+** with `pip install -r client/requirements.txt` (the `openai` SDK)
  — or **`curl`** (+ optional `jq`) for the shell client.
- **`ffmpeg`** to convert real recordings to mono/16 kHz WAV
  ([`scripts/prep-audio.sh`](scripts/prep-audio.sh)). Not needed for the generated
  sample — [`scripts/make-sample.py`](scripts/make-sample.py) uses macOS `say`.

---

> **Shell note (zsh users):** the command blocks below use `#` comments, but zsh
> does **not** treat `#` as a comment on the interactive command line by default —
> pasting a commented line (especially one with `()` or `;`) throws
> `parse error near ')'`. Fix it once per session with `setopt interactive_comments`,
> or just use the `client/` scripts (they're comment-free and take a file).

## 1. Deploy the model

```bash
oc apply -f manifests/00-namespace.yaml
oc apply -f manifests/01-gateway.yaml          # needs cluster-admin (cluster-scoped GatewayClass)
oc apply -f manifests/02-llminferenceservice.yaml

# ...or apply the whole directory in order:
# oc apply -f manifests/

# Watch it come up (first run pulls the image + downloads the model):
oc get llminferenceservice granite-speech -n diarization-poc -w
oc logs -n diarization-poc -l app=granite-speech -c main -f
```

> **`REASON: GatewayPreconditionNotMet`?** The router has no Gateway to attach
> to — apply [`manifests/01-gateway.yaml`](manifests/01-gateway.yaml) (a
> `GatewayClass` + `Gateway` in `openshift-ingress`) first. If it still won't
> attach, reference that Gateway explicitly via `spec.router.gateway.refs` (see
> the note in that manifest). Verify with:
> `oc get gateway -n openshift-ingress` and `oc get gatewayclass`.

Prerequisites: a GPU node (one **L4 or L40S** is ample for the 2B BF16 model),
the NVIDIA GPU operator, and RHOAI 3.4 with the KServe / LLM serving stack.

### Set up your environment variables

Set these once in your shell; every command below reuses them.

```bash
export NAMESPACE=diarization-poc
export LLMISVC=granite-speech
export MODEL=granite-speech          # matches spec.model.name

# Derive the base URL straight from the LLMInferenceService status.
# The API is served under /v1 (this route does NOT use an /openai prefix).
export BASE_URL="$(oc get llminferenceservice "$LLMISVC" -n "$NAMESPACE" \
  -o jsonpath='{.status.url}')/v1"

echo "BASE_URL=$BASE_URL"
# e.g. http://ae0e...elb.amazonaws.com/diarization-poc/granite-speech/v1
```

Confirm the endpoint is reachable and serving the model:

```bash
curl -s "$BASE_URL/models" | jq -r '.data[].id'    # expect: granite-speech
```

> **Path gotcha:** `.status.url` already includes the route path
> (`http://<host>/diarization-poc/granite-speech`); the OpenAI API sits directly
> under **`/v1`** below it — **not** `/openai/v1` (that returned 404 here, `/v1`
> returned 200). If yours differs, adjust the `/v1` suffix above.

### Or test locally via port-forward

```bash
oc port-forward -n "$NAMESPACE" svc/granite-speech-predictor 8000:8080
# in another shell:
export BASE_URL=http://localhost:8000/v1
```

---

## 2. Prepare audio

Granite Speech wants **mono, 16 kHz** WAV:

```bash
scripts/prep-audio.sh meeting.mp3        # writes meeting.wav
```

### Get a test sample

**Synthetic (fastest, macOS only)** — a 2-speaker dialogue via `say`, already in
the right format. Good for proving the pipeline; a *weak* test of accuracy
(synthetic voices don't separate well):

```bash
python scripts/make-sample.py                 # English, writes sample.wav
python scripts/make-sample.py --lang de       # German, writes sample.de.wav
```

**Real multi-speaker (recommended)** — a segment of the **AMI Meeting Corpus**
(CC BY 4.0, free, no login), which is real 4-speaker meetings with ground-truth
speaker labels. Mix-Headset recordings are already mono/16 kHz; we just trim the
first 3 min to fit the 4096-token context:

```bash
# 1. Download one meeting (~40 MB) — swap ES2002a for any AMI meeting id
curl -s -o ami_full.wav \
  https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/ES2002a/audio/ES2002a.Mix-Headset.wav

# 2. Trim the first 180 s into ami_sample.wav (stdlib only, no ffmpeg needed)
python3 - <<'PY'
import wave
w=wave.open("ami_full.wav","rb"); r=w.getframerate()
frames=w.readframes(r*180)
o=wave.open("ami_sample.wav","wb")
o.setnchannels(1); o.setsampwidth(2); o.setframerate(r); o.writeframes(frames); o.close()
print("wrote ami_sample.wav (180s)")
PY
rm -f ami_full.wav
```

> `ami_sample.wav` (the trimmed AMI segment) is the sample used in the examples
> below. Ground-truth speaker annotations for AMI (RTTM) are available separately
> from the AMI corpus site for scoring.

**Recording-length limits** (IBM guidance):

| Task                          | Max segment |
|-------------------------------|-------------|
| ASR / speaker-attributed ASR  | ~9 min      |
| ...with word-level timestamps | ~3.5 min    |

> **But note the context cap:** this model's `max_position_embeddings` is **4096**,
> so `--max-model-len` can't exceed 4096. Audio tokens **and** the transcript
> share that budget, which in practice limits a single request to roughly
> **~2–4 min** of audio — well under IBM's 9 min. Chunk accordingly.

For longer meetings, split into **2–5 min chunks with 5–10 s overlap**. Speaker
numbering is per-request, so labels won't automatically align across chunks —
carry the prior transcript forward (incremental decoding) to keep numbering
consistent. (Chunking/stitching is out of scope for this minimal POC.)

---

## 3. Run speaker diarization

**Quick test — two bundled fixtures, two commands.** The repo ships a real
English clip (`ami_sample.wav`) and a real German clip (`de_panel.mp3`), so you
can test both without downloading anything. The client auto-discovers the
endpoint from the cluster (via `oc`), so no `BASE_URL` setup is needed:

```bash
client/test_granite.sh ami_sample.wav
```
```bash
LANG_PROMPT=de client/test_granite.sh de_panel.mp3
```

The first returns English speaker-labelled turns; the second, German. (Both
fixtures are CC BY 4.0 excerpts — see [ATTRIBUTION.md](ATTRIBUTION.md).)

Everything below is the same clients with more detail. Every command returns
**speaker-labelled** output (`[Speaker N]:` tags per turn) — the clients only
ever request speaker attribution.

> **What Granite returns:** speaker-attributed ASR — the labels come **attached
> to the transcript**. Granite has no mode that emits a words-free speaker
> timeline; if you need who-spoke-when *without* text, use a dedicated diarizer
> (e.g. pyannote). Here, "diarization" = the `[Speaker N]:` labels on the turns.

Both clients read `BASE_URL` and `MODEL` from the environment (set in step 1),
so you don't have to paste the hostname anywhere. The examples use
`ami_sample.wav` from step 2.

**curl** (self-contained — needs only `curl`, `base64`, `jq`; handles large files
via `--rawfile`/`--data-binary`):

```bash
# BASE_URL and MODEL are already exported from step 1.
client/test_granite.sh ami_sample.wav                    # English prompt
LANG_PROMPT=de client/test_granite.sh sample.de.wav      # German prompt
```

**Python** (via the `openai` SDK):

```bash
pip install -r client/requirements.txt

# The client picks up GRANITE_BASE_URL / GRANITE_MODEL from the environment:
export GRANITE_BASE_URL="$BASE_URL"
export GRANITE_MODEL="$MODEL"

python client/test_granite.py ami_sample.wav             # English prompt
python client/test_granite.py sample.de.wav --lang de    # German prompt
```

**Raw curl** — for files over a few hundred KB, base64 is too big to pass as a
shell argument (`argument list too long`), so write the body to a file with
`jq --rawfile` and POST it with `--data-binary @file`:

```bash
base64 < ami_sample.wav | tr -d '\n' > /tmp/audio.b64
jq -n --arg model "$MODEL" --rawfile b64 /tmp/audio.b64 '{
  model:$model, temperature:0, max_tokens:3000,
  messages:[{role:"user", content:[
    {type:"text", text:"Speaker attribution: Transcribe and denote who is speaking by adding [Speaker 1]: and [Speaker 2]: tags before speaker turns."},
    {type:"audio_url", audio_url:{url:("data:audio/wav;base64," + ($b64|rtrimstr("\n")))}}]}]}' > /tmp/body.json
curl -s "$BASE_URL/chat/completions" -H "Content-Type: application/json" \
  --data-binary @/tmp/body.json | jq -r '.choices[0].message.content'
```

On real multi-speaker audio you get labelled turns, e.g. (AMI ES2002a opening):

```
[Speaker 1]: UM OH GOSH YEAH I NEED TO PLUG THIS POWERPOINT THINGY IN
[Speaker 2]: YEAH I THINK IT'S ALREADY ON THE MACHINE ... I'M LAURA AND I'M THE PROJECT MANAGER ...
[Speaker 1]: HI I'M DAVID AND I'M SUPPOSED TO BE AN INDUSTRIAL DESIGNER
[Speaker 3]: I'M CRAIG AND I'M USER INTERFACE
```

(AMI output is uppercase, unpunctuated; normalise before scoring WER/WDER.)

### The prompt drives it

Speaker attribution is triggered **by the prompt text**, not an API flag. Every
client here sends the speaker-attribution prompt (English or, with `--lang de` /
`LANG_PROMPT=de`, German):

> Speaker attribution: Transcribe and denote who is speaking by adding
> [Speaker 1]: and [Speaker 2]: tags before speaker turns.

Use `temperature: 0` for reproducible output.

### Non-English audio (e.g. German)

German is one of the 5 officially supported ASR languages (en, fr, **de**, es, pt).
German diarization works, but it took prompt tuning to get German text *and*
speaker labels together — use the clients' `--lang de` / `LANG_PROMPT=de`:

```bash
LANG_PROMPT=de client/test_granite.sh sample.de.wav        # curl
python client/test_granite.py sample.de.wav --lang de      # Python
```

That sends the prompt that works:

> Speaker attribution in German: Transcribe the audio in German and denote who is
> speaking by adding [Speaker 1]: and [Speaker 2]: tags before speaker turns.

**Why this exact phrasing** (empirically, on this model):

| Prompt | Output language | Speaker labels |
|---|---|---|
| Plain English SAA prompt | rough **English** | ✅ |
| German-language instruction | **German** | ❌ none |
| **English framing + "in German" + labels** (used by `--lang de`) | **German** ✅ | ✅ |

**On real German audio it works well.** Tested on a real German panel discussion
(Wikimedia Deutschland "Wissenschaft, öffne dich!", CC BY 4.0), Granite
transcribed fluent German *and* separated speakers correctly — including a
moderator handoff (`… Herr Först, was sagen Sie …?` → `[Speaker 2]: Ja, ich
denke …` → back to `[Speaker 1]`). The weak separation seen earlier was a
**synthetic-TTS artifact**, not the model.

Fetch that reference clip (a ~3-min segment; no ffmpeg needed — an mp3 byte range
the model's PyAV decodes by frame-sync) and run it through the client. The client
accepts mp3/ogg directly (PyAV probes the real container regardless of extension):

```bash
URL="https://upload.wikimedia.org/wikipedia/commons/6/67/OSR172_Podiumsdiskussion_%22Wissenschaft%2C_%C3%B6ffne_dich%21%22_-WMDE_%28DE%29_%28IA_osr172-podiumsdiskus%29.mp3"
curl -s -r 24000000-26200000 -o de_panel.mp3 "$URL"
LANG_PROMPT=de client/test_granite.sh de_panel.mp3
```

**Caveat:** IBM validated speaker attribution on English only, so German remains
formally unmeasured (no published WDER) — spot-check your own audio. Note also
that **synthetic TTS badly understates real-world quality** (the `sample.de.wav`
fixture lumps speakers under one label; real recordings separate properly).

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| No `[Speaker N]:` labels, just plain text | vLLM < 0.23.0 (the blocker) **or** a non-attribution prompt. Check the served version at `<status.url>/v1/models`; the clients always send the speaker-attribution prompt. |
| Audio seems ignored / hallucinated text | Ensure `--chat-template-content-format string` is set (in `VLLM_ADDITIONAL_ARGS`) — the model's chat template needs it to insert the audio placeholder. |
| `404` on chat completions | Wrong base path — use `<status.url>/v1/...` (this route serves `/v1`, not `/openai/v1`). |
| Output truncated | Raise `--max-tokens` (2000–5000). Note `--max-model-len` is capped at 4096 for this model (below). |
| `max_model_len (N) is greater than the derived max_model_len (max_position_embeddings=4096)` | This model's hard context limit is **4096**. Keep `--max-model-len` ≤ 4096; don't set `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` (risks NaN/CUDA OOB). |
| `KeyError: getpwuid(): uid not found` at startup | OpenShift arbitrary-UID + upstream image. Set `USER`/`LOGNAME`/`HOME` + cache-dir envs (already in the manifest). |
| `--limit-mm-per-prompt: Value {audio:1} cannot be converted` | KServe's `eval` entrypoint strips JSON quotes from `args`. Pass it via the `VLLM_ADDITIONAL_ARGS` env instead (already in the manifest). |
| Config change not taking effect (pod on old args) | KServe reconcile lag — `oc delete deploy granite-speech-kserve -n diarization-poc` to force a clean re-render from the CR. |
| `Invalid or unsupported audio file` (500/400) | Upstream `vllm-openai` image ships **without PyAV** (`av`), which vLLM 0.23 needs to decode audio. The manifest's `install-pyav` init container `pip install`s it into a shared volume (needs PyPI egress). Robust alternative: bake `pip install av` into a custom image. |
| `Failed to apply prompt replacement for mm_items['audio'][0]` | The model's `chat_template.jinja` ignores audio parts (no `<\|audio\|>`). Force `--chat-template-content-format string` (in `VLLM_ADDITIONAL_ARGS`) so vLLM inserts the placeholder itself. `openai`/`auto` will NOT work. |
| `model not found` | Client `--model` must match `spec.model.name` (`granite-speech`). |
| `GatewayPreconditionNotMet: AuthPolicy CRD is not available` | Install **Red Hat Connectivity Link** (`rhcl-operator.v1.3.5`) / `kuadrant-operator` for the `AuthPolicy` CRD. If it persists after the CRD exists, restart the KServe controllers (see prereqs) — stale discovery cache. |
| Pod `Pending`, `untolerated taint {nvidia.com/gpu: ...}` | GPU node is tainted — add/adjust the `tolerations:` block in the manifest to match the taint. |

---

## Next steps (not in this POC)

- **Chunking + incremental decoding** for >9 min recordings with stable speaker
  numbering across chunks.
- **Evaluation harness** — WER, WDER (word diarization error rate),
  speaker-count accuracy, speaker consistency, RTF, GPU throughput.
- **Baseline comparison** — Granite vs MOSS-Transcribe-Diarize vs Whisper+pyannote.
  IBM's reported WDER: 0.9% (Fisher), 2.2% (CallHome-EN), 14.6% (AMI-SDM),
  30.2% (GALE) — clean conversational audio is far easier than distant-mic meetings.
