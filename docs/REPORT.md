# ZaraVoice server: build and test report (staging, 2026-12-09)

## Status

| Part | State |
|---|---|
| Unit tests (tokens, metering, ownership, quality verdicts, API, live protocol, callback receiver) | **75 pass** (`.venv\Scripts\python -m pytest -q`) |
| `zaravoice-staging` on Modal (EU, API + Live + Trainer + housekeeping) | deployed, two TEST presets installed, snapshots made |
| Restoration (WPE + Resemble Enhance) in the trainer | works (noisy sample: "Too noisy" 36 → "Great quality" 99) |
| End-to-end test against staging (`.\zv e2e staging`) | **23/23 checks pass** (run 3, `results/e2e_staging_20261209_103828.json`): upload → ready, restoration, rejection, live over Opus, resume without double charge, out-of-minutes stop, other user refused, unsigned token refused, signed usage callbacks to the fake website, usage endpoint agrees, deletion, cold wake-up |
| Capacity test (sessions per GPU on L4 and A10) | **not run yet**; `sessions_per_gpu` stays at 4 (lab: A10 kept up with 5 streams at 0.25 s) |
| `zaravoice-prod` | not deployed yet (same steps as staging, see OPERATIONS.md) |

## Measured on staging

| What | Result |
|---|---|
| Clean 20 s recording → ready | **47-56 s** with the trainer awake (training 34 s, 100 steps on A10); 82 s when the trainer GPU had to wake first |
| Noisy recording → restored → ready | **51-58 s** (restoration ~4 s; quality "Too noisy" 36 → "Great" 99) |
| Too short (1.3 s) recording | refused at once (422 `TOO_SHORT` + tip), nothing stored |
| Live wake-up from zero (memory + GPU snapshot) | **2.3-3.5 s** to `ready` after `/v1/live/wake`, first converted audio 245-252 ms later (L4). Without calling wake first the first connect took 9-42 s: the app must call wake when the Voice tab opens |
| Live, laptop → Europe (eu-west), TEST preset | A10: 80/80 chunks, round trip **189 ms** median / 214 ms p95, GPU 26 ms per 0.25 s chunk. L4: 160 chunks (1 dropped in one run), round trip **208-211 ms** median / 244-298 ms p95, GPU 41 ms. Network alone laptop → Dublin: ~150-155 ms |
| Usage callbacks | start / progress (every 30 s) / end received and verified by the fake website; billed 40 s, 20 s (resumed session, once) and 5 s (out of minutes) exactly; usage endpoint agrees. 16 callbacks refused by a broken receiver were retried and delivered once it was fixed, each billed once |
| Output loudness | -17.3 LUFS, peak -0.64 dBTP (target -17 / -1) |
| Modal cost so far this month | staging **$1.05** (all builds, snapshots, three e2e runs); lab $3.78 |

The round trip does not include the 0.25 s chunk itself or the client's buffers; it is the network and server part.

## Bugs found by the e2e run and fixed

* The fake website (test receiver) answered 422 to every callback (`from __future__ import annotations` hid FastAPI's `Request` type). Fixed; test `tests/test_fake_website.py`. The server side was correct: it kept retrying.

* **A voice's status showed "ready" with stale details** (`restored=false`, no `model`): the API container read
  its own old copy of the voice's file from the shared volume. It now reloads the volume when a voice reaches a
  final state (`server/api.py`, test `test_finished_voice_is_read_fresh_from_the_volume`).

Found while deploying:

* Resemble Enhance imports DeepSpeed, which breaks with PyTorch 2.5 (0.12) or needs a CUDA compiler (0.16).
  DeepSpeed is now **not installed**: a small inference-only stand-in (`docker/stubs/deepspeed`) satisfies its
  imports.
* NumPy 2 broke Resemble Enhance's sampler: the trainer image pins NumPy 1.26.4.
