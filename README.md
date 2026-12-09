# ZaraVoice server

The production voice server for **ZaraVoice**, the live voice changer in ZaraFace. Built from the prototype
`zaravoice-lab` (rounds 1-6). Separate service; nothing here is customer-facing yet.

* **Engine:** RVC v2 only (MIT). No Seed-VC / MeanVC2 / X-VC. Licences: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).
* **Hosting:** Modal, Europe by default, GPU fallback lists, scale to zero, memory + GPU snapshots (~10 s
  wake-up), spending caps (max containers per part).
* **Two apps from the same code:** `zaravoice-staging` and `zaravoice-prod` (own secrets, volume, URLs).
* **Voices:** two TEST presets (Speaker 3752 HD, VCTK p226) and customer voices made from an upload or a
  recording: quality check → restoration if noisy/echoey/phone → quick RVC training → ready in ~45-75 s, or a
  clear rejection with a tip.
* **Live:** Opus over WebSocket, relative noise gate, pitch locked from the client's pitch value (round-5
  fallback), loudness levelling + limiter, 0.25 s chunks. Noise suppression stays on the client (RNNoise).
* **Website integration:** short-lived HS256 tokens signed by the ZaraFace website; signed, retried, idempotent
  usage callbacks; usage listing for reconciliation.

| Document | For |
|---|---|
| [docs/API.md](docs/API.md) | the ZaraFace website and desktop app developers: every endpoint, the live protocol, errors, callbacks, examples |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | deploying, secrets and rotation, limits, costs, presets, troubleshooting |
| [docs/REPORT.md](docs/REPORT.md) | what was built and measured (timings, capacity, delay, costs, tests) |

## Layout

```
modal_app.py         the Modal deployment (ZV_ENV=staging|prod): api, Live, Trainer, housekeeping, loadtest
config/              deploy settings per environment (GPU types, region, caps, keep-warm)
docker/              the GPU image (plain Dockerfile, RVC only) and the model download script
server/              the service: auth (tokens), api (HTTP), live (WebSocket), worker (restore + training),
                     metering (ledger + callbacks), storage (per-user volume layout), quality, audio_io,
                     rvc_engine / rvc_fast / gate / leveler / codec (from the prototype)
zvclient/            reference client: HTTP API, live Opus streaming, capacity test
zv.py, zv.bat        the operator tool
tools/               e2e test, fake website (usage callbacks) + modal_fakesite.py to host it
tests/               unit tests (pytest) and test audio
```

## Quick start

```powershell
.\zv secrets init staging
.\zv fakesite deploy                                   # test receiver for usage callbacks
.\zv secrets set staging ZV_USAGE_URL=<fakesite url>/zaravoice/usage
.\zv deploy staging
.\zv preset add staging --id test_3752_hd --dir presets_src\rvc3752 --test --label "TEST - Speaker 3752 HD"
.\zv prime staging
.venv\Scripts\python -m pytest -q                      # unit tests
.\zv e2e staging                                       # end-to-end against staging
.\zv cost
```
