# Operating the ZaraVoice server

Everything is done with the `zv` tool from this folder in PowerShell: `.\zv <command>` (first run creates
`.venv`). You need the Modal login on this laptop (`.venv\Scripts\python -m modal setup`, once).

| Where things are | |
|---|---|
| Deploy settings (GPU types, region, caps, keep-warm) | `config/staging.json`, `config/prod.json` (in git) |
| Runtime settings + shared secret | Modal secret `zaravoice-<env>-secrets`; local copy `.zv/<env>.json` (git-ignored, **contains the secret: keep this laptop safe**) |
| Customer voices, samples, usage records | Modal volume `zaravoice-<env>-data` (`/users/<user>/voices/<voice>/`, `/presets/`, `/usage/<day>/`) |
| Session ledger, callback outbox, progress | Modal dicts `zaravoice-<env>-{sessions,users,outbox,progress,limits}` |
| Logs | `.\zv logs <env>` or the Modal dashboard → app → Logs (JSON lines) |

## 1. Deploy

**First time for an environment:**
```powershell
.\zv secrets init staging                     # makes the shared secret; prints it once for the website
.\zv secrets set staging ZV_USAGE_URL=https://<website>/zaravoice/usage
.\zv deploy staging                           # first build 15-25 min; later deploys 1-2 min
.\zv preset add staging --id test_3752_hd --dir presets_src\rvc3752 --test --label "TEST - Speaker 3752 HD (male)" `
    --licence "CC BY 4.0 (LibriTTS-R)" --attribution "LibriTTS-R speaker 3752 (Koizumi et al. 2023), CC BY 4.0"
.\zv prime staging                            # remake the wake-up snapshot now that a preset exists
.\zv e2e staging                              # full test against the real API
```
**Production:** the same with `prod`, and `.\zv deploy prod --yes`. Always deploy and test staging first;
staging and prod never share secrets, storage, URLs or dictionaries.

**Every later change:** `.\zv deploy <env>`. A deploy replaces the running version without dropping live
sessions that are already connected (they finish on the old containers). After each deploy, `zv deploy` makes
the memory snapshots right away (`prime`, ~$0.05-0.10): without it, the first customer after a deploy waits
60-90 s instead of ~10 s.

## 2. Settings and limits

**Deploy settings** — edit `config/<env>.json`, then `.\zv deploy <env>`:

| Key | Meaning | staging / prod |
|---|---|---|
| `region` | where GPUs run (`eu` = European Economic Area, +15 % price; `us-east`...; `""` = anywhere, not recommended: delay varies) | eu / eu |
| `routing_region` | where web traffic enters Modal (`eu-west` = Dublin) | eu-west |
| `live_gpus` | GPU types for live sessions, in order of preference (fallback list) | ["L4", "A10"] |
| `train_gpus` | GPU types for making voices | ["A10", "L4"] |
| `sessions_per_gpu` | live sessions one GPU takes before a new GPU starts (measured: L4 keeps up with 6, A10 with 8; see REPORT) | 5 |
| `live_max_containers` | **spending cap**: most live GPUs at once (→ at most `sessions_per_gpu × this` sessions; more get `BUSY`) | 2 / 5 |
| `train_max_containers` | most GPUs making voices at once (more uploads wait in the queue) | 1 / 2 |
| `api_max_containers` | CPU API containers | 2 / 4 |
| `live_idle_s` / `train_idle_s` | a GPU stops after this many idle seconds | 120 / 60 |
| `live_timeout_s` | hard limit per WebSocket connection | 15300 |
| `warm` | keep-warm schedule (below) | off |

**Runtime settings** — `.\zv secrets set <env> KEY=VALUE ...` (empty value = default), then
`.\zv stop-all <env>` to apply at once (otherwise new containers pick it up):
`ZV_USAGE_URL`, `ZV_MAX_SESSION_S` (4 h), `ZV_RESUME_GRACE_S` (60), `ZV_REPORT_EVERY_S` (30),
`ZV_TOKEN_MAX_TTL_S` (900), `ZV_MAX_UPLOAD_MB` (200), `ZV_MAX_VOICES_PER_USER` (10),
`ZV_MAX_TRAININGS_PER_DAY` (10), `ZV_TRAIN_STEPS` (100), `ZV_TRAIN_MAX_S` (60). `.\zv secrets show <env>`.

**Keep-warm schedule** (removes the ~10 s wake-up for the first user; costs ~$1.0-1.3 per hour per warm GPU,
about $25-30 per day if on all day):
```json
"warm": {"enabled": true, "min_containers": 1, "hours_utc": [7, 22], "weekdays": [0, 1, 2, 3, 4]}
```
(weekdays 0 = Monday). The housekeeping job applies it every 5 minutes. Off by default.

## 3. Shared secret rotation (no downtime)

```powershell
.\zv secrets rotate prod          # new secret is "current"; the old one is still accepted
.\zv stop-all prod                # containers restart with both secrets (live sessions reconnect by themselves)
# put the NEW secret in the website's settings and deploy the website
# wait 15 minutes (longest token lifetime), then:
.\zv secrets finish-rotation prod
.\zv stop-all prod
```
Usage callbacks are signed with the current (new) secret from step 2 on, so the website should accept both
during the switch. If the secret has leaked: do the same without waiting.

## 4. Watching costs

* `.\zv cost` — Modal's own bill for this month per app (`zaravoice-staging`, `zaravoice-prod`,
  `zaravoice-fakesite`); `.\zv cost prod --for "last month"`.
* `.\zv status` — what runs right now (each running container costs money) and the health of each env.
* **Set a spending limit in Modal** (dashboard → Settings → Usage and billing → **Workspace budget**): Modal
  stops all apps when it is reached. Suggested: staging $20/month, whole workspace = what you are willing to
  lose in a bad month. Also add a **budget alert** e-mail at 50 % and 80 %.
* The caps in `config/<env>.json` limit the worst case per hour: prod with 5 live + 2 trainer GPUs costs at
  most about 7 × $1.30 = **$9 per hour** even if something goes wrong.
* What it costs per customer: a live GPU costs ~$1.0-1.3/hour (L4/A10 in Europe incl. CPU and memory) and
  serves `sessions_per_gpu` (5) customers, so ~$0.20-0.26 per customer-hour when full; making a voice ≈ $0.02-0.04.

## 5. Add a new preset voice (licensed recordings)

1. Get a **signed licence** from the voice actor that allows a commercial voice model and its use by your
   customers in live calls (exclusivity, duration, territory, revocation). Keep it with the recordings.
2. Collect **15-30 minutes** of clean speech (studio or quiet room, one speaker, no music), WAV/FLAC.
3. Train (fast trainer, ~5 min of GPU = ~950 steps, ≈ $0.15-0.30):
   ```powershell
   .\zv preset train staging --id amara_warm --files rec\amara_*.wav --seconds 300 `
       --label "Amara (warm, female)" --licence "Licensed from <actor>, contract 2027-01" --attribution "..."
   ```
   (Or install a model trained elsewhere: `.\zv preset add <env> --id ... --dir <folder with model.pth, model.index>`.)
4. Listen to it on staging: `.\zv client staging live --voice amara_warm --file tests\data\speech_60s.wav --out out.wav`.
5. Do the same for prod, then `.\zv prime prod`. Add it to THIRD_PARTY_LICENSES.md section 6.
6. Remove the TEST presets before launch: `.\zv preset remove prod --id test_3752_hd` (and `test_vctk_p226`).

## 6. When something breaks

| Symptom | Check | Fix |
|---|---|---|
| Everything 401 `BAD_TOKEN` | `.\zv secrets show prod` vs the website's secret; website clock (`iat` in the future?) | set the same secret on both; fix the clock (NTP) |
| `BUSY` for customers | `.\zv status`: all live containers full? | raise `live_max_containers` (and the Modal budget), redeploy |
| Voices stay `processing` | `.\zv logs prod` → `voice_failed` / Modal dashboard → Trainer | errors in the log; `failed` voices keep the sample; ask the user to retry |
| Noisy uploads all `failed` with "restoration is not available" | `.\zv prime prod` prints a WARNING if Resemble Enhance did not load | check the trainer image build log |
| First session after a while takes > 30 s | snapshot missing (after a deploy) or GPU type changed | `.\zv prime <env>`; consider fewer GPU types in `live_gpus` |
| Website gets no usage callbacks | `GET /v1/health` → `stats.outbox` (`pending` growing = website unreachable; `dead` > 0 = gave up) | fix the website URL/secret (`zv secrets set ... ZV_USAGE_URL=`); pending events are retried automatically; for dead ones use `GET /v1/usage` |
| Delay suddenly high for everyone | Modal status page; region (`/v1/health` → `region`) | if Modal has no GPUs in Europe, set `region` to `""` temporarily and redeploy |
| A bug is burning money | `.\zv stop-all prod --disable` | takes the app OFFLINE at once (customers get errors); fix; `.\zv deploy prod --yes` |
| GPU stuck / weird state | `.\zv stop-all prod` | stops all containers; the next request starts fresh ones (~10 s); live users reconnect |
| Restore a deleted environment | volumes are not deleted by stop/undeploy | redeploy; data is still there |

Logs to look for: `live_refused` (code), `live_open_error`, `live_stream_error`, `voice_failed`,
`usage_callback_failed` / `usage_callback_dead`, `ledger_update_failed`, `housekeeping` (every 5 min).
They never contain audio, names, e-mail or IP addresses; `uh` is a one-way hash of the user id (compute it with
`python -c "from server.log import user_hash; print(user_hash('u_123'))"` to find one customer's lines).

## 7. Data protection notes

* A customer's sample and model live only in `/users/<user id>/voices/<voice id>/` of that environment's
  volume and are only ever loaded for that user's tokens. Deleting the voice deletes both. On account deletion
  the website must call `DELETE` for each voice.
* No session audio is stored. Usage records (ids + seconds) are kept in `/usage/<day>/`.
* Modal encrypts volumes at rest. Access to the Modal workspace = access to all voices: protect that login
  (2FA) and this laptop's `.zv/` folder.
