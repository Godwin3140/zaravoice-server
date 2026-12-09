# ZaraVoice server API (v1)

For the two clients: the **ZaraFace website** (its server signs tokens, receives usage callbacks, reconciles
usage) and the **ZaraFace desktop app** (uploads/records samples, shows progress, runs live sessions).

Two environments, each with two base URLs (printed by `zv deploy`, also in `GET /v1/health` as `live_url`):

| | API (HTTPS, CPU) | Live (WebSocket, GPU) |
|---|---|---|
| staging | `https://cap2020202020--zaravoice-staging-api.eu-west.modal.run` | `wss://cap2020202020--zaravoice-staging-live.eu-west.modal.run/v1/live` |
| prod | `https://cap2020202020--zaravoice-prod-api.eu-west.modal.run` | `wss://cap2020202020--zaravoice-prod-live.eu-west.modal.run/v1/live` |

(Exact URLs: `.\zv status`, or `.zv/<env>.json` after a deploy. Staging and prod have separate secrets, storage
and URLs; a staging token never works in prod.)

Contents: [1 Tokens](#1-tokens) · [2 Errors](#2-errors) · [3 Health](#3-health) · [4 Voices](#4-voices) ·
[5 Live sessions](#5-live-sessions-websocket) · [6 Usage callbacks](#6-usage-callbacks-server--website) ·
[7 Usage listing](#7-usage-listing-reconciliation) · [8 Limits](#8-limits) · [9 Flows](#9-flows-step-by-step)

---

## 1. Tokens

Every request and every WebSocket needs a **short-lived token signed by the ZaraFace website's server** with
the shared secret (HMAC-SHA256). The token format is a standard **JWT with `alg: HS256`**, so any JWT library
makes it (PHP `firebase/php-jwt`, Node `jsonwebtoken`, Python `PyJWT`...). **The shared secret never leaves the
website's server**: the desktop app asks the website for a token (with the user's login) and passes it on.

| Claim | Meaning | Rules |
|---|---|---|
| `iss` | issuer | always `"zaraface"` |
| `aud` | which server | `"zaravoice-staging"` or `"zaravoice-prod"` |
| `sub` | the website's user id | `[A-Za-z0-9_-]{1,64}`; an internal id, **not** an e-mail address |
| `act` | allowed action | `live`, `voice_upload`, `voice_read`, `voice_delete`, `usage_read` |
| `vid` | voice id | `[A-Za-z0-9_-]{1,64}`; required for `live`, `voice_upload`, `voice_delete`; optional for `voice_read` (then any of the user's voices) |
| `sid` | live session id | `live` only: `[A-Za-z0-9_-]{8,64}`, made by the website, unique per session (e.g. a UUID) |
| `max_s` | seconds the session may use | `live` only: the customer's **remaining voice seconds** when the session starts |
| `iat`, `exp` | issued / expires (unix seconds) | `exp - iat` ≤ **900 s** (15 min); 60 s clock tolerance |
| `jti` | optional unique id | ignored by the server |

Pass it as `Authorization: Bearer <token>` (HTTP), or `?token=<token>`. For the WebSocket, put it in the
first (`start`) message as `"token"` (recommended: keeps it out of URLs), or `?token=` / the header.

What each action allows:

| `act` | Allows | `vid` |
|---|---|---|
| `voice_upload` | `POST /v1/voices` creating voice `vid`, and `GET /v1/voices/{vid}` to follow its progress | the NEW voice id (the website chooses it, e.g. `v_` + UUID) |
| `voice_read` | `GET /v1/voices`, `GET /v1/voices/{id}` | optional: limits it to one voice |
| `voice_delete` | `DELETE /v1/voices/{vid}` | required |
| `live` | one live session (`sid`) with voice `vid`, up to `max_s` seconds; `GET /v1/live/wake` | required (the user's own voice or a preset id) |
| `usage_read` | `GET /v1/usage` (website server only; use `sub: "zaraface-website"`) | – |

The server always takes the user from `sub` and looks only in that user's storage: a token for user A can never
read, use or delete user B's voice (that voice simply does not exist for A: `VOICE_NOT_FOUND`).

**Example (PHP, firebase/php-jwt):**
```php
use Firebase\JWT\JWT;
$now = time();
$token = JWT::encode([
  'iss' => 'zaraface', 'aud' => 'zaravoice-prod', 'sub' => (string)$user->id, 'act' => 'live',
  'vid' => $voiceId, 'sid' => bin2hex(random_bytes(16)), 'max_s' => $user->voiceSecondsLeft(),
  'iat' => $now, 'exp' => $now + 600,
], getenv('ZARAVOICE_SHARED_SECRET'), 'HS256');
```
**Example (Node, jsonwebtoken):**
```js
const token = jwt.sign({ iss: 'zaraface', aud: 'zaravoice-prod', sub: String(user.id), act: 'voice_upload',
  vid: 'v_' + crypto.randomUUID().replaceAll('-', '') }, process.env.ZARAVOICE_SHARED_SECRET,
  { algorithm: 'HS256', expiresIn: 600 });       // jsonwebtoken adds iat/exp
```
**Example (Python):** `jwt.encode({...}, secret, algorithm="HS256")` — tested against this server
(`tests/test_auth.py::test_pyjwt_compatible`).

For tests without the website: `.\zv token staging --user u1 --action live --voice test_3752_hd --sid s-12345678 --max-s 600`.

---

## 2. Errors

HTTP errors: JSON body `{"error": {"code": "...", "message": "...", "tip": "..."}}` (`tip` and extra fields
only where useful). WebSocket errors: a text message `{"type": "error", "code": "...", "message": "...",
"fatal": true}` followed by a close with the close code below. **Switch on `code`, never on the message.**

| code | HTTP | WS close | When | What the app should do |
|---|---|---|---|---|
| `BAD_TOKEN` | 401 | 4401 | missing, malformed, wrong signature, wrong audience, lifetime > 15 min | get a new token; if it keeps happening, the secret is wrong |
| `TOKEN_EXPIRED` | 401 | 4401 | `exp` passed | get a new token and retry |
| `FORBIDDEN` | 403 | 4403 | token for another action/voice; deleting a preset; session id of another user | bug in the caller |
| `VOICE_NOT_FOUND` | 404 | 4404 | no such voice for this user (also: another user's voice) | refresh the voice list |
| `VOICE_NOT_READY` | 409 | 4409 | voice still being made (extra: `status`, `stage`) | wait, poll `GET /v1/voices/{id}` |
| `VOICE_EXISTS` | 409 | – | upload with a `vid` that is already used (or a preset id) | use a new id |
| `VOICE_LIMIT` | 409 | – | user has the maximum number of voices (default 10) | ask the user to delete one |
| `TRAINING_LIMIT` | 429 | – | too many new voices today (default 10 per user per day) | try tomorrow |
| `OUT_OF_MINUTES` | 402 | 4402 | session reached `max_s`, or `max_s` = 0 (extra: `seconds_used`, `seconds_allowed`) | switch to pass-through; offer to buy minutes |
| `MAX_SESSION_LENGTH` | 403 | 4408 | session reached the server's maximum length (default 4 h) | start a new session (new `sid`) |
| `SESSION_ENDED` | 410 | 4410 | reconnect to a session that has already ended | start a new session (new `sid`) |
| `SESSION_REPLACED` | 409 | 4409 | the same user started another session (newest wins), or a newer connection resumed this one | stop this connection quietly |
| `IDLE_TIMEOUT` | 408 | 4408 | no audio for 120 s | reconnect when the user talks again |
| `BUSY` | 503 | 4429 | all GPUs at their limit (cap reached) | retry after 2-5 s with back-off; show "busy" after ~30 s |
| `BAD_REQUEST` | 400 | 4400 | malformed request / start message | bug in the caller |
| `FILE_TOO_LARGE` | 413 | – | upload over the limit (default 200 MB) | pick a shorter file |
| `UNREADABLE_FILE` | 422 | – | not an audio/video file, or no sound track | show the message |
| `SAMPLE_REJECTED` | 422 | – | sample cannot make a voice (extra: `reason`, `tip`, `quality`) | show `message` + `tip`, let the user record again |
| `INTERNAL` | 500 | 4500 | server error (logged) | retry later |

`SAMPLE_REJECTED` reasons: `NO_SOUND`, `TOO_SHORT`, `DISTORTED` (at upload), and after restoration
`TOO_NOISY`, `TOO_MUCH_ECHO`, `PHONE_QUALITY`.

---

## 3. Health

`GET /v1/health` — no token. For monitoring (uptime checks every minute are fine: the API is a small CPU
container). Never contains secrets or user data.

```json
{
  "ok": true, "service": "zaravoice", "version": "1.0.0", "time": 1796803099.2,
  "settings": {"env": "prod", "usage_callbacks": true, "token_max_ttl_s": 900, "max_session_s": 14400,
               "resume_grace_s": 60, "report_every_s": 30, "max_upload_mb": 200, "max_voices_per_user": 10,
               "sessions_per_gpu": 5, "secret_configured": true, "secret_rotation_in_progress": false},
  "stats": {"live_sessions": 3, "voices_in_progress": 1,
            "outbox": {"pending": 0, "dead": 0, "delivered_recent": 412}},
  "container": "…", "region": "eu-west-1", "app": "zaravoice-prod",
  "live_url": "https://cap2020202020--zaravoice-prod-live.eu-west.modal.run",
  "deploy": {"region": "eu", "live_gpus": ["L4", "A10"], "train_gpus": ["A10", "L4"], "sessions_per_gpu": 5,
             "live_max_containers": 5, "train_max_containers": 2, "warm": {"enabled": false, ...}}
}
```
Alert if: the request fails, `outbox.dead > 0` (callbacks the website never accepted), or `outbox.pending`
stays high (website down).

---

## 4. Voices

A voice object (fields appear when known):
```json
{
  "voice_id": "v_8f2c1e0a9b", "kind": "custom",
  "status": "processing", "stage": "training", "progress": 64,
  "created_at": 1796803100.1, "updated_at": 1796803131.0, "ready_at": null, "source": "recording",
  "quality": {"score": 96, "verdict": "great", "label": "Great quality ✓", "tip": "", "problems": [],
              "metrics": {"speech_s": 18.4, "snr_db": 41.2, "loudness_lufs": -24.3, "...": "..."}},
  "restored": false, "quality_after_restore": null,
  "sample": {"original_s": 21.3, "speech_s": 18.4, "used_s": 19.9, "bytes_uploaded": 882044, "stored": "sample.flac"},
  "model": null, "error": null
}
```

| `status` | `stage` (progress %) | Meaning |
|---|---|---|
| `processing` | `queued` 0 → `preparing` 5 → `restoring` 10 → `checking` 28 → `training` 30-90 → `saving` 92 | being made (`restoring`/`checking` only for noisy, echoey or phone-quality samples) |
| `ready` | `ready` 100 | usable in live sessions; `model` has `sr`, `f0_median`, `steps`, `gpu` |
| `rejected` | `rejected` | still too poor after restoration: **no voice was made and the sample was deleted**; `error.reason` + `error.tip` say why |
| `failed` | `failed` | server problem; the sample is kept (`error.code` = `TRAINING_FAILED`) |

Presets have `kind: "preset"`, `status: "ready"`, `label`, `licence`, `attribution`, and **`test: true` for the
two current TEST presets** (`test_3752_hd`, `test_vctk_p226`) — show them as test voices or hide them in prod
until real licensed presets replace them.

### 4.1 Create a voice — `POST /v1/voices`

Token: `act=voice_upload`, `vid` = the new voice id (website-chosen). Body: the file itself (any common
**audio or video** format: wav, mp3, m4a/aac, ogg/opus, flac, webm, mp4, mov, 3gp...), up to 200 MB, either
* raw body: `Content-Type: application/octet-stream` (or `audio/*`, `video/*`), `?source=recording|upload`, or
* `multipart/form-data` with field `file` (and optional field `source`).

The server reads the first sound track (up to 10 min), checks it (< 1 s), then either refuses it at once or
starts making the voice. Ideal sample: **20-30 s of the user speaking**, quiet room.

```http
POST /v1/voices?source=recording HTTP/1.1
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
Content-Type: application/octet-stream

<file bytes>
```
`202 Accepted` — the voice is being made:
```json
{
  "voice": {"voice_id": "v_8f2c1e0a9b", "kind": "custom", "status": "processing", "stage": "queued",
            "progress": 0, "source": "recording",
            "quality": {"score": 96, "verdict": "great", "label": "Great quality ✓", "tip": "", "problems": []},
            "sample": {"original_s": 21.3, "speech_s": 18.4, "used_s": 19.9}},
  "poll": "/v1/voices/v_8f2c1e0a9b",
  "expected_seconds": 45
}
```
(`expected_seconds` is 60 when the sample needs restoration: `quality.problems` contains `noisy`, `echo` or
`phone`.)

`422` — refused, no voice made, nothing stored:
```json
{"error": {"code": "SAMPLE_REJECTED", "message": "There is not enough speech in this sample.",
           "tip": "Record or upload at least 15 seconds of you speaking (20-30 s is best).", "reason": "TOO_SHORT",
           "quality": {"score": 31, "verdict": "short", "label": "Too short", "problems": ["short"], "metrics": {...}}}}
```

### 4.2 Progress / status — `GET /v1/voices/{voice_id}`

Token: `act=voice_read` (or the same `voice_upload` token). Poll **every 1-2 s** while `status` is
`processing`; the upload-to-ready time is about 45-75 s (section 9). Response: the voice object. A voice
rejected after restoration answers (for 7 days):
```json
{"voice_id": "v_8f2c1e0a9b", "kind": "custom", "status": "rejected", "stage": "rejected", "progress": 100,
 "error": {"code": "SAMPLE_REJECTED", "reason": "TOO_NOISY",
           "message": "There is still too much background noise, even after cleaning.",
           "tip": "Record somewhere quieter, away from fans, generators and the road."},
 "quality": {...}, "quality_after_restore": {...}}
```

### 4.3 List — `GET /v1/voices`

Token: `act=voice_read` (no `vid`).
```json
{"user_id": "u_123",
 "presets": [{"voice_id": "test_3752_hd", "kind": "preset", "status": "ready", "test": true,
              "label": "TEST – Speaker 3752 HD (male)", "licence": "CC BY 4.0 (LibriTTS-R)", "attribution": "..."},
             {"voice_id": "test_vctk_p226", "kind": "preset", "status": "ready", "test": true, "label": "..."}],
 "voices": [{"voice_id": "v_8f2c1e0a9b", "kind": "custom", "status": "ready", "...": "..."}]}
```
The server keeps no voice names: store the user's name for each `voice_id` on the website.

### 4.4 Delete — `DELETE /v1/voices/{voice_id}`

Token: `act=voice_delete`, `vid` = that voice. Deletes the **model and the stored sample** (the whole folder).
If the voice is still being made, the job is cancelled and cleans up after itself.
```json
{"deleted": true, "voice_id": "v_8f2c1e0a9b", "sample_deleted": true, "model_deleted": true}
```
Also call it for every voice when a customer deletes their account.

---

## 5. Live sessions (WebSocket)

Audio is **Opus, 48 kHz mono, 10 ms frames**, one binary message per **0.25 s chunk** each way (prototype's best
settings: ~22 kbit/s up, ~35 kbit/s down). The server converts with RVC v2, keeps the pitch locked from your
pitch value, gates silence relative to your background noise, and levels the voice to -17 LUFS with a -1 dBTP
limiter. **There is no noise suppression on the server: the app runs RNNoise before encoding** (prototype
`client/denoise_live.py`, BSD-3).

### 5.1 Wake the GPU early (recommended)

`GET {live}/v1/live/wake?token=<live token>` → `{"ok": true, "gpu": "NVIDIA L4", "active_sessions": 0, "capacity": 5}`.
Call it **when the Voice tab opens**, not when the user presses Start: a sleeping GPU takes ~10 s to wake
(memory snapshot), so Start is then instant. Waking costs ~2.5 GPU-minutes if nobody talks (~$0.04).

### 5.2 Connect and start

`wss://…-live.eu-west.modal.run/v1/live`, then send one text message:
```json
{"type": "start", "proto": 3, "codec": "opus", "chunk_seconds": 0.25, "token": "<live token>",
 "src_f0": 117.6, "src_f0_guess": null, "up_kbps": 24, "down_kbps": 40}
```
| key | meaning |
|---|---|
| `proto` | must be `3` |
| `codec` | must be `"opus"` |
| `chunk_seconds` | 0.1-0.5; **0.25 recommended** (tested best for RVC) |
| `src_f0` | the user's speaking pitch (Hz) from the app's **pitch check** for this microphone: pitch locked from the first word |
| `src_f0_guess` | if there is no pitch check for this mic: the user's last measured pitch from any mic (checked and corrected at a pause). Neither given: the server measures the first 0.5 s of speech (round-5 fallback; never mutes meanwhile) |
| `down_kbps` | Opus bit rate of the converted voice (16-64, default 40) |
| `level` / `level_target` | `false` turns the loudness levelling off / target LUFS (default -17) |
| `index_rate`, `pitch_shift` | expert overrides (defaults: 0.5, `"auto"`) |

The server answers `ready` (or an `error`, section 2):
```json
{"type": "ready", "proto": 3, "codec": "opus", "sample_rate": 48000, "frame_ms": 10,
 "session_id": "4f0c2b8e9a1d4c7e", "voice_id": "v_8f2c1e0a9b", "resumed": false, "engine": "rvc",
 "engine_sample_rate": 40000, "chunk_seconds": 0.25, "chunk_samples": 10000, "lookahead_ms": 60,
 "seconds_used": 0.0, "seconds_allowed": 1800.0, "seconds_left": 1800.0, "max_backlog": 2,
 "gpu": "NVIDIA L4", "active_sessions": 2,
 "pitch": {"target_f0": 106.9, "locked": true, "pitch_shift": -2.0},
 "level": {"target_lufs": -17.0, "ceiling_dbtp": -1.0, "delay_ms": 3.0}}
```

### 5.3 Audio messages

**Client → server (binary):** 12-byte header + Opus packets
```
uint32 LE  seq          chunk counter (0, 1, 2 ...)
float64 LE client_time  any clock of the client (echoed back; used to measure delay)
then, for each 10 ms Opus packet of this 0.25 s chunk:  uint16 LE length + packet bytes
```
(25 packets of 480 samples per 0.25 s chunk; an Opus encoder at 48 kHz mono, application "lowdelay" /
`OPUS_APPLICATION_RESTRICTED_LOWDELAY`, 10 ms frames, VBR, 24 kbit/s.)
Optional **prefill**: `seq = 0xFFFFFFFF` + raw int16 mono PCM at `engine_sample_rate` (up to 3 s of the user's
recent speech) fills the model's past context so the very first chunk sounds like the rest.

**Server → client (binary):** 53-byte header + Opus packets (same packet framing)
```
uint32  seq           the chunk this answers
float64 client_time   echoed
float32 gpu_ms        conversion time on the GPU
float32 server_ms     receive -> send inside the server
uint8   flags         1 = dropped (server behind: silence returned), 2 = gated (input was silence)
float32 rms_db        input level of this chunk
float32 gate_db       the gate it was compared with (background + 10 dB)
float64 srv_recv_s    server clock (seconds since session start) at receive
float64 srv_send_s    ... at send
```
Struct formats: in `<Id`, out `<IdffBffdd`. Reference implementation: `zvclient/live.py` (and the prototype's
`client/live.py` for the jitter buffer and flow control).

**Server → client (text), during the session:**
| message | when |
|---|---|
| `{"type":"pitch","event":"locked","how":"given","src_f0":117.6,"target_f0":106.9,"pitch_shift":-2.0}` | pitch locked (also `"event":"corrected"` at a pause, `"estimate"` after 10 s: store `src_f0` for next time) |
| `{"type":"level","gain_db":12.3,"speech_lufs":-17.4,"limiter_db":0.0,...}` | about once a second |
| `{"type":"usage","seconds_used":120.0,"seconds_left":1680.0}` | every 10 s: show remaining minutes; warn at 60 s left |
| `{"type":"pong","t":...,"server_time":...}` | answer to `{"type":"ping","t":...}` (optional heartbeat) |
| `{"type":"prefilled",...}` | after a prefill |
| `{"type":"error",...}` then close | section 2 (e.g. `OUT_OF_MINUTES` exactly when `max_s` is used up) |
| `{"type":"ended","reason":"client_stop","seconds_used":312.5}` | after the client's `stop` |

### 5.4 Stop

Send `{"type": "stop"}` → the server answers `ended` and closes. The session is finished and billed (final
callback). **Closing without `stop` is treated as a network drop** (see 5.5).

### 5.5 Network drops: resume without being charged twice

If the connection breaks (no `stop`), the server keeps the session open for **60 s**. Reconnect and send the
same `start` with a token for the **same `sid`** (the original token still works for this even if it has
expired since; or ask the website for a fresh one with the same `sid`):
* `ready` then says `"resumed": true` and `seconds_used` = what was already counted; counting continues from
  there. The time you were disconnected is not counted, and no second `session.start` is reported.
* The allowance stays the one fixed when the session started (a reconnect token cannot raise it).
* After 60 s without a reconnect the session ends (`reason: "disconnected"`); a later reconnect gets
  `SESSION_ENDED` → start a new session with a new `sid`.
* If an old half-open connection is still around, it receives `SESSION_REPLACED` and stops.

App behaviour: on a drop keep playing silence / pass-through, reconnect with back-off (0.5 s, 1 s, 2 s, ...),
resend `start` with the same `sid`, then continue sending chunks with new `seq` numbers.

### 5.6 Rules the server enforces

* One live session per user: a new session (new `sid`) for the same user ends the older one (`SESSION_REPLACED`).
* Metering = **seconds of audio streamed** (every chunk received counts 0.25 s, speech or silence).
* The server answers `BUSY` when its GPUs are full (`sessions_per_gpu` per GPU × `live_max_containers`).
* No audio is stored. Logs contain no audio, no names, no e-mail, no IP addresses; user ids only as a hash.

---

## 6. Usage callbacks (server → website)

When a staging/prod secret has `ZV_USAGE_URL` set, the server POSTs JSON to that URL:
`session.start` when a session opens, `session.progress` **every 30 s**, `session.end` when it ends (with the
summary). Retried until the website answers **2xx** (5 s, 10 s, 20 s ... then every 10 min, for ~2 days).

```http
POST /zaravoice/usage HTTP/1.1
Content-Type: application/json
X-ZaraVoice-Signature: t=1796803160,v1=5f2b9c...e1
Idempotency-Key: 4f0c2b8e9a1d4c7e:00002

{"event_id": "4f0c2b8e9a1d4c7e:00002", "type": "session.progress", "seq": 2, "env": "prod",
 "session_id": "4f0c2b8e9a1d4c7e", "user_id": "u_123", "voice_id": "v_8f2c1e0a9b",
 "seconds_used": 60.0, "seconds_allowed": 1800.0, "started_at": 1796803100.2,
 "occurred_at": 1796803160.4, "sent_at": 1796803160.5, "attempt": 1}
```
End event:
```json
{"event_id": "4f0c2b8e9a1d4c7e:00011", "type": "session.end", "seq": 11, "env": "prod", "final": true,
 "session_id": "4f0c2b8e9a1d4c7e", "user_id": "u_123", "voice_id": "v_8f2c1e0a9b", "reason": "client_stop",
 "seconds_used": 312.5, "seconds_allowed": 1800.0, "started_at": 1796803100.2, "occurred_at": 1796803420.9,
 "summary": {"seconds_used": 312.5, "wall_seconds": 320.7, "reconnects": 1, "chunks": 1250, "dropped_chunks": 0,
             "gpu": "NVIDIA L4", "gpu_ms_avg": 31.2, "gpu_ms_p95": 44.0, "gated_chunks": 410}}
```
`reason`: `client_stop`, `out_of_minutes`, `max_length`, `replaced`, `disconnected` (no reconnect within 60 s),
`lost` (the server container vanished), `idle_timeout`, `session_replaced`.

**What the website must do** (the fake website `tools/fake_website.py` is a working example):
1. **Verify the signature**: `expected = HMAC_SHA256(shared_secret, t + "." + raw_body)` as lowercase hex;
   compare in constant time with `v1`; reject if `|now - t| > 300 s`. Answer 401 if wrong.
2. **Ignore duplicates**: store `event_id`; if seen, answer 200 and do nothing.
3. **Bill cumulatively**: `seconds_used` is the session's **total so far**. Keep per `session_id` the highest
   value seen and charge the difference to the user's minutes. A retried, duplicated or reordered event can
   then never charge twice.
4. Answer **2xx quickly** (< 5 s), do slow work afterwards.

PHP check example:
```php
[$t, $v1] = array_map(fn($p) => explode('=', $p, 2)[1], explode(',', $_SERVER['HTTP_X_ZARAVOICE_SIGNATURE']));
$body = file_get_contents('php://input');
$ok = abs(time() - (int)$t) <= 300 && hash_equals(hash_hmac('sha256', $t . '.' . $body, $secret), $v1);
```

---

## 7. Usage listing (reconciliation)

`GET /v1/usage?from=YYYY-MM-DD&to=YYYY-MM-DD[&user_id=u_123]` (UTC days, default today) — token
`act=usage_read` from the website's server. Finished sessions come from the server's own records (one per
session, written when it ends), running ones from the live ledger:
```json
{"from": "2026-12-09", "to": "2026-12-09", "user_id": null,
 "sessions": [{"session_id": "4f0c2b8e9a1d4c7e", "user_id": "u_123", "voice_id": "v_8f2c1e0a9b",
               "seconds_used": 312.5, "seconds_allowed": 1800.0, "started_at": 1796803100.2,
               "ended_at": 1796803420.9, "end_reason": "client_stop", "reconnects": 1, "summary": {...}}],
 "running": [{"session_id": "...", "user_id": "u_456", "voice_id": "test_3752_hd", "seconds_used": 90.0,
              "seconds_allowed": 600.0, "started_at": 1796803300.0, "status": "active", "reconnects": 0}],
 "total_seconds_finished": 312.5}
```
Run it nightly for yesterday and compare with what the callbacks billed; they must match.

---

## 8. Limits

| Setting (Modal secret / `zv secrets set`) | Default |
|---|---|
| `ZV_TOKEN_MAX_TTL_S` token lifetime | 900 s |
| `ZV_MAX_SESSION_S` maximum session length | 14400 s (4 h) |
| `ZV_RESUME_GRACE_S` reconnect window | 60 s |
| `ZV_REPORT_EVERY_S` progress callback interval | 30 s |
| `ZV_MAX_UPLOAD_MB` upload size | 200 MB |
| `ZV_MAX_VOICES_PER_USER` | 10 |
| `ZV_MAX_TRAININGS_PER_DAY` per user | 10 |
| sessions per GPU, GPU types, caps (config/<env>.json) | see docs/OPERATIONS.md |

---

## 9. Flows step by step

**Making a voice (desktop app + website):**
1. App: user records 20-30 s (or picks a file). Optional local quality check (prototype `client/quality.py`)
   for instant feedback; the server checks again anyway.
2. App → website: "I want to upload a voice" → website checks the plan, picks `vid`, returns a
   `voice_upload` token (and stores `vid` + the user's name for it).
3. App → `POST /v1/voices` with the file → `202` (or `422` + tip → let the user record again).
4. App polls `GET /v1/voices/{vid}` every 1-2 s and shows `stage` / `progress` → `ready` in ~45-75 s
   (or `rejected` + tip, or `failed`).

**Live:**
1. Voice tab opens → website gives a `live` token (`sid`, `vid`, `max_s` = remaining seconds) → app calls
   `/v1/live/wake`.
2. Start → WebSocket, `start` (with `src_f0` from the pitch check) → `ready` → stream.
3. Show `usage` (minutes left); on `OUT_OF_MINUTES` switch to pass-through.
4. Network drop → reconnect with the same `sid` within 60 s. Stop → send `stop`.
5. Website receives `session.start` / `session.progress` / `session.end` and deducts minutes.
