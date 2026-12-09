"""Error codes shared by the HTTP API and the live WebSocket. Clients switch on `code`, never on the message.

HTTP: {"error": {"code": "...", "message": "...", "tip": "..."}} with the HTTP status below.
WebSocket: text {"type": "error", "code": "...", "message": "...", "fatal": true} then close with the close code below.
"""
from __future__ import annotations

# code: (http status, websocket close code, default message)
CODES = {
    "BAD_TOKEN": (401, 4401, "The token is missing, malformed or not signed by ZaraFace."),
    "TOKEN_EXPIRED": (401, 4401, "The token has expired: get a new one from the website."),
    "FORBIDDEN": (403, 4403, "This token does not allow this action or this voice."),
    "VOICE_NOT_FOUND": (404, 4404, "No such voice for this user."),
    "VOICE_NOT_READY": (409, 4409, "The voice is still being prepared."),
    "VOICE_LIMIT": (409, 4409, "Too many voices: delete one first."),
    "VOICE_EXISTS": (409, 4409, "A voice with this id already exists."),
    "TRAINING_LIMIT": (429, 4429, "Too many new voices today: try again tomorrow."),
    "OUT_OF_MINUTES": (402, 4402, "No voice minutes left."),
    "MAX_SESSION_LENGTH": (403, 4408, "The session reached its maximum length."),
    "SESSION_ENDED": (410, 4410, "This session has ended: start a new one."),
    "SESSION_REPLACED": (409, 4409, "This session was replaced by a newer one for the same user."),
    "IDLE_TIMEOUT": (408, 4408, "No audio received for too long."),
    "BUSY": (503, 4429, "All voice servers are busy: try again in a few seconds."),
    "BAD_REQUEST": (400, 4400, "The request is not valid."),
    "FILE_TOO_LARGE": (413, 4413, "The file is larger than the upload limit."),
    "UNREADABLE_FILE": (422, 4400, "The file is not a readable audio or video file."),
    "SAMPLE_REJECTED": (422, 4400, "The sample is not good enough to make a voice."),
    "INTERNAL": (500, 4500, "Something went wrong on the voice server."),
}


class ApiError(Exception):
    def __init__(self, code: str, message: str = None, tip: str = None, **extra):
        if code not in CODES:
            code = "INTERNAL"
        super().__init__(message or CODES[code][2])
        self.code = code
        self.message = message or CODES[code][2]
        self.tip = tip
        self.extra = extra

    @property
    def http_status(self) -> int:
        return CODES[self.code][0]

    @property
    def ws_close(self) -> int:
        return CODES[self.code][1]

    def body(self) -> dict:
        e = {"code": self.code, "message": self.message}
        if self.tip:
            e["tip"] = self.tip
        e.update(self.extra)
        return {"error": e}
