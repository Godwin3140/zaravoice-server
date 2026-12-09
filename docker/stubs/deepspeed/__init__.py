"""Inference-only stand-in for DeepSpeed (written for ZaraVoice; replaces the real package in the trainer image).

Resemble Enhance (MIT) imports DeepSpeed at module level, but only uses it to TRAIN its own models. We only run
its inference (`resemble_enhance.enhancer.inference.enhance`), so these names just need to exist. Anything that
would actually use DeepSpeed raises at once. (The real DeepSpeed 0.12 breaks with torch 2.5; 0.16 tries to
compile CUDA code at import.)
"""


def _unsupported(*a, **k):
    raise RuntimeError("DeepSpeed is not installed in the ZaraVoice image (inference only)")


init_distributed = initialize = _unsupported


class DeepSpeedConfig:
    def __init__(self, *a, **k):
        _unsupported()
