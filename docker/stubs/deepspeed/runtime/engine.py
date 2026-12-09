import torch


class DeepSpeedEngine(torch.nn.Module):
    def __init__(self, *a, **k):
        from deepspeed import _unsupported
        _unsupported()
