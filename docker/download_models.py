"""Download the model weights into the image at build time (containers then start offline).

RVC v2 (lj1995/VoiceConversionWebUI, MIT): HuBERT/ContentVec content encoder, RMVPE pitch tracker, the 40 kHz
pretrained generator/discriminator (starting point of every quick voice). Pinned to a fixed revision.
Resemble Enhance (ResembleAI/resemble-enhance, MIT) for the trainer image: `python download_models.py restore`.
"""
import os
import shutil
import sys

from huggingface_hub import hf_hub_download, snapshot_download

RVC_DIR = os.environ.get("RVC_DIR", "/opt/rvc")
RVC_HF, RVC_REV = "lj1995/VoiceConversionWebUI", "e6d0c1a17da07c33557852f9dfa2bd44cc75737d"   # pinned (MIT)
RE_HF, RE_REV = "ResembleAI/resemble-enhance", "4e3510ce4a8391159f665903544c5150bee7b2cb"         # pinned (MIT)
RVC_FILES = ["hubert_base/config.json", "hubert_base/preprocessor_config.json", "hubert_base/pytorch_model.bin",
             "rmvpe.pt", "pretrained_v2/f0G40k.pth", "pretrained_v2/f0D40k.pth"]


def rvc():
    for f in RVC_FILES:
        p = hf_hub_download(RVC_HF, f, revision=RVC_REV)
        dst = os.path.join(RVC_DIR, "assets/rmvpe/rmvpe.pt" if f == "rmvpe.pt" else os.path.join("assets", f))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(p, dst)
    for d in ("assets/weights", "assets/indices"):
        os.makedirs(os.path.join(RVC_DIR, d), exist_ok=True)


def restore():
    snapshot_download(RE_HF, revision=RE_REV, local_dir="/models/resemble-enhance",
                      allow_patterns=["enhancer_stage2/*", "enhancer_stage2/**"])


if __name__ == "__main__":
    restore() if sys.argv[1:] == ["restore"] else rvc()
    print("weights downloaded")
