"""Fine-tune the watermark SegFormer on synthetic data in this deployment's
watermark styles (see wm_dataset.py for the style generators).

- Encoder frozen (retains pretrained knowledge; CPU-feasible, ~1-2h).
- Decoder + head trained with Dice+BCE.
- Live validation every N steps against the REAL files in test_images/ plus
  clean photos (false-positive guard). Best checkpoint chosen by combined score.

Usage (from the ai-watermark-remover directory):
  1. Put ~100+ diverse background photos (no watermarks) in scripts/train_bg/
  2. Put the real watermarked files in test_images/ (zoner.jpg,
     christopher_campbell.jpg, proof.jpg — or adjust `real` below)
  3. python -m scripts.finetune_wm
  4. Copy the produced scripts/wm_finetuned.pth to
     ai/weights/watermark_seg_finetuned.pth — the detector automatically
     prefers that file when present.
"""
import os
import sys
import time

APP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRATCH = os.path.join(APP, "scripts")
sys.path.insert(0, SCRATCH)
sys.path.insert(0, APP)

import cv2
import numpy as np
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
from torch.utils.data import DataLoader

from wm_dataset import WatermarkSynthDataset

CKPT_IN = os.path.join(APP, "ai", "weights", "watermark_seg_mit_b5.pth")
CKPT_OUT = os.path.join(SCRATCH, "wm_finetuned.pth")

DEVICE = "cpu"
SIZE = 384
BATCH = 4
STEPS = 500
VAL_EVERY = 50
LR = 2e-4


class WatermarkModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = smp.create_model("Unet", encoder_name="mit_b5", in_channels=3,
                                      classes=1, encoder_weights=None)
        p = smp.encoders.get_preprocessing_params("mit_b5")
        self.register_buffer("std", torch.tensor(p["std"]).view(1, 3, 1, 1))
        self.register_buffer("mean", torch.tensor(p["mean"]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def infer_prob(model, bgr, max_dim=768):
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, max_dim / max(h0, w0))
    w, h = int(round(w0 * scale)), int(round(h0 * scale))
    w32, h32 = ((w + 31) // 32) * 32, ((h + 31) // 32) * 32
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    canvas = np.zeros((h32, w32, 3), np.uint8)
    canvas[:h, :w] = cv2.resize(rgb, (w, h))
    t = torch.from_numpy(canvas).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    was_training = model.training
    model.eval()
    with torch.no_grad():
        prob = model(t).sigmoid()[0, 0].numpy()[:h, :w]
    if was_training:
        model.train()
    return cv2.resize(prob, (w0, h0))


def validate(model, real, cleans):
    """Combined score: reward signal on real watermarks, punish clean FPs."""
    m = {}
    zoner = real["zoner"]
    p = infer_prob(model, zoner)
    h, w = p.shape
    logo = p[int(h * 0.62):, int(w * 0.52):]          # Zoner logo region (bottom-right)
    m["zoner_logo"] = float(logo.mean())
    m["zoner_bg"] = float(p[: int(h * 0.5), : int(w * 0.5)].mean())

    p = infer_prob(model, real["campbell"])
    m["campbell_cov"] = float((p > 0.5).mean())

    p = infer_prob(model, real["proof"])
    m["proof_cov"] = float((p > 0.5).mean())

    fp = 0.0
    for c in cleans:
        p = infer_prob(model, c)
        fp = max(fp, float((p > 0.5).mean()))
    m["clean_fp_max"] = fp

    # Score: zoner logo signal + campbell coverage (capped) + proof retention,
    # heavily penalize clean false positives.
    score = (
        2.0 * m["zoner_logo"]
        + min(m["campbell_cov"], 0.30)
        + min(m["proof_cov"], 0.10)
        - 5.0 * max(0.0, m["clean_fp_max"] - 0.005)
        - 2.0 * m["zoner_bg"]
    )
    m["score"] = score
    return m


def main():
    torch.manual_seed(0)
    model = WatermarkModel()
    model.load_state_dict(torch.load(CKPT_IN, map_location="cpu"), strict=True)

    # Freeze encoder
    for p in model.model.encoder.parameters():
        p.requires_grad = False
    model.model.encoder.eval()
    model.model.decoder.train()
    model.model.segmentation_head.train()

    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M "
          f"(of {sum(p.numel() for p in model.parameters())/1e6:.1f}M)", flush=True)

    opt = torch.optim.Adam(params, lr=LR)
    dice = smp.losses.DiceLoss(smp.losses.BINARY_MODE, from_logits=True)
    bce = nn.BCEWithLogitsLoss()

    ds = WatermarkSynthDataset(os.path.join(SCRATCH, "train_bg", "*.jpg"),
                               size=SIZE, length=STEPS * BATCH)
    dl = DataLoader(ds, batch_size=BATCH, num_workers=0, shuffle=False)

    real = {
        "zoner": cv2.imread(os.path.join(APP, "test_images", "zoner.jpg")),
        "campbell": cv2.imread(os.path.join(APP, "test_images", "christopher_campbell.jpg")),
        "proof": cv2.imread(os.path.join(APP, "test_images", "proof.jpg")),
    }
    for k, v in real.items():
        assert v is not None, f"missing real file: {k}"
    clean_paths = sorted(__import__("glob").glob(os.path.join(SCRATCH, "train_bg", "*.jpg")))[:3]
    cleans = [cv2.imread(p) for p in clean_paths]

    m0 = validate(model, real, cleans)
    print(f"BASELINE  {m0}", flush=True)
    best = m0["score"]

    t0 = time.time()
    for step, (img, mask) in enumerate(dl, 1):
        logits = model(img)
        loss = dice(logits, mask) + 0.5 * bce(logits, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 10 == 0:
            rate = step / (time.time() - t0)
            print(f"step {step:4d}/{STEPS} loss={loss.item():.3f} "
                  f"({rate:.2f} it/s, eta {int((STEPS-step)/max(rate,1e-9)/60)}min)", flush=True)

        if step % VAL_EVERY == 0:
            m = validate(model, real, cleans)
            marker = ""
            if m["score"] > best:
                best = m["score"]
                torch.save(model.state_dict(), CKPT_OUT)
                marker = "  <-- saved BEST"
            print(f"VAL step {step}: zoner_logo={m['zoner_logo']:.3f} "
                  f"zoner_bg={m['zoner_bg']:.3f} campbell={m['campbell_cov']:.3f} "
                  f"proof={m['proof_cov']:.3f} cleanFP={m['clean_fp_max']:.4f} "
                  f"score={m['score']:.3f}{marker}", flush=True)

        if step >= STEPS:
            break

    print("DONE. best score:", best, flush=True)


if __name__ == "__main__":
    main()
