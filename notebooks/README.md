# GPU training notebooks

Two notebooks for training the watermark detection model on a free cloud GPU.
**Use the Colab one** — it's the corrected recipe.

| Notebook | Verdict |
|---|---|
| `watermark_training_colab.ipynb` | ✅ **Recommended.** Starts from the watermark base, trains on precise pixel masks (CLWD + synthetic), full model, saves to your Drive. |
| `watermark_training_kaggle.ipynb` | ⚠️ Kept for reference only. Produced a *worse* model — see "Why" below. |

## Why the Kaggle run made detection worse (and Colab fixes it)

The first attempt underperformed the laptop-CPU fine-tune for two concrete reasons, both fixed in the Colab notebook:

1. **It trained on bounding boxes, not masks.** The `visible-watermark-pita` dataset only has boxes, so the model learned to predict blobby rectangles instead of tracing watermark shapes. → Colab uses **CLWD**, which has precise pixel masks, plus the synthetic generator (also exact masks).
2. **It started from generic ImageNet weights** (because the base-weights host blocked Kaggle). Four epochs from scratch can't beat a model that was already watermark-trained. → Colab loads the **watermark base from your Google Drive** — no blocked download.

## Running the Colab notebook

**One-time setup (~5 min):**
1. Open [colab.research.google.com](https://colab.research.google.com) → **File → Upload notebook** → `watermark_training_colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU → Save.**
3. In Google Drive, make a folder **`watermark_training/`** and copy your base weights into it:
   `ai/weights/watermark_seg_mit_b5.pth` → `MyDrive/watermark_training/watermark_seg_mit_b5.pth`.
4. *(Optional, big quality boost)* Add the **CLWD** dataset — search **"CLWD dataset SLBR github"**, download it, unzip into Drive as
   `MyDrive/watermark_training/CLWD/train/Watermarked_image/*` and `.../Mask/*`. Skip it and it still trains on synthetic alone.
5. **Runtime → Run all.** A checkpoint saves to your Drive every epoch (survives disconnects — free Colab sessions can drop).

**When done:**
6. Download `watermark_training/watermark_seg_finetuned.pth` from Drive.
7. **Back up** the current `ai/weights/watermark_seg_finetuned.pth`, then replace it with the new one.
8. **Restart the app** (it caches the model at startup) and check: `python -m scripts.eval_detection`.
9. Worse than before? Restore your backup — nothing else changes.

## The honest ceiling

More data + more epochs = closer to the commercial tools, because it's the *same* architecture — they've just trained on far more. The biggest lever is **adding CLWD** (real pixel masks at scale) and, for your specific styles, more synthetic variety. No detector hits 100% — every commercial tool keeps a manual brush for the last few percent, exactly like this app does.
