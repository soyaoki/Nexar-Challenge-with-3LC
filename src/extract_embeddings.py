#!/usr/bin/env python3
"""
Extract embeddings and predictions from training/validation data.
Replaces 3LC inference run. Outputs:
  - frame_data.csv       : frame metadata + predictions + losses
  - embeddings.npy       : raw 768-dim embeddings (one row per frame)

Prerequisites:
  1. Frames extracted by preprocess_videos.py into {FRAMES_DIR}/{video_id}/frame_*.jpg
  2. Model checkpoint downloaded from Kaggle (bestmodelnexarchallenge)
  3. train.csv from Kaggle competition data
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import cv2
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from model import NewCrashPredictor
from utils import MapFn

# --- CONFIG ---
CHECKPOINT_PATH = "checkpoints_newmodel/del025weight_61_acc_93.65_CP_81.80_CR_52.01_NCP_94.51_NCR_98.62.pt"
TRAIN_CSV       = "train.csv"
FRAMES_DIR      = "train_frames256"
OUTPUT_CSV      = "frame_data.csv"
OUTPUT_EMB      = "embeddings.npy"
SPLIT           = "val"   # "train" or "val" — val gives unbiased predictions
BATCH_SIZE      = 16
NUM_WORKERS     = 4


def get_video_fps(video_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return float(fps)


class FrameDataset(Dataset):
    """Mirrors create3LCTables frame enumeration without 3LC dependency."""

    def __init__(self, df, frames_dir):
        self.rows = []
        self.map_fn = MapFn(is_train=False)

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Building dataset"):
            video_id  = f"{int(row['id']):05d}"
            frames_path = Path(frames_dir) / video_id
            if not frames_path.exists():
                continue

            fps = get_video_fps(Path(frames_dir).parent / "train" / f"{video_id}.mp4")

            event_frame = None
            alert_frame = None
            if row.get("target", 0) == 1 and pd.notna(row.get("time_of_event")):
                event_frame = int(row["time_of_event"] * fps)
                alert_frame = int(row["time_of_alert"] * fps)

            frame_files = sorted(frames_path.glob("frame_*.jpg"))
            for frame_file in frame_files[63:]:
                frame_num = int(frame_file.stem.split("_")[1])
                if event_frame is not None and frame_num > event_frame:
                    break

                event_occurs = False
                time_to_alert = 0.0
                time_to_event = 0.0
                if event_frame is not None:
                    event_occurs  = frame_num >= alert_frame
                    time_to_alert = (alert_frame - frame_num) / fps
                    time_to_event = (event_frame - frame_num) / fps

                self.rows.append({
                    "video_id":     video_id,
                    "frame":        str(frame_file.resolve()),
                    "frame_number": frame_num,
                    "fps":          fps,
                    "event_occurs": event_occurs,
                    "time_to_alert": time_to_alert,
                    "time_to_event": time_to_event,
                    "has_event":    event_frame is not None,
                    "weight":       1.0,
                })

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        frames, label = self.map_fn(self.rows[idx])
        return frames, label, idx  # return idx so we can match embeddings to metadata


def extract_embeddings(model, loader, device):
    model.eval()
    all_embeddings = []
    all_probs      = []
    all_losses     = []
    all_indices    = []
    criterion      = nn.BCEWithLogitsLoss(reduction="none")

    with torch.no_grad():
        for frames, labels, indices in tqdm(loader, desc="Extracting embeddings"):
            frames = frames.to(device)
            labels = labels.to(device)

            logits, embeddings = model(frames, return_embeddings=True)
            logits = logits.squeeze(1)

            losses = criterion(logits, labels).cpu().numpy()
            probs  = torch.sigmoid(logits).cpu().numpy()

            all_embeddings.extend(embeddings.cpu().numpy())
            all_probs.extend(probs)
            all_losses.extend(losses)
            all_indices.extend(indices.numpy())

    order = np.argsort(all_indices)
    return (
        np.array(all_embeddings)[order],
        np.array(all_probs)[order],
        np.array(all_losses)[order],
    )


def main():
    # ── Load competition metadata ──────────────────────────────────────────
    df = pd.read_csv(TRAIN_CSV)
    all_ids = [f"{int(x):05d}" for x in df["id"]]

    # Same split as author (random_state=42, 2% val)
    train_ids, val_ids = train_test_split(all_ids, test_size=0.02, random_state=42)
    target_ids = val_ids if SPLIT == "val" else train_ids
    df = df[df["id"].apply(lambda x: f"{int(x):05d}").isin(target_ids)]

    print(f"Processing {SPLIT} split: {len(df)} videos")

    # ── Build dataset ──────────────────────────────────────────────────────
    dataset = FrameDataset(df, FRAMES_DIR)
    print(f"Total frames: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # ── Load model ─────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = NewCrashPredictor()
    ckpt  = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)

    # ── Extract ────────────────────────────────────────────────────────────
    embeddings, probs, losses = extract_embeddings(model, loader, device)

    # ── Save ───────────────────────────────────────────────────────────────
    metadata_df = pd.DataFrame(dataset.rows)
    metadata_df["event_prob"] = probs
    metadata_df["loss"]       = losses
    metadata_df.to_csv(OUTPUT_CSV, index=False)
    np.save(OUTPUT_EMB, embeddings)

    print(f"Saved {len(metadata_df)} frames → {OUTPUT_CSV}")
    print(f"Saved embeddings {embeddings.shape} → {OUTPUT_EMB}")


if __name__ == "__main__":
    main()
