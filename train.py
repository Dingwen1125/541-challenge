
import os
import sys
import argparse

import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score


# Import cpr_data.py
sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "starter")
)

from cpr_data import data_file, video_file, load_video
from model import CPRModel


# Settings for X3D-S
NUM_FRAMES = 13
FRAME_STRIDE = 6
IMAGE_SIZE = 182

BATCH_SIZE = 2
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4

CHECKPOINT = "best_x3d_s.pt"
HISTORY_CSV = "x3d_training_history.csv"
PER_ERROR_CSV = "x3d_best_per_error_f1.csv"
VAL_PRED_CSV = "x3d_best_validation_predictions.csv"


# Read CSV files
df = pd.read_csv(data_file("train.csv"))
sample = pd.read_csv(data_file("sample_submission.csv"))

label_cols = list(sample.columns[1:])

print("Total videos:", len(df))
print("Labels:", label_cols)


# Train / validation split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    splitter.split(df, groups=df["take"])
)

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)

print("Train videos:", len(train_df))
print("Validation videos:", len(val_df))




# Dataset
class CPRDataset(Dataset):

    def __init__(self, dataframe, label_cols=None, split="train"):
        self.df = dataframe
        self.label_cols = label_cols
        self.split = split

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        path = video_file(
            row["video_id"],
            self.split
        )

        frames = load_video(
            path,
            stride=FRAME_STRIDE,
            max_frames=NUM_FRAMES,
            size=(IMAGE_SIZE, IMAGE_SIZE)
        )

        frames = torch.as_tensor(
            np.asarray(frames).copy(),
            dtype=torch.float32
        )

        frames = frames.permute(0, 3, 1, 2)
        frames = frames / 255.0

        # X3D-S normalization
        mean = torch.tensor(
            [0.45, 0.45, 0.45],
            dtype=torch.float32
        ).view(1, 3, 1, 1)

        std = torch.tensor(
            [0.225, 0.225, 0.225],
            dtype=torch.float32
        ).view(1, 3, 1, 1)

        frames = (frames - mean) / std

        if len(frames) == 0:
            raise ValueError(f"No frames loaded: {path}")

        # Pad short videos
        if len(frames) < NUM_FRAMES:

            num_missing = NUM_FRAMES - len(frames)

            padding = frames[-1:].repeat(
                num_missing, 1, 1, 1
            )

            frames = torch.cat(
                [frames, padding],
                dim=0
            )

        # Training labels
        if self.label_cols is not None:

            labels = torch.tensor(
                row[self.label_cols].values.astype(np.float32)
            )

            return frames, labels

        return frames


# DataLoaders
train_dataset = CPRDataset(train_df, label_cols)
val_dataset = CPRDataset(val_df, label_cols)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=1,
    pin_memory=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=1,
    pin_memory=True
)


# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

model = CPRModel().to(device)


# Add weight to positive samples
positive_counts = (
    train_df[label_cols].sum(axis=0).values
)

negative_counts = len(train_df) - positive_counts

pos_weight = torch.tensor(
    negative_counts / np.maximum(positive_counts, 1),
    dtype=torch.float32,
    device=device
)

criterion = torch.nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)


# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# Validation
def evaluate(model, loader):

    model.eval()

    all_labels = []
    all_probs = []

    total_loss = 0.0

    with torch.no_grad():

        for videos, labels in loader:

            videos = videos.to(device)
            labels = labels.to(device)

            logits = model(videos)

            loss = criterion(logits, labels)
            total_loss += loss.item()

            probs = torch.sigmoid(logits)

            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)

    y_pred = (y_prob >= 0.5).astype(int)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    avg_loss = total_loss / len(loader)

    return avg_loss, macro_f1, y_true, y_prob, y_pred


# Train
best_f1 = -1.0
history = []

for epoch in range(NUM_EPOCHS):

    model.train()
    total_loss = 0.0

    for batch_idx, (videos, labels) in enumerate(train_loader):

        videos = videos.to(device)
        labels = labels.to(device)

        logits = model(videos)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if batch_idx % 50 == 0:

            print(
                f"Epoch {epoch + 1} "
                f"Batch {batch_idx}/{len(train_loader)} "
                f"Loss {loss.item():.4f}",
                flush=True
            )

    train_loss = total_loss / len(train_loader)

    val_loss, val_f1, y_true, y_prob, y_pred = evaluate(
        model,
        val_loader
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_macro_f1": val_f1,
    })
    pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)

    print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
    print(f"Train loss: {train_loss:.4f}")
    print(f"Val loss: {val_loss:.4f}")
    print(f"Val macro-F1: {val_f1:.4f}")

    # Save best model
    if val_f1 > best_f1:

        best_f1 = val_f1

        torch.save(
            model.state_dict(),
            CHECKPOINT
        )

        per_error_f1 = f1_score(
            y_true, y_pred, average=None, zero_division=0
        )
        positives = y_true.sum(axis=0).astype(int)
        true_positives = ((y_true == 1) & (y_pred == 1)).sum(axis=0)
        false_positives = ((y_true == 0) & (y_pred == 1)).sum(axis=0)
        false_negatives = ((y_true == 1) & (y_pred == 0)).sum(axis=0)
        per_error_df = pd.DataFrame({
            "error": label_cols,
            "f1": per_error_f1,
            "validation_positives": positives,
            "tp": true_positives,
            "fp": false_positives,
            "fn": false_negatives,
        })
        per_error_df.to_csv(PER_ERROR_CSV, index=False)

        val_predictions = pd.DataFrame({
            "video_id": val_df["video_id"].values
        })
        for j, label in enumerate(label_cols):
            val_predictions[f"true_{label}"] = y_true[:, j].astype(int)
            val_predictions[f"prob_{label}"] = y_prob[:, j]
            val_predictions[f"pred_{label}"] = y_pred[:, j]
        val_predictions.to_csv(VAL_PRED_CSV, index=False)

        print("Saved new best X3D-S model.", flush=True)
        print("Per-error F1 at best epoch:", flush=True)
        print(per_error_df.to_string(index=False), flush=True)
        print("Three lowest per-error F1 scores:", flush=True)
        print(per_error_df.nsmallest(3, "f1").to_string(index=False), flush=True)


print("\nBest validation macro-F1:", best_f1)


# Predict on test set
print("\nStart test prediction")

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True
    )
)

model.eval()

test_df = sample[["video_id"]].copy()

test_dataset = CPRDataset(
    test_df,
    label_cols=None,
    split="test"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=1,
    pin_memory=True
)


# Predict
all_preds = []

with torch.no_grad():

    for batch_idx, videos in enumerate(test_loader):

        videos = videos.to(device)

        logits = model(videos)
        probs = torch.sigmoid(logits)

        preds = (probs >= 0.5).int()

        all_preds.append(
            preds.cpu().numpy()
        )

        if batch_idx % 100 == 0:
            print(
                f"Test batch {batch_idx}/{len(test_loader)}",
                flush=True
            )


test_preds = np.concatenate(all_preds, axis=0)

submission = sample.copy()
submission[label_cols] = test_preds


# Save submission
parser = argparse.ArgumentParser()

parser.add_argument(
    "--out",
    default="submission_x3d_s.csv"
)

args = parser.parse_args()

submission.to_csv(
    args.out,
    index=False
)

print("\nSaved", args.out)
