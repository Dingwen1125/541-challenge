#!/usr/bin/env python3
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


class Fusion(nn.Module):
    """Use pose to adjust RGB scores. Start with no change."""
    def __init__(self, pose_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(13 + pose_dim, 64), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(64, 13))

        # Start with the same scores as the RGB model.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, rgb_logits, pose_z):
        combined = torch.cat([rgb_logits / 5.0, pose_z], dim=1)
        return rgb_logits + self.net(combined)


def f1s(labels, logits):
    pred = (torch.sigmoid(logits).cpu().numpy() >= 0.5).astype(int)
    gt = labels.cpu().numpy().astype(int)
    per = f1_score(gt, pred, average=None, zero_division=0)
    return float(per.mean()), per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', type=Path, default=Path('part4_features.npz'))
    ap.add_argument('--out-dir', type=Path, default=Path('part4_results'))
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Load saved RGB scores, pose features, and labels.
    with np.load(args.features, allow_pickle=False) as a:
        rgb = np.asarray(a['rgb_logits'], dtype=np.float32)
        pose = np.asarray(a['pose_features'], dtype=np.float32)
        y = np.asarray(a['labels'], dtype=np.float32)
        splits = a['split'].astype(str)
        label_names = a['label_names'].astype(str)

    if (splits == 'train').sum() == 0 or (splits == 'val').sum() == 0:
        raise ValueError('Both train and val splits are required. Re-extract all videos without --limit-videos.')

    if not (len(rgb) == len(pose) == len(y) == len(splits)):
        raise ValueError('Mismatched array lengths')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train = splits == 'train'
    val = splits == 'val'

    # Scale pose features using the training set only.
    center = pose[train].mean(axis=0)
    scale = pose[train].std(axis=0)
    scale[scale < 1e-5] = 1.0
    pose = np.clip((pose - center) / scale, -5.0, 5.0)
    rt = torch.tensor(rgb[train], device=device)
    rv = torch.tensor(rgb[val], device=device)
    pt = torch.tensor(pose[train], device=device)
    pv = torch.tensor(pose[val], device=device)
    yt = torch.tensor(y[train], device=device)
    yv = torch.tensor(y[val], device=device)

    # Measure RGB alone before adding pose.
    baseline, baseline_per = f1s(yv, rv)
    print(f'Frozen RGB validation Macro-F1: {baseline:.6f}', flush=True)

    positives = yt.sum(0)
    negatives = len(yt) - positives
    pos_weight = negatives / positives.clamp(min=1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = Fusion(pt.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    best = {'f1': -1.0, 'epoch': -1, 'logits': None, 'state': None}
    rng = np.random.default_rng(args.seed)

    # Epoch 0 checks the model before training
    for epoch in range(args.epochs + 1):
        if epoch:
            model.train()
            for batch in np.array_split(rng.permutation(len(rt)), max(1, int(np.ceil(len(rt) / 32)))):
                pred = model(rt[batch], pt[batch])
                loss = criterion(pred, yt[batch])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        model.eval()
        with torch.no_grad():
            v_logits = model(rv, pv)
            score, _ = f1s(yv, v_logits)

        # Keep the model with the best validation.
        if score > best['f1']:
            best = {'f1': score, 'epoch': epoch,
                    'logits': v_logits.detach().clone(),
                    'state': {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
        if epoch % 10 == 0 or epoch == args.epochs:
            print(f'Epoch {epoch:3d}: val Macro-F1={score:.6f}; best={best["f1"]:.6f}', flush=True)

    # Save the model and compare F1.
    _, fused_per = f1s(yv, best['logits'])
    args.out_dir.mkdir(parents=True, exist_ok=True)

    torch.save({'model_state': best['state'], 'pose_mean': center,
                'pose_std': scale, 'epoch': best['epoch']}, args.out_dir / 'fusion_best.pt')
    
    result = {'split': 'GroupShuffleSplit(test_size=0.2,random_state=42,groups=take)',
              'train_videos': int(train.sum()), 'validation_videos': int(val.sum()),
              'RGB_macro_f1': baseline, 'RGB_pose_macro_f1': best['f1'],
              'best_fusion_epoch': best['epoch'],
              'note': 'Fusion tuned on validation Macro-F1; in-sample RGB train logits may overfit. Interpret cautiously.'}
    
    (args.out_dir / 'part4_summary.json').write_text(json.dumps(result, indent=2))
    with (args.out_dir / 'part4_per_error.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['error', 'rgb_f1', 'rgb_pose_f1', 'difference'])
        for name, a, b in zip(label_names, baseline_per, fused_per):
            writer.writerow([name, f'{a:.6f}', f'{b:.6f}', f'{b-a:+.6f}'])

    print(json.dumps(result, indent=2), flush=True)
    print('Saved results in', args.out_dir, flush=True)


if __name__ == '__main__':
    main()
