#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit

NUM_FRAMES = 13
FRAME_STRIDE = 6
IMAGE_SIZE = 182
KEYPOINT_IDS = np.array([5, 6, 7, 8, 9, 10, 11, 12], dtype=int)  # shoulders, elbows, wrists, hips


def pose_features(result, width, height):
    """Get scaled XY values and valid-point flags for 8 joints."""
    out = np.zeros((len(KEYPOINT_IDS), 3), dtype=np.float32)
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return out.ravel()

    # Use the person with the highest box score.
    person = int(result.boxes.conf.argmax().item())
    xy = result.keypoints.xy[person].cpu().numpy()
    conf = result.keypoints.conf

    if conf is None:
        score = np.ones(len(xy), dtype=np.float32)
    else:
        score = conf[person].cpu().numpy()

    valid = (score[KEYPOINT_IDS] >= 0.3) & (xy[KEYPOINT_IDS, 0] > 0) & (xy[KEYPOINT_IDS, 1] > 0)
    out[valid, 0] = xy[KEYPOINT_IDS[valid], 0] / float(width)
    out[valid, 1] = xy[KEYPOINT_IDS[valid], 1] / float(height)
    out[:, 2] = valid.astype(np.float32)
    return out.ravel()


def summarize_pose(per_frame):
    """Get mean position, spread, movement, and detection rate for each joint."""
    points = per_frame.reshape(-1, len(KEYPOINT_IDS), 3)
    valid = points[:, :, 2] > 0
    coords = points[:, :, :2]
    features = []
    for j in range(len(KEYPOINT_IDS)):
        p = coords[valid[:, j], j]

        if len(p):
            mean = p.mean(axis=0)
            std = p.std(axis=0)
        else:
            mean = np.zeros(2, dtype=np.float32)
            std = np.zeros(2, dtype=np.float32)

        motion_mask = valid[1:, j] & valid[:-1, j]
        distances = np.linalg.norm(coords[1:, j] - coords[:-1, j], axis=1)
        motion = float(distances[motion_mask].mean()) if motion_mask.any() else 0.0
        features.extend([*mean, *std, motion, float(valid[:, j].mean())])
    return np.asarray(features, dtype=np.float32) 


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', type=Path, default=Path('..'))
    parser.add_argument('--checkpoint', type=Path, default=None)
    parser.add_argument('--pose-weights', default='yolo11s-pose.pt')
    parser.add_argument('--output', type=Path, default=Path('part4_features.npz'))
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--limit-videos', type=int, default=0, help='Debug only; 0 means all videos')
    args = parser.parse_args()

    root = args.project_root.resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'starter'))
    from model import CPRModel
    from cpr_data import data_file, video_file, load_video
    from ultralytics import YOLO

    checkpoint = args.checkpoint or (root / 'best_x3d_s.pt')
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint}')
    if args.batch_size < 1:
        raise ValueError('--batch-size must be positive')

    df = pd.read_csv(data_file('train.csv'))
    sample = pd.read_csv(data_file('sample_submission.csv'))
    label_cols = list(sample.columns[1:])
    if len(label_cols) != 13:
        raise ValueError(f'Expected 13 labels; got {len(label_cols)}')

    # Use the same train/val split as Part 1.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    tr_idx, va_idx = next(splitter.split(df, groups=df['take']))
    split = np.full(len(df), 'train', dtype='<U5')
    split[va_idx] = 'val'

    if args.limit_videos:
        df = df.iloc[:args.limit_videos].copy()
        split = split[:args.limit_videos]

    if args.output.is_file():
        raise FileExistsError(f'Output exists: {args.output}. Move/remove it before extracting again.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}; videos: {len(df)}; checkpoint: {checkpoint}', flush=True)

    # Load the saved RGB model and the pose model. Neither is trained here.
    rgb_model = CPRModel().to(device)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    rgb_model.load_state_dict(state, strict=True)
    rgb_model.eval()
    pose_model = YOLO(args.pose_weights)

    mean = torch.tensor([.45, .45, .45]).view(1, 3, 1, 1)
    std = torch.tensor([.225, .225, .225]).view(1, 3, 1, 1)
    rgb_logits = []
    pose_feats = []
    ids = []
    labels = []
    for n, (_, row) in enumerate(df.iterrows(), 1):
        # Use Part 1 frames. Keep full-size images for pose.
        frames = load_video(video_file(row['video_id'], 'train'),
                            stride=FRAME_STRIDE, max_frames=NUM_FRAMES, size=None)
        t = len(frames)
        # Resize RGB frames in the same way as Part 1.
        small = np.stack([cv2.resize(f, (IMAGE_SIZE, IMAGE_SIZE),
                                     interpolation=cv2.INTER_AREA) for f in frames])
        
        x = torch.from_numpy(small.copy()).float().permute(0, 3, 1, 2) / 255.0
        x = (x - mean) / std

        if t < NUM_FRAMES:
            x = torch.cat([x, x[-1:].repeat(NUM_FRAMES - t, 1, 1, 1)], dim=0)
        with torch.inference_mode():
            # The model changes [B,T,C,H,W] to [B,C,T,H,W].
            logit = rgb_model(x.unsqueeze(0).to(device)).cpu().numpy().reshape(-1)

        # Run pose on the same frames, without repeated padding frames.
        results = pose_model.predict(source=[cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames],
                                     imgsz=640, conf=0.25, device=0 if device.type == 'cuda' else 'cpu',
                                     verbose=False, stream=False, batch=args.batch_size)
        h, w = frames.shape[1:3]
        per_frame = np.stack([pose_features(r, w, h) for r in results])

        # Save RGB scores and pose features for this video.
        rgb_logits.append(logit)
        pose_feats.append(summarize_pose(per_frame))
        ids.append(str(row['video_id']))
        labels.append(row[label_cols].to_numpy(dtype=np.float32))
        if n % 20 == 0 or n == len(df):
            print(f'[{n}/{len(df)}] extracted', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    
    # Save features once so fusion training does not need to read videos again.
    np.savez_compressed(args.output, ids=np.array(ids), split=split,
                        labels=np.stack(labels), rgb_logits=np.stack(rgb_logits),
                        pose_features=np.stack(pose_feats),
                        label_names=np.array(label_cols))
    print(f'Saved {args.output}. train={(split == "train").sum()} val={(split == "val").sum()}', flush=True)


if __name__ == '__main__':
    main()
