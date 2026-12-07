import argparse
import csv
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

DEFAULT_DATA = Path('/projectnb/cs541/materials/cpr_challenge/flow_pose_subset')
MODEL_ID = 'MemorySlices/Tartan-C-T-TSKH-spring540x960-M'


def frame_number(path):
    m = re.search(r'(\d+)$', path.stem)
    return int(m.group(1)) if m else None


def find_video_folders(subset_root):
    """Locate matching RGB chN/ and reference flow ofchN/ directories recursively."""
    flow_dirs = sorted({p.parent for p in subset_root.rglob('flow_x_*.jpg')})
    if not flow_dirs:
        raise FileNotFoundError(f'No flow_x_*.jpg found under {subset_root}')

    videos = []
    for flow_dir in flow_dirs:
        if not flow_dir.name.startswith('ofch'):
            raise ValueError(f'Unexpected reference flow directory: {flow_dir}')
        rgb_dir = flow_dir.parent / flow_dir.name[2:]  # ofch0 -> ch0
        if not rgb_dir.is_dir():
            raise FileNotFoundError(f'RGB directory missing for {flow_dir}: {rgb_dir}')
        videos.append((rgb_dir, flow_dir))
    return videos


def make_pairs(rgb_dir, flow_dir):
    rgb_files = sorted(
        (p for p in rgb_dir.iterdir()
         if p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png'}),
        key=lambda p: (frame_number(p) if frame_number(p) is not None else -1)
    )
    
    if len(rgb_files) < 2:
        raise ValueError(f'Not enough RGB frames in {rgb_dir}: {len(rgb_files)}')

    rgb_ids = [frame_number(p) for p in rgb_files]
    if any(k is None for k in rgb_ids) or len(set(rgb_ids)) != len(rgb_ids):
        raise ValueError(f'RGB frames must have unique numeric suffixes: {rgb_dir}')
    if any(b != a + 1 for a, b in zip(rgb_ids, rgb_ids[1:])):
        raise ValueError(f'RGB frames are not consecutive: {rgb_dir}; inspect missing frames')

    flow_x = sorted(flow_dir.glob('flow_x_*.jpg'))
    flow_y = sorted(flow_dir.glob('flow_y_*.jpg'))
    expected_count = len(rgb_files) - 1

    if len(flow_x) != expected_count or len(flow_y) != expected_count:
        raise ValueError(
            f'Count mismatch: {rgb_dir} has {len(rgb_files)} RGB frames, '
            f'{flow_dir} has {len(flow_x)} flow-x / {len(flow_y)} flow-y; '
            f'expected {expected_count} each'
        )

    # Match each pair of nearby frames with its reference flow.
    pairs = []
    for k in range(expected_count):
        x_p = flow_dir / f'flow_x_{k:05d}.jpg'
        y_p = flow_dir / f'flow_y_{k:05d}.jpg'
        if not x_p.is_file() or not y_p.is_file():
            raise FileNotFoundError(f'Missing reference flow for pair {k}: {x_p}, {y_p}')
        pairs.append((k, rgb_files[k], rgb_files[k + 1], x_p, y_p))
    return pairs


def read_rgb(path):
    a = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if a is None:
        raise IOError(f'Cannot read {path}')
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def reference_flow(x_path, y_path):
    chans = []
    for path in (x_path, y_path):
        a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise IOError(f'Cannot read {path}')
        # Convert pixel values to flow in pixels
        chans.append((a.astype(np.float32) - 127.5) / 127.5 * 20.0)
    return np.stack(chans, axis=-1)


def predict_flow(model, cfg, frame0, frame1, device):
    def tensor(frame):
        return torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1)[None].float().to(device)

    t0, t1 = tensor(frame0), tensor(frame1)
    height, width = frame0.shape[:2]
    scale = 2 ** cfg.scale
    if scale != 1:
        t0 = F.interpolate(t0, scale_factor=scale, mode='bilinear', align_corners=False)
        t1 = F.interpolate(t1, scale_factor=scale, mode='bilinear', align_corners=False)
    with torch.inference_mode():
        result = model(t0, t1, iters=cfg.iters, test_mode=True)
        flow = result['flow'][-1]
        # Restore image size and scale the flow values too.
        if flow.shape[-2:] != (height, width):
            scale_x = width / flow.shape[-1]
            scale_y = height / flow.shape[-2]
            flow = F.interpolate(flow, size=(height, width), mode='bilinear', align_corners=False)
            flow[:, 0] *= scale_x
            flow[:, 1] *= scale_y
    return flow[0].permute(1, 2, 0).cpu().numpy()


def photo_sum(a, b, flow):
    h, w = a.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = gx + flow[..., 0]
    my = gy + flow[..., 1]
    valid = (mx >= 0) & (mx <= w - 1) & (my >= 0) & (my <= h - 1)
    # Use flow to map the next frame back to first frame.
    warped = cv2.remap(b, mx, my, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    diff = np.abs(warped.astype(np.float32) - a.astype(np.float32)).mean(axis=2)
    return float(diff[valid].sum(dtype=np.float64)), int(valid.sum())


def measure(pred, ref, first, second):
    assert pred.shape == ref.shape == (*first.shape[:2], 2), (pred.shape, ref.shape, first.shape)
    # Clip predicted flow before comparing it with the reference.
    clipped = np.clip(pred, -20.0, 20.0)
    epe = np.linalg.norm(clipped - ref, axis=-1)
    pred_photo_sum, pred_valid = photo_sum(first, second, clipped)
    ref_photo_sum, ref_valid = photo_sum(first, second, ref)
    return {
        'epe_sum': float(epe.sum(dtype=np.float64)),
        'outliers': int(np.count_nonzero(epe > 3.0)),
        'pixels': int(epe.size),
        'pred_photo_sum': pred_photo_sum,
        'pred_valid': pred_valid,
        'ref_photo_sum': ref_photo_sum,
        'ref_valid': ref_valid,
    }


def aggregate(rows):
    # Add all pixel errors and counts.
    sums = {k: sum(r[k] for r in rows) for k in
            ['epe_sum', 'outliers', 'pixels', 'pred_photo_sum', 'pred_valid', 'ref_photo_sum', 'ref_valid']}
    return {
        'pairs': len(rows),
        'epe_px': sums['epe_sum'] / sums['pixels'],
        'outlier_rate_percent': 100 * sums['outliers'] / sums['pixels'],
        'sea_raft_photometric_mae_0_255': sums['pred_photo_sum'] / sums['pred_valid'],
        'tvl1_photometric_mae_0_255': sums['ref_photo_sum'] / sums['ref_valid'],
        'pixels': sums['pixels'],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--subset', type=Path, default=DEFAULT_DATA)
    p.add_argument('--sea-raft', type=Path, default=Path('SEA-RAFT'))
    p.add_argument('--out-dir', type=Path, default=Path('part2_results'))
    p.add_argument('--checkpoint', type=str, default=None,
                   help='Local .pth file; otherwise use pretrained HF model')
    p.add_argument('--model-id', default=MODEL_ID)
    p.add_argument('--limit-videos', type=int, default=0, help='0: all videos')
    p.add_argument('--max-pairs', type=int, default=0, help='0: all consecutive pairs per video')
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('Use an SCC GPU job: SEA-RAFT evaluation on CPU is impractically slow.')
    device = torch.device('cuda')
    repo = args.sea_raft.resolve()
    if not (repo / 'core' / 'raft.py').exists():
        raise FileNotFoundError(f'Clone SEA-RAFT into {repo}')
    sys.path.insert(0, str(repo))
    sys.path.insert(0, str(repo / 'core'))
    from config.parser import json_to_args
    from raft import RAFT
    from utils.utils import load_ckpt
    # Load model settings and trained weights.
    cfg = json_to_args(str(repo / 'config' / 'eval' / 'spring-M.json'))
    print('Loading SEA-RAFT...', flush=True)
    if args.checkpoint:
        model = RAFT(cfg)
        load_ckpt(model, args.checkpoint)
    else:
        model = RAFT.from_pretrained(args.model_id, args=cfg)
    model = model.to(device).eval()

    videos = find_video_folders(args.subset)
    if args.limit_videos > 0:
        videos = videos[:args.limit_videos]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # Predict flow and collect scores for each frame pair.
    for video_index, (rgb_dir, flow_dir) in enumerate(videos, 1):
        pairs = make_pairs(rgb_dir, flow_dir)
        if args.max_pairs > 0:
            indices = np.linspace(0, len(pairs) - 1,
                                  min(args.max_pairs, len(pairs)), dtype=int)
            pairs = [pairs[int(i)] for i in indices]
        video_id = str(rgb_dir.relative_to(args.subset))
        for frame_k, first_path, second_path, fx_path, fy_path in pairs:
            first = read_rgb(first_path)
            second = read_rgb(second_path)
            ref = reference_flow(fx_path, fy_path)
            if first.shape != second.shape or first.shape[:2] != ref.shape[:2]:
                raise ValueError(f'Shape mismatch in {rgb_dir} at pair {frame_k}')
            pred = predict_flow(model, cfg, first, second, device)
            result = measure(pred, ref, first, second)
            rows.append({'video': video_id, 'frame': frame_k, **result})
        print(f'[{video_index}/{len(videos)}] {video_id}: {len(pairs)} pairs done', flush=True)

    if not rows:
        raise RuntimeError('No frame pairs processed')

    # Save pair scores and final results.
    out_csv = args.out_dir / 'part2_per_pair.csv'
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = aggregate(rows)
    summary['videos_evaluated'] = len(videos)
    summary['model'] = args.model_id if not args.checkpoint else args.checkpoint
    summary['reference'] = 'TV-L1 JPEG flow, decode (pixel-127.5)/127.5*20'
    summary['sampling'] = f'max_pairs_per_video={args.max_pairs} (0 means all)'
    summary['photometric_method'] = ('Warp next frame to current frame; clip SEA-RAFT flow to +/-20; '
                                     'exclude out-of-bounds pixels separately for each flow')
    (args.out_dir / 'part2_summary.json').write_text(json.dumps(summary, indent=2))
    print('\nRESULTS\n' + json.dumps(summary, indent=2), flush=True)
    print('Saved:', out_csv, args.out_dir / 'part2_summary.json', flush=True)


if __name__ == '__main__':
    main()
