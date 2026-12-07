from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from part2 import (
    DEFAULT_DATA, MODEL_ID, make_pairs, read_rgb, reference_flow,
    predict_flow, measure,
)

HERE = Path(__file__).resolve().parent
SUBSET = DEFAULT_DATA
SEA_RAFT_REPO = HERE / 'SEA-RAFT'
OUT_DIR = HERE / 'part2_results' / 'visualizations'

CASES = [
    ('successful', 'CPR_Dataset_S1/C13_S1/r04/ch1', 2),
    ('failure', 'SupC14_Dataset/SupC10/r00/ch1', 18),
]


def flow_to_bgr(flow):
    """Same HSV color scale for both methods: direction=hue, speed=brightness."""
    mag, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[..., 0] = np.uint8(np.mod(angle / 2.0, 180.0))
    hsv[..., 1] = 255
    hsv[..., 2] = np.uint8(np.clip(mag / 20.0, 0, 1) * 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def panel(image_bgr, heading):
    h, w = image_bgr.shape[:2]
    header = np.full((54, w, 3), (30, 30, 30), dtype=np.uint8)
    cv2.putText(header, heading, (18, 36), cv2.FONT_HERSHEY_SIMPLEX,
                0.83, (255, 255, 255), 2, cv2.LINE_AA)
    return np.concatenate([header, image_bgr], axis=0)


def make_visual(first_rgb, pred, ref, case_name, video, frame_index, metrics):
    pred = np.clip(pred, -20.0, 20.0)
    epe = np.linalg.norm(pred - ref, axis=-1)
    error_u8 = np.uint8(np.clip(epe / 5.0, 0, 1) * 255)
    error_bgr = cv2.applyColorMap(error_u8, cv2.COLORMAP_TURBO)

    first_bgr = cv2.cvtColor(first_rgb, cv2.COLOR_RGB2BGR)
    p1 = panel(first_bgr, 'First RGB frame')
    p2 = panel(flow_to_bgr(pred), 'SEA-RAFT predicted flow')
    p3 = panel(flow_to_bgr(ref), 'TV-L1 reference flow')
    p4 = panel(error_bgr, 'EPE error map: 0 to 5+ px')
    grid = np.vstack([np.hstack([p1, p2]), np.hstack([p3, p4])])
    mean_epe = metrics['epe_sum'] / metrics['pixels']
    rate = metrics['outliers'] / metrics['pixels'] * 100
    print(f'{case_name}: {video} pair={frame_index} EPE={mean_epe:.4f}px outliers={rate:.2f}%', flush=True)
    return grid


def main():
    if not torch.cuda.is_available():
        raise RuntimeError('Run in an SCC GPU job.')
    if not (SEA_RAFT_REPO / 'core' / 'raft.py').is_file():
        raise FileNotFoundError(f'SEA-RAFT repository not found: {SEA_RAFT_REPO}')
    sys.path.insert(0, str(SEA_RAFT_REPO))
    sys.path.insert(0, str(SEA_RAFT_REPO / 'core'))
    from config.parser import json_to_args
    from raft import RAFT

    cfg = json_to_args(str(SEA_RAFT_REPO / 'config' / 'eval' / 'spring-M.json'))
    device = torch.device('cuda')
    print('Loading pretrained SEA-RAFT...', flush=True)
    model = RAFT.from_pretrained(MODEL_ID, args=cfg).to(device).eval()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for case_name, relative_video, frame_index in CASES:
        rgb_dir = SUBSET / relative_video
        flow_dir = rgb_dir.parent / ('of' + rgb_dir.name)
        if not rgb_dir.is_dir() or not flow_dir.is_dir():
            raise FileNotFoundError(f'Missing RGB or flow folder: {rgb_dir} / {flow_dir}')
        pairs = make_pairs(rgb_dir, flow_dir)
        pair = next((pair for pair in pairs if pair[0] == frame_index), None)
        if pair is None:
            raise ValueError(f'Frame pair {frame_index} missing from {relative_video}')
        _, first_path, second_path, fx_path, fy_path = pair
        first, second = read_rgb(first_path), read_rgb(second_path)
        ref = reference_flow(fx_path, fy_path)
        pred = predict_flow(model, cfg, first, second, device)
        stats = measure(pred, ref, first, second)
        result = make_visual(first, pred, ref, case_name, relative_video, frame_index, stats)
        out = OUT_DIR / f'part2_{case_name}_pair{frame_index}.png'
        if not cv2.imwrite(str(out), result):
            raise IOError(f'Could not write {out}')
        print(f'Saved {out}', flush=True)

    print('Done. Two PNG files created.', flush=True)


if __name__ == '__main__':
    main()
