import argparse
import csv
import json
import os
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

DEFAULT_SUBSET = Path('/projectnb/cs541/materials/cpr_challenge/flow_pose_subset')
HERE = Path(__file__).resolve().parent

# Set the config folder before loading Ultralytics.
os.environ.setdefault('YOLO_CONFIG_DIR', str(HERE / '.ultralytics'))
from ultralytics import YOLO


# Pick evenly spaced frames
def sampled_indices(total, max_frames):
    if max_frames <= 0 or max_frames >= total:
        return list(range(total))
    return sorted(set(np.linspace(0, total - 1, max_frames, dtype=int).tolist()))


# Calculate Mean Keypoint Error for one frame.
def evaluate_one(reference_xy, reference_conf, prediction_xy, prediction_conf, ref_threshold, pred_threshold):
    ref_valid = (
        np.isfinite(reference_xy).all(axis=1)
        & np.isfinite(reference_conf)
        & (reference_conf >= ref_threshold)
        & (reference_xy[:, 0] >= 0)
        & (reference_xy[:, 1] >= 0)
    )
    n_ref = int(ref_valid.sum())
    if n_ref == 0 or prediction_xy is None:
        return dict(valid_ref=n_ref, detected=0, error_sum=0.0, compared=0)

    pred_valid = (
        np.isfinite(prediction_xy).all(axis=1)
        & np.isfinite(prediction_conf)
        & (prediction_conf >= pred_threshold)
        & (prediction_xy[:, 0] > 0)
        & (prediction_xy[:, 1] > 0)
    )

    jointly_valid = ref_valid & pred_valid
    n = int(jointly_valid.sum())
    dist = np.linalg.norm(prediction_xy[jointly_valid] - reference_xy[jointly_valid], axis=1)
    return dict(valid_ref=n_ref, detected=int(pred_valid.sum()),
                error_sum=float(dist.sum(dtype=np.float64)), compared=n)


def main():
    # Set paths, model, score limits, and frame limits.
    parser = argparse.ArgumentParser()
    parser.add_argument('--subset', type=Path, default=DEFAULT_SUBSET)
    parser.add_argument('--out-dir', type=Path, default=HERE / 'part3_results')
    parser.add_argument('--model', default='yolo11s-pose.pt')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--ref-conf', type=float, default=0.3)
    parser.add_argument('--pred-conf', type=float, default=0.3)
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Number of uniformly sampled frames per video; 0 means all')
    parser.add_argument('--limit-videos', type=int, default=0,
                        help='0 means all videos')
    parser.add_argument('--save-examples', type=int, default=4,
                        help='Save at most N skeleton comparison pictures')
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('Part 3 is configured for an SCC CUDA GPU batch job')


    # Load AlphaPose points 
    pkl_path = args.subset / 'keypoints.pkl'
    with pkl_path.open('rb') as f:
        annotations = pickle.load(f)
    if args.limit_videos > 0:
        annotations = annotations[:args.limit_videos]


    model_path = Path(args.model)
    if not model_path.is_absolute() and model_path.parent == Path('.'):
        model_path = HERE / model_path
    # Load the trained model
    model = YOLO(str(model_path))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    examples_dir = args.out_dir / 'visualizations'
    examples_saved = 0
    rows = []
    videos_completed = 0
    frames_detected = 0
    frame_count = 0

    for vi, item in enumerate(annotations, 1):
        relative = Path(item['frame_dir'])
        folder = args.subset / relative
        files = sorted(folder.glob('*.jpg'))
        total_frames = int(item['total_frames'])
        # Use the first person and 17 COCO points. Divide XY by 4 for 960x540 images.
        ref_xy = np.asarray(item['keypoint'])[0, :, :17, :].astype(np.float32) / 4.0
        ref_scores = np.asarray(item['keypoint_score'])[0, :, :17].astype(np.float32)

        # Check if images, points, and scores have the same frame count.
        if len(files) != total_frames or len(ref_xy) != total_frames or len(ref_scores) != total_frames:
            raise ValueError(f'Length mismatch at {folder}: 'f'JPG={len(files)}, reference={len(ref_xy)}, scores={len(ref_scores)}, expected={total_frames}')
        
        # Check frame numbers start at 1 and have no gaps.
        ids = [int(path.stem) if path.stem.isdigit() else None for path in files]
        if ids != list(range(1, total_frames + 1)):
            raise ValueError(f'Unexpected RGB file sequence: {folder} (expected 00000001.jpg onward)')
        
        indices = sampled_indices(total_frames, args.max_frames)

        for fi in indices:
            image = cv2.imread(str(files[fi]), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f'Could not read {files[fi]}')
            if image.shape[:2] != (540, 960):
                raise ValueError(f'Unexpected image size: {image.shape}, file={files[fi]}')
            
            # Run pose detection on image
            result = model.predict(image, imgsz=args.imgsz, device=0, verbose=False)[0]
            predicted_xy, predicted_conf = None, None
            n_people = 0
            if result.keypoints is not None:
                pts = result.keypoints.xy.cpu().numpy()
                n_people = len(pts)
                if n_people:
                    # Choose the person with the highest score.
                    idx = 0
                    if result.boxes is not None and len(result.boxes) == n_people:
                        idx = int(result.boxes.conf.argmax().item())
                    predicted_xy = pts[idx]
                    confidences = result.keypoints.conf
                    predicted_conf = (confidences[idx].cpu().numpy()
                                      if confidences is not None else np.ones(17, dtype=np.float32))
            # Save scores for this frame.
            score = evaluate_one(ref_xy[fi], ref_scores[fi], predicted_xy, predicted_conf,
                                 args.ref_conf, args.pred_conf)
            rows.append(dict(video=str(relative), frame_index=fi, rgb_file=files[fi].name,
                             people_detected=n_people, **score))
            frame_count += 1
        
            if n_people:
                frames_detected += 1
            # Save example images: green reference points and red YOLO points.
            if examples_saved < args.save_examples and predicted_xy is not None:
                examples_dir.mkdir(exist_ok=True)
                vis = image.copy()
                valid_ref = ref_scores[fi] >= args.ref_conf
                for x, y in ref_xy[fi][valid_ref]:
                    if np.isfinite(x) and np.isfinite(y):
                        cv2.circle(vis, (int(x), int(y)), 4, (0, 255, 0), -1)
                for x, y in predicted_xy:
                    if np.isfinite(x) and np.isfinite(y) and x > 0 and y > 0:
                        cv2.circle(vis, (int(x), int(y)), 3, (0, 0, 255), -1)
                cv2.putText(vis, 'AlphaPose: green | YOLO: red', (15, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                cv2.imwrite(str(examples_dir / f'example_{examples_saved+1:02d}.jpg'), vis)
                examples_saved += 1
        videos_completed += 1
        print(f'[{vi}/{len(annotations)}] {relative}: {len(indices)} frames done', flush=True)

    if not rows:
        raise RuntimeError('No frames evaluated')
    # Save results for each frame.
    output_csv = args.out_dir / 'part3_per_frame.csv'
    with output_csv.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Aggregate keypoint errors and counts across all frames
    total_ref = sum(r['valid_ref'] for r in rows)
    total_compared = sum(r['compared'] for r in rows)
    total_err = sum(r['error_sum'] for r in rows)

    summary = {
        'model': args.model,
        'reference': 'AlphaPose from keypoints.pkl (first 17 COCO keypoints, XY / 4)',
        'videos_evaluated': videos_completed,
        'frames_evaluated': frame_count,
        'frames_with_person_detection': frames_detected,
        'person_detection_rate_percent': 100 * frames_detected / frame_count,
        'reference_keypoints_valid': total_ref,
        'keypoints_compared': total_compared,
        'keypoint_coverage_percent': (100 * total_compared / total_ref) if total_ref else None,
        'mean_keypoint_error_px': total_err / total_compared if total_compared else None,
        'reference_confidence_threshold': args.ref_conf,
        'prediction_confidence_threshold': args.pred_conf,
        'mean_error_definition': 'Mean Euclidean distance on reference- and prediction-valid keypoints only',
        'person_selection': 'highest-confidence YOLO person detection',
        'sampling': f'uniform max_frames_per_video={args.max_frames} (0 means all)',
    }

    # Save final scores and settings for the report.
    out = args.out_dir / 'part3_summary.json'
    out.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\nRESULTS\n' + json.dumps(summary, indent=2), flush=True)
    print('Saved:', output_csv, out, flush=True)


if __name__ == '__main__':
    main()