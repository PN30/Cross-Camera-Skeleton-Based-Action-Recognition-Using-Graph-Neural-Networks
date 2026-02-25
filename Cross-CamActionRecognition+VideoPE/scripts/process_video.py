"""
Video Action Recognition — Offline Processing
================================================

Takes an input video, runs MediaPipe pose estimation + 2s-AGCN action
recognition, and writes an output video with skeleton overlay and
predicted action label.

Unlike the real-time pipeline (which trades accuracy for speed), this
script does two passes for best results:
  Pass 1: Extract all skeletons from every frame with MediaPipe
  Pass 2: Run sliding-window action recognition on the full sequence,
           then render the annotated output video

Usage:
    python scripts/process_video.py --input path/to/video.mp4
    python scripts/process_video.py --input video.mp4 --output result.mp4
    python scripts/process_video.py --input video.mp4 --no-skeleton
"""

import os
import sys
import time
import argparse
import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.pose_estimation.mediapipe_extractor import MediaPipePoseExtractor
from src.normalization.cross_camera_norm import root_center, compute_bone_vectors
from src.data.graph import NTUGraph, NTU_BONES
from src.data.ntu_subset import SUBSET_NAMES
from src.models.agcn import TwoStreamAGCN

try:
    import cv2
except ImportError:
    raise ImportError("opencv-python is required: pip install opencv-python")


# NTU skeleton edges for drawing — grouped by body part for color coding
BODY_PARTS = {
    "torso":    [(0, 1), (1, 20), (20, 2), (2, 3)],
    "left_arm": [(20, 4), (4, 5), (5, 6), (6, 7)],
    "right_arm":[(20, 8), (8, 9), (9, 10), (10, 11)],
    "left_leg": [(0, 12), (12, 13), (13, 14), (14, 15)],
    "right_leg":[(0, 16), (16, 17), (17, 18), (18, 19)],
}

PART_COLORS = {
    "torso":     (0, 255, 200),   # cyan-green
    "left_arm":  (255, 180, 0),   # orange
    "right_arm": (0, 180, 255),   # sky blue
    "left_leg":  (180, 0, 255),   # purple
    "right_leg": (0, 255, 100),   # green
}

ALL_EDGES = []
for edges in BODY_PARTS.values():
    ALL_EDGES.extend(edges)


def load_model(model_path: str, device: torch.device):
    """Load the trained 2s-AGCN model."""
    graph = NTUGraph()
    model = TwoStreamAGCN(
        num_classes=10, A_joint=graph.A, A_bone=graph.A
    ).to(device)

    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


@torch.no_grad()
def infer_clip(model, clip: np.ndarray, device: torch.device) -> np.ndarray:
    """Run 2s-AGCN on a skeleton clip.

    Args:
        clip: (T, 25, 3) normalized skeleton sequence

    Returns:
        (10,) softmax probabilities
    """
    bone = compute_bone_vectors(clip, NTU_BONES)

    joint_t = torch.from_numpy(
        clip.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
    ).to(device)
    bone_t = torch.from_numpy(
        bone.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
    ).to(device)

    logits = model(joint_t, bone_t)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return probs


def extract_skeletons(video_path: str):
    """Pass 1: Extract world and pixel skeletons from every frame.

    Returns:
        world_skeletons: list of (25, 3) or None per frame
        pixel_skeletons: list of (25, 3) or None per frame
        fps: source video FPS
        frame_size: (width, height)
        total_frames: int
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[Pass 1] Extracting skeletons from {total} frames ({w}x{h} @ {fps:.0f} fps)")

    extractor = MediaPipePoseExtractor(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    world_skels = []
    pixel_skels = []
    count = 0
    detected = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        world_joints, pixel_joints = extractor.extract_both(frame)
        world_skels.append(world_joints)
        pixel_skels.append(pixel_joints)

        count += 1
        if world_joints is not None:
            detected += 1

        if count % 100 == 0:
            print(f"  {count}/{total} frames ({detected} detections)")

    cap.release()
    extractor.release()

    print(f"[Pass 1] Done — {detected}/{count} frames with pose detection "
          f"({detected / max(count, 1) * 100:.1f}%)")

    return world_skels, pixel_skels, fps, (w, h), count


def compute_predictions(world_skeletons, window_size=32, stride=4, ema_alpha=0.6):
    """Run sliding-window action recognition over the full skeleton sequence.

    Uses a smaller stride than real-time (4 vs 8) for smoother predictions,
    and forward-fills predictions to every frame.

    Returns:
        frame_predictions: list of (action_idx or None, confidence) per frame
        frame_probs: list of (10,) prob arrays per frame
    """
    n_frames = len(world_skeletons)
    num_classes = 10

    # Build the world skeleton array, filling None with zeros
    skeleton_seq = np.zeros((n_frames, 25, 3), dtype=np.float32)
    for i, skel in enumerate(world_skeletons):
        if skel is not None:
            skeleton_seq[i] = skel

    # Root-center the entire sequence (matches training normalization)
    skeleton_norm = root_center(skeleton_seq, root_joint=0)

    # We'll compute predictions at stride intervals, then interpolate
    ema_probs = np.ones(num_classes, dtype=np.float32) / num_classes
    initialized = False

    # Store per-inference results: (center_frame, probs)
    inference_results = []

    half_win = window_size // 2
    for start in range(0, n_frames, stride):
        end = start + window_size
        if end > n_frames:
            # Pad the end with the last frame
            clip = skeleton_norm[start:]
            pad_count = window_size - len(clip)
            if len(clip) == 0:
                break
            pad = np.tile(clip[-1:], (pad_count, 1, 1))
            clip = np.concatenate([clip, pad], axis=0)
        else:
            clip = skeleton_norm[start:end]

        center_frame = start + half_win
        inference_results.append((center_frame, clip))

    return inference_results, skeleton_norm


def draw_skeleton(frame, pixel_joints, thickness=None, radius=None):
    """Draw color-coded skeleton overlay on a frame."""
    if pixel_joints is None:
        return frame

    h, w = frame.shape[:2]
    if thickness is None:
        thickness = max(2, int(w / 400))
    if radius is None:
        radius = max(3, int(w / 250))

    overlay = frame.copy()

    # Draw bones by body part (color-coded)
    for part_name, edges in BODY_PARTS.items():
        color = PART_COLORS[part_name]
        for ja, jb in edges:
            pt1 = (int(pixel_joints[ja, 0]), int(pixel_joints[ja, 1]))
            pt2 = (int(pixel_joints[jb, 0]), int(pixel_joints[jb, 1]))
            # Skip if points are at origin (not detected)
            if pt1 == (0, 0) or pt2 == (0, 0):
                continue
            cv2.line(overlay, pt1, pt2, color, thickness, cv2.LINE_AA)

    # Draw joints
    for j in range(25):
        x, y = int(pixel_joints[j, 0]), int(pixel_joints[j, 1])
        if x == 0 and y == 0:
            continue
        cv2.circle(overlay, (x, y), radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay, (x, y), max(1, radius - 1), (0, 200, 255), 1, cv2.LINE_AA)

    return cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)


def draw_hud(frame, action_idx, confidence, frame_num, total_frames, fps):
    """Draw the action prediction HUD on a frame."""
    h, w = frame.shape[:2]
    scale = max(w / 640, 1.0)
    s = scale

    # Semi-transparent background panel
    pw, ph = int(520 * s), int(140 * s)
    panel = frame[10:10 + ph, 10:10 + pw].copy()
    dark = np.full_like(panel, (20, 20, 20), dtype=np.uint8)
    blended = cv2.addWeighted(panel, 0.3, dark, 0.7, 0)
    frame[10:10 + ph, 10:10 + pw] = blended
    cv2.rectangle(frame, (10, 10), (10 + pw, 10 + ph), (60, 60, 60), 1)

    if action_idx is not None:
        name = SUBSET_NAMES.get(action_idx, f"class_{action_idx}")
        # Color based on confidence
        if confidence > 0.7:
            color = (0, 255, 100)   # green — high confidence
        elif confidence > 0.4:
            color = (0, 200, 255)   # yellow — medium
        else:
            color = (80, 150, 255)  # orange — low

        cv2.putText(frame, name.upper(), (20, int(55 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3 * s, color, int(3 * s), cv2.LINE_AA)
        cv2.putText(frame, f"Confidence: {confidence * 100:.1f}%", (20, int(90 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65 * s, (180, 180, 180), int(2 * s))
    else:
        cv2.putText(frame, "Detecting...", (20, int(55 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (100, 100, 100), int(2 * s))

    # Progress bar at bottom
    bar_h = int(6 * s)
    bar_y = h - bar_h - 5
    progress = frame_num / max(total_frames, 1)
    cv2.rectangle(frame, (0, bar_y), (w, h), (30, 30, 30), -1)
    cv2.rectangle(frame, (0, bar_y), (int(w * progress), h), (0, 200, 255), -1)

    # Frame counter (bottom right)
    text = f"{frame_num}/{total_frames}"
    cv2.putText(frame, text, (w - int(180 * s), bar_y - int(8 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (150, 150, 150), 1)

    return frame


def process_video(
    input_path: str,
    output_path: str,
    model_path: str,
    device_str: str = "auto",
    window_size: int = 32,
    stride: int = 4,
    ema_alpha: float = 0.6,
    conf_threshold: float = 0.2,
    show_skeleton: bool = True,
    show_preview: bool = True,
):
    """Full video processing pipeline.

    Args:
        input_path: path to input video
        output_path: path to save output video
        model_path: path to trained model checkpoint
        device_str: 'auto', 'cuda', or 'cpu'
        window_size: sliding window size for action recognition
        stride: inference stride (lower = smoother, slower)
        ema_alpha: EMA smoothing factor (higher = more responsive)
        conf_threshold: minimum confidence to show prediction
        show_skeleton: draw skeleton overlay
        show_preview: show live preview window while processing
    """
    # Device
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    print(f"[Setup] Device: {device}")

    # Load model
    print(f"[Setup] Loading model from {model_path}")
    model = load_model(model_path, device)

    # =========================================================================
    # Pass 1: Extract all skeletons
    # =========================================================================
    world_skels, pixel_skels, fps, (w, h), total = extract_skeletons(input_path)

    if total == 0:
        print("[ERR] No frames found in video.")
        return

    # =========================================================================
    # Pass 2: Run action recognition on full sequence + render output
    # =========================================================================
    print(f"\n[Pass 2] Running action recognition and rendering output")
    print(f"  Window: {window_size}, Stride: {stride}, EMA: {ema_alpha}")

    # Build full skeleton array (zero-fill missing frames)
    skeleton_seq = np.zeros((total, 25, 3), dtype=np.float32)
    for i, skel in enumerate(world_skels):
        if skel is not None:
            skeleton_seq[i] = skel

    # Root-center (matches training normalization)
    skeleton_norm = root_center(skeleton_seq, root_joint=0)

    # Pre-compute all inference windows and their predictions
    # We run inference at every `stride` step, then EMA-smooth
    num_classes = 10
    ema_probs = np.ones(num_classes, dtype=np.float32) / num_classes
    ema_initialized = False

    # Map: frame_index -> (action, confidence, probs)
    # We'll fill this by running inference at stride intervals
    inference_at = {}  # frame_idx -> smoothed_probs

    half_win = window_size // 2
    for start in range(0, total, stride):
        end = start + window_size
        if end > total:
            clip = skeleton_norm[start:]
            pad_count = window_size - len(clip)
            if len(clip) == 0:
                break
            pad = np.tile(clip[-1:], (pad_count, 1, 1))
            clip = np.concatenate([clip, pad], axis=0)
        else:
            clip = skeleton_norm[start:end]

        probs = infer_clip(model, clip, device)

        # EMA smooth
        if not ema_initialized:
            ema_probs = probs.copy()
            ema_initialized = True
        else:
            ema_probs = ema_alpha * probs + (1 - ema_alpha) * ema_probs

        ema_probs_norm = ema_probs / (ema_probs.sum() + 1e-8)
        center = min(start + half_win, total - 1)
        inference_at[center] = ema_probs_norm.copy()

    # Interpolate predictions for every frame
    # Find the inference frame indices (sorted)
    inf_frames = sorted(inference_at.keys())
    frame_predictions = [None] * total  # (action_idx, conf) per frame

    for fi in range(total):
        # Find the closest inference result
        # Binary search for nearest inference frame <= fi
        best_probs = None
        for inf_f in inf_frames:
            if inf_f <= fi:
                best_probs = inference_at[inf_f]
            else:
                # Also consider the next one if closer
                if best_probs is None:
                    best_probs = inference_at[inf_f]
                break

        if best_probs is not None:
            pred = int(np.argmax(best_probs))
            conf = float(best_probs[pred])
            if conf >= conf_threshold:
                frame_predictions[fi] = (pred, conf)
            else:
                frame_predictions[fi] = (None, conf)
        else:
            frame_predictions[fi] = (None, 0.0)

    # Count predictions
    n_predicted = sum(1 for fp in frame_predictions if fp[0] is not None)
    print(f"  Predictions available for {n_predicted}/{total} frames")

    # =========================================================================
    # Render output video
    # =========================================================================
    # Use mp4v codec for broad compatibility
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        print(f"[ERR] Cannot create output video: {output_path}")
        return

    cap = cv2.VideoCapture(input_path)

    if show_preview:
        win_name = "Processing Video..."
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, min(w, 1280), min(h, 720))

    t_start = time.time()
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Draw skeleton
        if show_skeleton and pixel_skels[frame_idx] is not None:
            frame = draw_skeleton(frame, pixel_skels[frame_idx])

        # Draw HUD
        action_idx, conf = frame_predictions[frame_idx]
        frame = draw_hud(frame, action_idx, conf, frame_idx + 1, total, fps)

        writer.write(frame)

        if show_preview:
            cv2.imshow(win_name, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n[!] Preview closed — continuing to write output...")
                show_preview = False
                cv2.destroyAllWindows()

        frame_idx += 1
        if frame_idx % 200 == 0:
            elapsed = time.time() - t_start
            render_fps = frame_idx / max(elapsed, 0.01)
            print(f"  Rendered {frame_idx}/{total} frames ({render_fps:.0f} fps)")

    cap.release()
    writer.release()
    if show_preview:
        cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n[Done] Output saved to: {output_path}")
    print(f"  {total} frames, {elapsed:.1f}s render time, {file_size:.1f} MB")

    # Print action summary
    print("\n--- Action Summary ---")
    action_counts = {}
    for pred, conf in frame_predictions:
        if pred is not None:
            name = SUBSET_NAMES.get(pred, f"class_{pred}")
            action_counts[name] = action_counts.get(name, 0) + 1

    if action_counts:
        total_predicted = sum(action_counts.values())
        for name, count in sorted(action_counts.items(), key=lambda x: -x[1]):
            pct = count / total_predicted * 100
            sec = count / fps
            print(f"  {name:20s}: {sec:5.1f}s ({pct:.0f}%)")
    else:
        print("  No actions detected.")


def main():
    parser = argparse.ArgumentParser(
        description="Offline video action recognition with skeleton overlay"
    )
    parser.add_argument("--input", "-i", required=True,
                        help="Path to input video file")
    parser.add_argument("--output", "-o", default=None,
                        help="Path to output video (default: input_recognized.mp4)")
    parser.add_argument("--model", default="./output/models/best_model.pth",
                        help="Path to trained model checkpoint")
    parser.add_argument("--device", default="auto",
                        choices=["auto", "cuda", "cpu"])
    parser.add_argument("--window", type=int, default=32,
                        help="Sliding window size (default: 32)")
    parser.add_argument("--stride", type=int, default=4,
                        help="Inference stride — lower = smoother (default: 4)")
    parser.add_argument("--ema", type=float, default=0.6,
                        help="EMA smoothing alpha (default: 0.6)")
    parser.add_argument("--threshold", type=float, default=0.2,
                        help="Minimum confidence to display (default: 0.2)")
    parser.add_argument("--no-skeleton", action="store_true",
                        help="Don't draw skeleton overlay")
    parser.add_argument("--no-preview", action="store_true",
                        help="Don't show preview window during processing")

    args = parser.parse_args()

    # Default output path
    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_recognized.mp4"

    # Validate input
    if not os.path.exists(args.input):
        print(f"[ERR] Input video not found: {args.input}")
        sys.exit(1)

    process_video(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        device_str=args.device,
        window_size=args.window,
        stride=args.stride,
        ema_alpha=args.ema,
        conf_threshold=args.threshold,
        show_skeleton=not args.no_skeleton,
        show_preview=not args.no_preview,
    )


if __name__ == "__main__":
    main()
