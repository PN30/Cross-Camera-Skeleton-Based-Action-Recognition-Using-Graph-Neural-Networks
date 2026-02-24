"""
Real-Time Cross-Camera Action Recognition Pipeline
====================================================

Full inference pipeline that connects:
    Webcam/Video → MediaPipe Pose → NTU Mapping → Normalization
    → Sliding Window → 2s-AGCN → EMA Smoothing → Stable Prediction

Supports:
    - Live webcam feed
    - Pre-recorded video files
    - CPU and CUDA inference
    - On-screen skeleton overlay with prediction HUD

Architecture:
    ┌─────────────┐    ┌──────────────┐    ┌───────────────┐
    │  Video Input │───▶│  MediaPipe   │───▶│  NTU Mapping  │
    │  (cv2)       │    │  Pose        │    │  (33→25 joints)│
    └─────────────┘    └──────────────┘    └───────────────┘
                                                    │
                                                    ▼
    ┌─────────────┐    ┌──────────────┐    ┌───────────────┐
    │  Stabilized  │◀──│  EMA + Gate  │◀──│   2s-AGCN     │
    │  Output      │    │  Smoother    │    │   (10-class)  │
    └─────────────┘    └──────────────┘    └───────────────┘
                                                    ▲
                                                    │
                                           ┌───────────────┐
                                           │ Cross-Camera   │
                                           │ Normalization  │
                                           │ + Sliding Win  │
                                           └───────────────┘

Usage:
    From command line:
        python -m src.pipeline.realtime_pipeline --source 0          # webcam
        python -m src.pipeline.realtime_pipeline --source video.mp4  # file

    From code:
        pipeline = RealtimePipeline("output/models/best_model.pth")
        pipeline.run(source=0)
"""

import os
import sys
import time
import argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))

from src.pose_estimation.mediapipe_extractor import MediaPipePoseExtractor
from src.normalization.cross_camera_norm import (
    root_center,
    compute_bone_vectors,
)
from src.temporal.prediction_smoother import ActionStabilizer
from src.data.graph import NTUGraph, NTU_BONES
from src.data.ntu_subset import SUBSET_NAMES
from src.models.agcn import TwoStreamAGCN

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# NTU skeleton edges for visualization
VIS_EDGES = [
    (0, 1), (1, 20), (20, 2), (2, 3),           # torso
    (20, 4), (4, 5), (5, 6), (6, 7),             # left arm
    (20, 8), (8, 9), (9, 10), (10, 11),          # right arm
    (0, 12), (12, 13), (13, 14), (14, 15),       # left leg
    (0, 16), (16, 17), (17, 18), (18, 19),       # right leg
]


class RealtimePipeline:
    """End-to-end real-time skeleton action recognition.

    Args:
        model_path:  path to trained 10-class checkpoint
        device:      'cuda' or 'cpu'
        window_size: sliding window length (frames)
        stride:      inference every N frames
        ema_alpha:   EMA smoothing factor
        conf_threshold: minimum confidence for display
    """

    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        window_size: int = 32,
        stride: int = 8,
        ema_alpha: float = 0.5,
        conf_threshold: float = 0.25,
    ):
        if not _HAS_CV2:
            raise ImportError("opencv-python required: pip install opencv-python")

        # Device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Model
        self.model = self._load_model(model_path)
        self.model.eval()

        # Pose extractor
        self.pose_extractor = MediaPipePoseExtractor(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Temporal stabilizer
        self.stabilizer = ActionStabilizer(
            num_classes=10,
            window_size=window_size,
            stride=stride,
            ema_alpha=ema_alpha,
            conf_threshold=conf_threshold,
        )

        self.window_size = window_size

        print(f"[Pipeline] Device: {self.device}")
        print(f"[Pipeline] Window: {window_size} frames, stride: {stride}")
        print(f"[Pipeline] Ready.")

    def _load_model(self, path: str) -> TwoStreamAGCN:
        graph = NTUGraph()
        model = TwoStreamAGCN(
            num_classes=10, A_joint=graph.A, A_bone=graph.A
        ).to(self.device)

        ckpt = torch.load(path, map_location=self.device)
        sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
        model.load_state_dict(sd, strict=False)
        print(f"[Pipeline] Model loaded from {path}")
        return model

    @torch.no_grad()
    def _infer(self, clip: np.ndarray) -> np.ndarray:
        """Run 2s-AGCN on a skeleton clip.

        Args:
            clip: (T, 25, 3) normalized skeleton

        Returns:
            (10,) softmax probability vector
        """
        # Bone computation
        bone = compute_bone_vectors(clip, NTU_BONES)

        # To tensors: (1, 3, T, 25)
        joint_t = torch.from_numpy(
            clip.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        ).to(self.device)
        bone_t = torch.from_numpy(
            bone.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        ).to(self.device)

        logits = self.model(joint_t, bone_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        return probs

    def _draw_skeleton(self, frame, pixel_joints):
        """Draw NTU skeleton overlay on video frame."""
        if pixel_joints is None:
            return frame

        h, w = frame.shape[:2]
        thickness = max(2, int(w / 320))  # scale with resolution
        radius = max(4, int(w / 200))
        overlay = frame.copy()

        # Draw bones
        for ja, jb in VIS_EDGES:
            pt1 = (int(pixel_joints[ja, 0]), int(pixel_joints[ja, 1]))
            pt2 = (int(pixel_joints[jb, 0]), int(pixel_joints[jb, 1]))
            cv2.line(overlay, pt1, pt2, (0, 255, 200), thickness, cv2.LINE_AA)

        # Draw joints
        for j in range(25):
            pt = (int(pixel_joints[j, 0]), int(pixel_joints[j, 1]))
            cv2.circle(overlay, pt, radius, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(overlay, pt, radius, (0, 200, 255), 1, cv2.LINE_AA)

        return cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    def _draw_hud(self, frame, action, conf, fps, fill):
        """Draw prediction HUD overlay (scales with resolution)."""
        h, w = frame.shape[:2]
        scale = max(w / 640, 1.0)  # scale HUD for high-res / fullscreen
        s = scale

        # Background panel
        pw, ph = int(520 * s), int(190 * s)
        cv2.rectangle(frame, (10, 10), (10 + pw, 10 + ph), (20, 20, 20), -1)
        cv2.rectangle(frame, (10, 10), (10 + pw, 10 + ph), (60, 60, 60), 1)

        # Action label
        if action is not None:
            name = SUBSET_NAMES.get(action, f"class_{action}")
            color = (0, 255, 100) if conf > 0.7 else (0, 200, 255)
            cv2.putText(frame, name.upper(), (20, int(60 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.4 * s, color, int(3 * s), cv2.LINE_AA)
            cv2.putText(frame, f"{conf * 100:.0f}%", (20, int(100 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * s, (180, 180, 180), int(2 * s))
        else:
            cv2.putText(frame, "Detecting...", (20, int(60 * s)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0 * s, (100, 100, 100), int(2 * s))

        # Stats
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, int(140 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (150, 150, 150), 1)
        cv2.putText(frame, f"Buffer: {fill * 100:.0f}%", (int(200 * s), int(140 * s)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, (150, 150, 150), 1)

        # Buffer fill bar
        bar_w = int(480 * s)
        bar_y = int(160 * s)
        cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + int(14 * s)), (40, 40, 40), -1)
        cv2.rectangle(frame, (20, bar_y), (20 + int(bar_w * fill), bar_y + int(14 * s)),
                      (0, 200, 255), -1)

        return frame

    def run(self, source=0, show_skeleton: bool = True, max_frames: int = 0):
        """Run the real-time pipeline.

        Args:
            source: webcam index (0) or video file path
            show_skeleton: overlay skeleton on video
            max_frames: stop after N frames (0=infinite)
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"[ERR] Cannot open video source: {source}")
            return

        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30

        print(f"\n[Pipeline] Running on: {source}")
        print(f"[Pipeline] Source FPS: {src_fps:.0f}")
        print("[Pipeline] Press 'q' to quit\n")

        # Fullscreen window
        win_name = "Cross-Camera Action Recognition"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        frame_count = 0
        t_start = time.time()

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if max_frames > 0 and frame_count > max_frames:
                    break

                # --- Pose extraction (single MediaPipe call per frame) ---
                world_joints, pixel_joints = self.pose_extractor.extract_both(frame)

                if world_joints is not None:
                    self.stabilizer.push_frame(world_joints)
                else:
                    # Zero frame if no detection
                    self.stabilizer.push_frame(np.zeros((25, 3), dtype=np.float32))

                # --- Inference when ready ---
                if self.stabilizer.needs_inference():
                    clip = self.stabilizer.get_clip()   # (T, 25, 3) raw

                    # Normalize (root-centering only — matches training)
                    clip_norm = root_center(clip, root_joint=0)

                    # Predict
                    probs = self._infer(clip_norm)
                    self.stabilizer.update_prediction(probs)

                # --- Display ---
                action, conf = self.stabilizer.get_prediction()
                fps = frame_count / max(time.time() - t_start, 0.01)
                fill = self.stabilizer.buffer.fill_level

                if show_skeleton and pixel_joints is not None:
                    frame = self._draw_skeleton(frame, pixel_joints)

                frame = self._draw_hud(frame, action, conf, fps, fill)

                cv2.imshow(win_name, frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

        except KeyboardInterrupt:
            pass
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.pose_extractor.release()

        elapsed = time.time() - t_start
        print(f"\n[Pipeline] Processed {frame_count} frames in {elapsed:.1f}s "
              f"({frame_count / max(elapsed, 0.01):.1f} fps)")


def main():
    parser = argparse.ArgumentParser(
        description="Real-time cross-camera skeleton action recognition"
    )
    parser.add_argument("--source", default=0,
                        help="Video source: webcam index or file path")
    parser.add_argument("--model", default="./output/models/best_model.pth",
                        help="Path to trained model checkpoint")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--ema", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--no-skeleton", action="store_true")
    args = parser.parse_args()

    # Handle numeric source (webcam)
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    pipeline = RealtimePipeline(
        model_path=args.model,
        device=args.device,
        window_size=args.window,
        stride=args.stride,
        ema_alpha=args.ema,
        conf_threshold=args.threshold,
    )
    pipeline.run(source=source, show_skeleton=not args.no_skeleton)


if __name__ == "__main__":
    main()
