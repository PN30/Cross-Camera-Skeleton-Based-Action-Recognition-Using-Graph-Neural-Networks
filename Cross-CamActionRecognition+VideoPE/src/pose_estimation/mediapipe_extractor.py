"""
MediaPipe Pose Extractor → NTU-Style Skeleton Mapper
=====================================================

Extracts 3D (pseudo-depth) pose landmarks from video frames using
Google MediaPipe Pose, then maps the 33 MediaPipe landmarks to the
25-joint NTU RGB+D (Kinect v2) skeleton format.

MediaPipe Pose returns 33 landmarks with (x, y, z, visibility):
    0  nose            1  left_eye_inner     2  left_eye
    3  left_eye_outer  4  right_eye_inner    5  right_eye
    6  right_eye_outer 7  left_ear           8  right_ear
    9  mouth_left     10  mouth_right       11  left_shoulder
   12  right_shoulder 13  left_elbow        14  right_elbow
   15  left_wrist     16  right_wrist       17  left_pinky
   18  right_pinky    19  left_index        20  right_index
   21  left_thumb     22  right_thumb       23  left_hip
   24  right_hip      25  left_knee         26  right_knee
   27  left_ankle     28  right_ankle       29  left_heel
   30  right_heel     31  left_foot_index   32  right_foot_index

NTU RGB+D 25 joints:
    0  base_spine      1  mid_spine      2  neck         3  head
    4  l_shoulder      5  l_elbow        6  l_wrist      7  l_hand
    8  r_shoulder      9  r_elbow       10  r_wrist     11  r_hand
   12  l_hip          13  l_knee        14  l_ankle     15  l_foot
   16  r_hip          17  r_knee        18  r_ankle     19  r_foot
   20  spine_shoulder 21  l_handtip     22  l_thumb
   23  r_handtip      24  r_thumb

Mapping strategy:
    - Direct: shoulder, elbow, wrist, hip, knee, ankle → 1:1 match
    - Synthesized: spine joints = midpoints of relevant body markers
    - Head: nose position
    - Hands: index finger tip
    - Foot: foot index
"""

import os
import numpy as np

try:
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except ImportError:
    _HAS_MEDIAPIPE = False

try:
    import cv2
    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# =============================================================================
# MediaPipe → NTU Joint Mapping Table
# =============================================================================
# Maps NTU joint index → how to compute it from MediaPipe landmarks.
# "single": use one MP landmark directly
# "midpoint": average of two MP landmarks

JOINT_MAP = {
    # NTU idx: (type, mp_indices)
    0:  ("midpoint", [23, 24]),          # base_spine   = mid(l_hip, r_hip)
    1:  ("midpoint", [23, 24, 11, 12]),  # mid_spine    = mid(hips, shoulders)
    2:  ("midpoint", [11, 12]),          # neck         = mid(l_shoulder, r_shoulder)
    3:  ("single",   [0]),               # head         = nose
    4:  ("single",   [11]),              # l_shoulder
    5:  ("single",   [13]),              # l_elbow
    6:  ("single",   [15]),              # l_wrist
    7:  ("single",   [19]),              # l_hand       = l_index finger
    8:  ("single",   [12]),              # r_shoulder
    9:  ("single",   [14]),              # r_elbow
    10: ("single",   [16]),              # r_wrist
    11: ("single",   [20]),              # r_hand       = r_index finger
    12: ("single",   [23]),              # l_hip
    13: ("single",   [25]),              # l_knee
    14: ("single",   [27]),              # l_ankle
    15: ("single",   [31]),              # l_foot       = l_foot_index
    16: ("single",   [24]),              # r_hip
    17: ("single",   [26]),              # r_knee
    18: ("single",   [28]),              # r_ankle
    19: ("single",   [32]),              # r_foot       = r_foot_index
    20: ("midpoint", [11, 12]),          # spine_shoulder = neck approx
    21: ("single",   [19]),              # l_handtip    = l_index
    22: ("single",   [21]),              # l_thumb
    23: ("single",   [20]),              # r_handtip    = r_index
    24: ("single",   [22]),              # r_thumb
}

# Adjust: spine_shoulder and neck are close but different.
# We model spine_shoulder as slightly below neck:
#   spine_shoulder = 0.9 * neck + 0.1 * mid_spine


class MediaPipePoseExtractor:
    """Extract NTU-format skeleton from video frames using MediaPipe Pose.

    Uses the new MediaPipe Tasks API (PoseLandmarker).

    Usage:
        extractor = MediaPipePoseExtractor()
        ntu_joints = extractor.extract_frame(bgr_frame)   # (25, 3) or None
        extractor.release()
    """

    # Default model path (relative to project root)
    DEFAULT_MODEL = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
        "models", "pose_landmarker_full.task",
    )

    def __init__(
        self,
        model_path: str = None,
        num_poses: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
    ):
        if not _HAS_MEDIAPIPE:
            raise ImportError("mediapipe not installed. Run: pip install mediapipe")
        if not _HAS_CV2:
            raise ImportError("opencv-python not installed. Run: pip install opencv-python")

        if model_path is None:
            model_path = self.DEFAULT_MODEL

        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Pose model not found: {model_path}\n"
                "Download it with:\n"
                "  python -c \"import urllib.request; "
                "urllib.request.urlretrieve("
                "'https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                "pose_landmarker_full/float16/latest/pose_landmarker_full.task', "
                "'models/pose_landmarker_full.task')\""
            )

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions

        if static_image_mode:
            running_mode = mp.tasks.vision.RunningMode.IMAGE
        else:
            running_mode = mp.tasks.vision.RunningMode.VIDEO

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            num_poses=num_poses,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            output_segmentation_masks=False,
        )
        self.landmarker = PoseLandmarker.create_from_options(options)
        self._static = static_image_mode
        self._frame_h = None
        self._frame_w = None
        self._timestamp_ms = 0
        self._last_result = None  # cached result for current frame

    def _detect(self, bgr_frame: np.ndarray):
        """Run detection once per frame and cache the result."""
        self._frame_h, self._frame_w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._static:
            self._last_result = self.landmarker.detect(mp_image)
        else:
            self._timestamp_ms += 33  # ~30 FPS
            self._last_result = self.landmarker.detect_for_video(
                mp_image, self._timestamp_ms
            )

    def extract_both(self, bgr_frame: np.ndarray):
        """Run detection once and return (world_joints, pixel_joints).

        Returns:
            (world_ntu, pixel_ntu) — each is (25, 3) or None.
            Runs MediaPipe only once per frame.
        """
        self._detect(bgr_frame)
        result = self._last_result

        # World landmarks (for model inference)
        world_ntu = None
        if result.pose_world_landmarks and len(result.pose_world_landmarks) > 0:
            wl = result.pose_world_landmarks[0]
            mp_world = np.array(
                [[lm.x, lm.y, lm.z] for lm in wl], dtype=np.float32,
            )
            mp_world[:, 1] *= -1  # flip Y to match NTU (up = positive)
            world_ntu = self._map_to_ntu(mp_world)

        # Pixel landmarks (for skeleton overlay)
        pixel_ntu = None
        if result.pose_landmarks and len(result.pose_landmarks) > 0:
            pl = result.pose_landmarks[0]
            mp_pixel = np.array(
                [[lm.x * self._frame_w, lm.y * self._frame_h, lm.z]
                 for lm in pl], dtype=np.float32,
            )
            pixel_ntu = self._map_to_ntu(mp_pixel)

        return world_ntu, pixel_ntu

    def extract_frame(self, bgr_frame: np.ndarray) -> np.ndarray | None:
        """Process a single BGR frame and return NTU-format joints.

        Args:
            bgr_frame: (H, W, 3) uint8 BGR image (OpenCV format)

        Returns:
            (25, 3) float32 array in NTU coordinate space, or None if
            no person detected.

        Coordinate convention (matching NTU RGB+D):
            X: horizontal (right = positive)
            Y: vertical   (up = positive)
            Z: depth      (away from camera = positive)
        """
        self._detect(bgr_frame)
        result = self._last_result

        if not result.pose_world_landmarks or len(result.pose_world_landmarks) == 0:
            return None

        wl = result.pose_world_landmarks[0]
        mp_pts = np.array(
            [[lm.x, lm.y, lm.z] for lm in wl], dtype=np.float32,
        )
        mp_pts[:, 1] *= -1
        return self._map_to_ntu(mp_pts)

    def extract_frame_pixel(self, bgr_frame: np.ndarray) -> np.ndarray | None:
        """Like extract_frame but returns pixel coordinates (for visualization).

        NOTE: Call extract_frame() or extract_both() first to detect.
        This uses the cached result (no re-detection).

        Returns:
            (25, 3) where X,Y are pixel coords and Z is relative depth.
        """
        result = self._last_result
        if result is None:
            self._detect(bgr_frame)
            result = self._last_result

        if not result.pose_landmarks or len(result.pose_landmarks) > 0:
            pass  # proceed
        else:
            return None

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None

        pl = result.pose_landmarks[0]
        mp_pts = np.array(
            [[lm.x * self._frame_w, lm.y * self._frame_h, lm.z]
             for lm in pl], dtype=np.float32,
        )
        return self._map_to_ntu(mp_pts)

    def _map_to_ntu(self, mp_pts: np.ndarray) -> np.ndarray:
        """Map 33 MediaPipe landmarks → 25 NTU joints.

        Args:
            mp_pts: (33, 3) MediaPipe landmarks

        Returns:
            (25, 3) NTU-format joints
        """
        ntu = np.zeros((25, 3), dtype=np.float32)

        for ntu_idx, (mode, mp_indices) in JOINT_MAP.items():
            if mode == "single":
                ntu[ntu_idx] = mp_pts[mp_indices[0]]
            elif mode == "midpoint":
                ntu[ntu_idx] = mp_pts[mp_indices].mean(axis=0)

        # Refine spine_shoulder: slightly below neck toward mid_spine
        neck = ntu[2]
        mid_spine = ntu[1]
        ntu[20] = 0.85 * neck + 0.15 * mid_spine

        return ntu

    def release(self):
        """Release MediaPipe resources."""
        self.landmarker.close()

    def __del__(self):
        try:
            self.release()
        except Exception:
            pass


def extract_skeleton_from_video(
    video_path: str,
    max_frames: int = 300,
    model_complexity: int = 1,
) -> np.ndarray:
    """Extract full skeleton sequence from a video file.

    Args:
        video_path: path to video file
        max_frames: maximum frames to process
        model_complexity: MediaPipe model complexity (0, 1, or 2)

    Returns:
        (T, 25, 3) float32 array of NTU-format skeletons.
        Frames where no person is detected are zero-filled.
    """
    if not _HAS_CV2:
        raise ImportError("opencv-python required")

    cap = cv2.VideoCapture(video_path)
    extractor = MediaPipePoseExtractor(model_complexity=model_complexity)

    frames = []
    count = 0

    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        joints = extractor.extract_frame(frame)
        if joints is not None:
            frames.append(joints)
        else:
            frames.append(np.zeros((25, 3), dtype=np.float32))

        count += 1

    cap.release()
    extractor.release()

    if len(frames) == 0:
        return np.zeros((1, 25, 3), dtype=np.float32)

    return np.stack(frames, axis=0)  # (T, 25, 3)
