"""
Temporal Prediction Buffer & Smoother
======================================

Eliminates per-frame prediction flickering through:

1. **Sliding window buffer**: Accumulates skeleton frames in a FIFO buffer.
   Runs inference every `stride` frames on the latest `window_size` frames.

2. **Exponential Moving Average (EMA)**: Smooths softmax probabilities over
   consecutive predictions:

       p̃_t = α · p_t + (1 − α) · p̃_{t−1}

   where α ∈ (0, 1] controls responsiveness.  Lower α = smoother but slower
   to react.  α = 0.3 is a good default.

3. **Confidence gating**: Suppresses predictions below a confidence threshold,
   outputting "unknown" instead.  Prevents spurious low-confidence flickers.

4. **Majority vote fallback**: Optional secondary smoother that takes the
   mode of the last K predictions as the final output.

Mathematical analysis:

    EMA effective memory ≈ 1/α predictions.
    With α=0.3, stride=16, fps=30:
        Smoothing window ≈ 3.3 predictions ≈ 3.3×16/30 ≈ 1.8 seconds
        Latency to new action ≈ 2–3 strides ≈ 1.0–1.6 seconds

    This is acceptable for real-time applications where sub-second
    response is not critical (e.g., activity monitoring, not gaming).
"""

import numpy as np
from collections import deque
from typing import Optional, Tuple


class SlidingWindowBuffer:
    """FIFO skeleton frame buffer with stride-based inference trigger.

    Usage:
        buf = SlidingWindowBuffer(window_size=64, stride=16)
        buf.push(frame)           # (25, 3) np array
        if buf.ready():
            clip = buf.get_clip() # (T, 25, 3)
    """

    def __init__(self, window_size: int = 64, stride: int = 16):
        self.window_size = window_size
        self.stride = stride
        self.buffer = deque(maxlen=window_size)
        self._frames_since_last = 0

    def push(self, frame: np.ndarray):
        """Add a skeleton frame (25, 3) to the buffer."""
        self.buffer.append(frame.copy())
        self._frames_since_last += 1

    def ready(self) -> bool:
        """Check if enough frames accumulated for next prediction."""
        return (
            len(self.buffer) >= self.window_size // 2
            and self._frames_since_last >= self.stride
        )

    def get_clip(self) -> np.ndarray:
        """Return the current window as (window_size, 25, 3) array.

        If buffer is not full yet, zero-pads the beginning.
        Resets the stride counter but keeps the buffer for overlap.
        """
        self._frames_since_last = 0
        frames = list(self.buffer)
        if len(frames) < self.window_size:
            # Zero-pad the beginning
            pad_count = self.window_size - len(frames)
            pad = [np.zeros_like(frames[0]) for _ in range(pad_count)]
            frames = pad + frames
        return np.array(frames)   # (window_size, 25, 3)

    def reset(self):
        self.buffer.clear()
        self._frames_since_last = 0

    @property
    def fill_level(self) -> float:
        return len(self.buffer) / self.window_size


class PredictionSmoother:
    """Smooths action predictions using EMA + confidence gating.

    Usage:
        smoother = PredictionSmoother(num_classes=10)
        action, conf = smoother.update(softmax_probs)
    """

    def __init__(
        self,
        num_classes: int = 10,
        ema_alpha: float = 0.3,
        confidence_threshold: float = 0.4,
        majority_window: int = 5,
    ):
        self.num_classes = num_classes
        self.alpha = ema_alpha
        self.conf_threshold = confidence_threshold
        self.majority_window = majority_window

        self._ema_probs = np.ones(num_classes) / num_classes  # uniform init
        self._history = deque(maxlen=majority_window)
        self._initialized = False

    def update(
        self, raw_probs: np.ndarray
    ) -> Tuple[Optional[int], float]:
        """Process a new softmax probability vector.

        Args:
            raw_probs: (num_classes,) softmax output

        Returns:
            (predicted_class_or_None, confidence)
            Returns None if confidence is below threshold.
        """
        # EMA update
        if not self._initialized:
            self._ema_probs = raw_probs.copy()
            self._initialized = True
        else:
            self._ema_probs = (
                self.alpha * raw_probs + (1 - self.alpha) * self._ema_probs
            )

        # Normalize to valid distribution
        self._ema_probs = self._ema_probs / (self._ema_probs.sum() + 1e-8)

        pred = int(np.argmax(self._ema_probs))
        conf = float(self._ema_probs[pred])

        self._history.append(pred)

        # Confidence gating
        if conf < self.conf_threshold:
            return None, conf

        return pred, conf

    def get_majority_vote(self) -> Optional[int]:
        """Return the mode of the last K predictions."""
        if len(self._history) == 0:
            return None
        counts = np.bincount(list(self._history), minlength=self.num_classes)
        return int(np.argmax(counts))

    def get_smoothed_probs(self) -> np.ndarray:
        """Return current EMA probability distribution."""
        return self._ema_probs.copy()

    def reset(self):
        self._ema_probs = np.ones(self.num_classes) / self.num_classes
        self._history.clear()
        self._initialized = False


class ActionStabilizer:
    """High-level wrapper combining buffer + smoother + hysteresis.

    Adds action "lock-in": once an action is detected with high
    confidence, it stays active for at least `min_hold_frames` even
    if brief dips occur.  This handles momentary interruptions
    (e.g., hand briefly occluded during 'waving').

    Usage:
        stabilizer = ActionStabilizer(10)
        stabilizer.push_frame(skeleton_25x3)
        if stabilizer.has_prediction():
            action, conf = stabilizer.get_prediction()
    """

    def __init__(
        self,
        num_classes: int = 10,
        window_size: int = 64,
        stride: int = 16,
        ema_alpha: float = 0.3,
        conf_threshold: float = 0.4,
        min_hold_frames: int = 8,
    ):
        self.buffer = SlidingWindowBuffer(window_size, stride)
        self.smoother = PredictionSmoother(
            num_classes, ema_alpha, conf_threshold
        )
        self.min_hold = min_hold_frames

        self._current_action = None
        self._current_conf = 0.0
        self._hold_counter = 0
        self._needs_inference = False

    def push_frame(self, skeleton: np.ndarray):
        """Push a (25, 3) skeleton frame."""
        self.buffer.push(skeleton)
        self._needs_inference = self.buffer.ready()
        if self._hold_counter > 0:
            self._hold_counter -= 1

    def needs_inference(self) -> bool:
        """Check if the model should be called."""
        return self._needs_inference

    def get_clip(self) -> np.ndarray:
        """Get the current clip for inference. (window_size, 25, 3)"""
        self._needs_inference = False
        return self.buffer.get_clip()

    def update_prediction(self, softmax_probs: np.ndarray):
        """Feed model output back to the smoother."""
        pred, conf = self.smoother.update(softmax_probs)

        if pred is not None:
            if pred != self._current_action:
                # Switch action immediately if confidence is high enough
                if self._hold_counter <= 0 or conf > self._current_conf + 0.1:
                    self._current_action = pred
                    self._current_conf = conf
                    self._hold_counter = self.min_hold
            else:
                self._current_conf = conf
                self._hold_counter = self.min_hold

    def has_prediction(self) -> bool:
        return self._current_action is not None

    def get_prediction(self) -> Tuple[Optional[int], float]:
        """Get current stabilized prediction."""
        return self._current_action, self._current_conf

    def reset(self):
        self.buffer.reset()
        self.smoother.reset()
        self._current_action = None
        self._current_conf = 0.0
        self._hold_counter = 0
