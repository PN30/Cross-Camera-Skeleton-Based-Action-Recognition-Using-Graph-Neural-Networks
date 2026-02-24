"""
Cross-Camera Normalization for Skeleton Sequences
==================================================

Implements a 3-stage normalization pipeline for camera-invariant
skeleton representations:

    1. Root-centering:    Translate all joints so hip center = origin
    2. Scale normalization: Divide by torso length (hip→neck distance)
    3. Viewpoint rotation:  Rotate around Y-axis so shoulder axis ∥ X-axis

Mathematical formulation:

Given a skeleton frame  S ∈ ℝ^{V×3}  with V joints:

    Step 1 — Root centering:
        S' = S − 1_V ⊗ s_hip          where s_hip = S[0, :]

    Step 2 — Scale normalization:
        d_torso = ||S'[spine_shoulder] − S'[base_spine]||₂
        S'' = S' / max(d_torso, ε)

    Step 3 — Rotation alignment:
        Let v_shoulder = S''[r_shoulder] − S''[l_shoulder]   (in XZ-plane)
        θ = −atan2(v_shoulder_z, v_shoulder_x)
        R_y(θ) = [[cos θ, 0, sin θ],
                   [0,     1, 0     ],
                   [−sin θ, 0, cos θ]]
        S''' = S'' @ R_y(θ)ᵀ

This ensures the skeleton is position-, scale-, and viewpoint-invariant.
"""

import numpy as np


def root_center(skeleton: np.ndarray, root_joint: int = 0) -> np.ndarray:
    """Translate skeleton so root joint is at origin.

    Args:
        skeleton: (T, V, C) or (V, C) array of joint coordinates
        root_joint: joint index to use as origin (default: 0 = base_spine)

    Returns:
        Centered skeleton, same shape as input.
    """
    if skeleton.ndim == 2:
        return skeleton - skeleton[root_joint:root_joint + 1, :]
    # (T, V, C)
    return skeleton - skeleton[:, root_joint:root_joint + 1, :]


def scale_normalize(
    skeleton: np.ndarray,
    joint_a: int = 0,
    joint_b: int = 20,
    eps: float = 1e-6
) -> np.ndarray:
    """Normalize skeleton scale by reference bone length.

    Uses distance between base_spine (0) and spine_shoulder (20) as the
    canonical "torso length".  This is stable across poses and viewpoints.

    Args:
        skeleton: (T, V, C) or (V, C)
        joint_a, joint_b: the two joints defining the reference length
        eps: minimum scale to avoid division by zero

    Returns:
        Scale-normalized skeleton.
    """
    if skeleton.ndim == 2:
        d = np.linalg.norm(skeleton[joint_b] - skeleton[joint_a])
        return skeleton / max(d, eps)

    # (T, V, C) — use per-frame torso length for robustness
    diff = skeleton[:, joint_b, :] - skeleton[:, joint_a, :]   # (T, C)
    d = np.linalg.norm(diff, axis=1, keepdims=True)            # (T, 1)
    d = np.maximum(d, eps)[:, np.newaxis, :]                    # (T, 1, 1)
    return skeleton / d


def rotation_align_y(
    skeleton: np.ndarray,
    left_joint: int = 4,
    right_joint: int = 8
) -> np.ndarray:
    """Rotate skeleton around Y-axis so shoulder axis aligns with X-axis.

    This removes horizontal viewpoint variation.  The rotation matrix:

        R_y(θ) = [[cos θ, 0, sin θ],
                   [0,     1,  0   ],
                   [−sin θ, 0, cos θ]]

    where θ = −atan2(v_z, v_x) and v = right_shoulder − left_shoulder.

    Args:
        skeleton: (T, V, 3) or (V, 3)
        left_joint: left shoulder index (default: 4)
        right_joint: right shoulder index (default: 8)

    Returns:
        Rotation-aligned skeleton.
    """
    def _rotate_frame(frame):
        v = frame[right_joint] - frame[left_joint]               # shoulder vector
        theta = -np.arctan2(v[2], v[0])                           # angle in XZ plane
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, 0, s],
                      [0, 1, 0],
                      [-s, 0, c]], dtype=np.float32)
        return frame @ R.T

    if skeleton.ndim == 2:
        return _rotate_frame(skeleton)

    out = np.empty_like(skeleton)
    for t in range(skeleton.shape[0]):
        out[t] = _rotate_frame(skeleton[t])
    return out


def random_rotation_y(skeleton: np.ndarray, max_deg: float = 15.0) -> np.ndarray:
    """Apply random Y-axis rotation for data augmentation.

    During training, adds rotation jitter sampled uniformly from
    [-max_deg, +max_deg] degrees.  Applied identically to all frames
    in a clip so temporal coherence is preserved.

    Args:
        skeleton: (T, V, 3)
        max_deg: maximum rotation in degrees

    Returns:
        Augmented skeleton.
    """
    theta = np.radians(np.random.uniform(-max_deg, max_deg))
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, 0, s],
                  [0, 1, 0],
                  [-s, 0, c]], dtype=np.float32)
    if skeleton.ndim == 2:
        return skeleton @ R.T
    return np.einsum('tvc,dc->tvd', skeleton, R)


def compute_bone_vectors(
    skeleton: np.ndarray,
    bone_pairs: list
) -> np.ndarray:
    """Compute bone vectors as directional differences between connected joints.

    bone_vec[v_child] = skeleton[v_child] − skeleton[v_parent]

    This is the input for the bone stream of 2s-AGCN.

    Args:
        skeleton: (T, V, C) or (V, C)
        bone_pairs: list of (child, parent) tuples

    Returns:
        Bone vector array, same shape as skeleton.
    """
    bones = np.zeros_like(skeleton)
    for child, parent in bone_pairs:
        if skeleton.ndim == 2:
            bones[child] = skeleton[child] - skeleton[parent]
        else:
            bones[:, child] = skeleton[:, child] - skeleton[:, parent]
    return bones


def full_normalization_pipeline(
    skeleton: np.ndarray,
    root_joint: int = 0,
    scale_joint_a: int = 0,
    scale_joint_b: int = 20,
    left_shoulder: int = 4,
    right_shoulder: int = 8,
    do_rotation: bool = True,
    augment_rotation: bool = False,
    aug_max_deg: float = 15.0
) -> np.ndarray:
    """Apply the complete 3-stage normalization pipeline.

    Args:
        skeleton: (T, V, 3) raw joint coordinates
        root_joint: index of root joint for centering
        scale_joint_a, scale_joint_b: joints for torso length
        left_shoulder, right_shoulder: joints for rotation alignment
        do_rotation: whether to apply rotation alignment
        augment_rotation: whether to add random rotation (training only)
        aug_max_deg: max augmentation angle in degrees

    Returns:
        Normalized skeleton (T, V, 3).
    """
    out = root_center(skeleton, root_joint)
    out = scale_normalize(out, scale_joint_a, scale_joint_b)

    if do_rotation:
        out = rotation_align_y(out, left_shoulder, right_shoulder)

    if augment_rotation:
        out = random_rotation_y(out, aug_max_deg)

    return out.astype(np.float32)
