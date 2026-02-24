"""
Generate Cross-Camera Action Recognition Sample Visualizations
===============================================================

Takes samples from the NTU RGB+D dataset captured by different Kinect
cameras (C001=front, C002=45°, C003=side) and produces polished 2D
skeleton visualizations with model predictions.

Outputs saved to:  output/samples/
"""

import os
import sys
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import FancyBboxPatch
from pathlib import Path
from scipy.ndimage import uniform_filter1d

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data.ntu_subset import (
    NTUSubsetDataset, SUBSET_CLASSES, SUBSET_NAMES, ORIGINAL_CLASSES,
    get_cross_view_splits,
)
from src.data.graph import NTUGraph, NTU_BONES
from src.normalization.cross_camera_norm import (
    root_center, compute_bone_vectors, rotation_align_y, scale_normalize,
)
from src.models.agcn import TwoStreamAGCN

# ── Body-part grouped edges with colors ────────────────────────────────
# Each group: (list of (joint_a, joint_b), color, linewidth)
BODY_PARTS = {
    "spine":     ([(0, 1), (1, 20), (20, 2), (2, 3)],               "#f0f0f0", 3.5),
    "left_arm":  ([(20, 4), (4, 5), (5, 6), (6, 7)],                "#00d4ff", 3.0),
    "right_arm": ([(20, 8), (8, 9), (9, 10), (10, 11)],             "#ff6ec7", 3.0),
    "left_hand": ([(7, 21), (7, 22)],                                "#00d4ff", 2.0),
    "right_hand":  ([(11, 23), (11, 24)],                            "#ff6ec7", 2.0),
    "left_leg":  ([(0, 16), (16, 17), (17, 18), (18, 19)],          "#39ff14", 3.0),
    "right_leg": ([(0, 12), (12, 13), (13, 14), (14, 15)],          "#ff9500", 3.0),
}

# Joint colors: map each joint to its body part color
JOINT_COLORS = {}
for part_name, (edges, color, _) in BODY_PARTS.items():
    for ja, jb in edges:
        JOINT_COLORS[ja] = color
        JOINT_COLORS[jb] = color

CAMERA_NAMES = {1: "Front (C001)", 2: "45° (C002)", 3: "Side (C003)"}
CAMERA_ACCENT = {1: "#3498db", 2: "#2ecc71", 3: "#e74c3c"}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(ckpt_path: str) -> TwoStreamAGCN:
    graph = NTUGraph()
    model = TwoStreamAGCN(10, graph.A, graph.A).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


@torch.no_grad()
def predict(model, skeleton_clip):
    """Run 2s-AGCN on a (T, 25, 3) skeleton clip -> (pred, conf, probs)."""
    clip_norm = root_center(skeleton_clip, root_joint=0)
    bone = compute_bone_vectors(clip_norm, NTU_BONES)
    joint_t = torch.from_numpy(
        clip_norm.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
    ).to(DEVICE)
    bone_t = torch.from_numpy(
        bone.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
    ).to(DEVICE)
    logits = model(joint_t, bone_t)
    probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    return pred, float(probs[pred]), probs


def temporal_sample(skeleton, num_frames=64):
    """Sample num_frames from (300, 25, 3)."""
    nonzero = np.any(skeleton != 0, axis=(1, 2))
    valid = nonzero.sum()
    if valid == 0:
        return np.zeros((num_frames, 25, 3), dtype=np.float32)
    if valid >= num_frames:
        idxs = np.linspace(0, valid - 1, num_frames).astype(int)
        valid_idx = np.where(nonzero)[0]
        return skeleton[valid_idx[idxs]]
    else:
        valid_data = skeleton[nonzero]
        pad = np.zeros((num_frames - valid, 25, 3), dtype=np.float32)
        return np.concatenate([valid_data, pad], axis=0)


def smooth_skeleton(skeleton, sigma=2):
    """Temporal smoothing to remove jitter.  sigma controls smoothness."""
    smoothed = np.copy(skeleton)
    for j in range(25):
        for c in range(3):
            smoothed[:, j, c] = uniform_filter1d(skeleton[:, j, c], size=sigma)
    return smoothed


def normalize_for_viz(skeleton):
    """Normalize skeleton so it faces forward and stands upright for ANY camera.

    Pipeline: root-center -> scale-normalize -> rotation-align-Y
    This makes skeletons from all 3 Kinect cameras look the same in 2D (X,Y).
    """
    out = root_center(skeleton, root_joint=0)
    out = scale_normalize(out, joint_a=0, joint_b=20)
    out = rotation_align_y(out, left_joint=4, right_joint=8)
    return out


def project_3d_to_2d(frame, depth_scale=0.35):
    """3/4 perspective projection: x_2d = X + depth_scale*Z, y_2d = Y.

    This keeps the skeleton upright (Y up) while making Z-depth
    motion visible as a slight horizontal offset.
    """
    x_2d = frame[:, 0] + depth_scale * frame[:, 2]
    y_2d = frame[:, 1]
    return x_2d, y_2d


def draw_skeleton_2d(ax, frame, alpha=1.0, glow=True):
    """Draw a single upright skeleton frame with 3/4 perspective projection."""
    x, y = project_3d_to_2d(frame)

    # Draw body-part edges with optional glow
    for part_name, (edges, color, lw) in BODY_PARTS.items():
        for ja, jb in edges:
            if glow:
                # Glow layer (wider, transparent)
                ax.plot([x[ja], x[jb]], [y[ja], y[jb]],
                        color=color, linewidth=lw + 4, alpha=0.15 * alpha,
                        solid_capstyle="round")
            # Main bone
            ax.plot([x[ja], x[jb]], [y[ja], y[jb]],
                    color=color, linewidth=lw, alpha=0.9 * alpha,
                    solid_capstyle="round")

    # Draw joints
    for j in range(25):
        c = JOINT_COLORS.get(j, "#ffffff")
        if glow:
            ax.plot(x[j], y[j], 'o', color=c, markersize=8,
                    alpha=0.2 * alpha, markeredgewidth=0)
        ax.plot(x[j], y[j], 'o', color=c, markersize=5,
                alpha=0.95 * alpha, markeredgecolor="white",
                markeredgewidth=0.5)

    # Head highlight (joint 3)
    ax.plot(x[3], y[3], 'o', color="#ffffff", markersize=8,
            alpha=0.9 * alpha, markeredgecolor="#ffffff", markeredgewidth=1)


def compute_bounds(skeleton, depth_scale=0.35):
    """Compute axis-aligned bounds using the 3/4 projection."""
    valid_mask = np.any(skeleton != 0, axis=(1, 2))
    if not valid_mask.any():
        return (-1, 1, -1, 1)
    pts = skeleton[valid_mask].reshape(-1, 3)
    x_proj = pts[:, 0] + depth_scale * pts[:, 2]
    y_proj = pts[:, 1]
    x_min, x_max = x_proj.min(), x_proj.max()
    y_min, y_max = y_proj.min(), y_proj.max()
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    span = max(x_max - x_min, y_max - y_min, 0.5) * 0.65
    return (cx - span, cx + span, cy - span, cy + span)


def style_ax(ax, bounds, bg_color="#0d1117"):
    """Apply dark theme to axis."""
    ax.set_facecolor(bg_color)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.grid(True, color="#1e2530", linewidth=0.5, alpha=0.6)
    ax.tick_params(colors="#444444", labelsize=6)
    for spine in ax.spines.values():
        spine.set_color("#1e2530")


# ===================================================================
#  GIF Generator
# ===================================================================
def generate_skeleton_gif(skeleton, out_path, title="", accent="#3498db",
                          fps=8, smooth_sigma=3):
    """Generate a slow, smooth animated GIF of a skeleton sequence."""
    skeleton = smooth_skeleton(skeleton, sigma=smooth_sigma)
    bounds = compute_bounds(skeleton)

    fig, ax = plt.subplots(figsize=(5, 6), facecolor="#0d1117")
    style_ax(ax, bounds)

    T = skeleton.shape[0]

    def update(t):
        ax.clear()
        style_ax(ax, bounds)

        # Ghost trail: previous 3 frames at decreasing alpha
        for dt in [3, 2, 1]:
            if t - dt >= 0:
                draw_skeleton_2d(ax, skeleton[t - dt], alpha=0.12 * (4 - dt), glow=False)

        # Current frame
        draw_skeleton_2d(ax, skeleton[t], alpha=1.0, glow=True)

        ax.set_title(title, fontsize=11, fontweight="bold",
                     color=accent, pad=10, fontfamily="monospace")
        progress = t / max(T - 1, 1)
        bar_y = bounds[2] + (bounds[3] - bounds[2]) * 0.02
        bar_w = (bounds[1] - bounds[0]) * 0.8
        bar_x = bounds[0] + (bounds[1] - bounds[0]) * 0.1
        ax.plot([bar_x, bar_x + bar_w], [bar_y, bar_y],
                color="#1e2530", linewidth=3, solid_capstyle="round")
        ax.plot([bar_x, bar_x + bar_w * progress], [bar_y, bar_y],
                color=accent, linewidth=3, solid_capstyle="round", alpha=0.7)

    ani = animation.FuncAnimation(fig, update, frames=T,
                                  interval=1000 // fps, repeat=True)
    ani.save(out_path, writer="pillow", fps=fps)
    plt.close(fig)


# ===================================================================
#  Cross-Camera Comparison Grid
# ===================================================================
def generate_cross_camera_grid(samples_by_cam, action_name, pred_info, out_path):
    """Generate a polished side-by-side 3-camera comparison image."""
    n_cams = len(samples_by_cam)
    fig, axes = plt.subplots(1, n_cams, figsize=(6 * n_cams, 7),
                             facecolor="#0d1117")
    if n_cams == 1:
        axes = [axes]

    fig.suptitle(
        f"CROSS-CAMERA  RECOGNITION  :  {action_name.upper()}",
        fontsize=18, fontweight="bold", color="#e0e0e0", y=0.96,
        fontfamily="monospace"
    )

    for i, cam_id in enumerate(sorted(samples_by_cam.keys())):
        ax = axes[i]
        skeleton = smooth_skeleton(normalize_for_viz(samples_by_cam[cam_id]), sigma=3)
        bounds = compute_bounds(skeleton)
        style_ax(ax, bounds)

        # Pick middle valid frame
        valid_mask = np.any(skeleton != 0, axis=(1, 2))
        valid_idx = np.where(valid_mask)[0]
        if len(valid_idx) == 0:
            continue

        # Draw 3 frames to show motion (25%, 50%, 75% through)
        for frac, alpha in [(0.25, 0.2), (0.75, 0.2)]:
            t = valid_idx[int(len(valid_idx) * frac)]
            draw_skeleton_2d(ax, skeleton[t], alpha=alpha, glow=False)

        # Main frame at 50%
        mid_t = valid_idx[len(valid_idx) // 2]
        draw_skeleton_2d(ax, skeleton[mid_t], alpha=1.0, glow=True)

        # Prediction label
        pred_label, conf = pred_info.get(cam_id, (None, 0))
        pred_name = SUBSET_NAMES.get(pred_label, "?") if pred_label is not None else "?"
        correct = pred_name.lower() == action_name.lower()
        mark = "CORRECT" if correct else "WRONG"
        mark_color = "#2ecc71" if correct else "#e74c3c"
        accent = CAMERA_ACCENT[cam_id]

        ax.set_title(
            f"{CAMERA_NAMES[cam_id]}",
            fontsize=13, fontweight="bold", color=accent, pad=12,
            fontfamily="monospace"
        )

        # Bottom label
        label_y = bounds[2] + (bounds[3] - bounds[2]) * 0.07
        ax.text(
            (bounds[0] + bounds[1]) / 2, label_y,
            f"Pred: {pred_name}  |  {conf:.0%}  {mark}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
            color=mark_color, fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117",
                      edgecolor=mark_color, alpha=0.85, linewidth=1.5)
        )

    plt.tight_layout(rect=[0, 0.02, 1, 0.92])
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ===================================================================
#  Confidence Bar Chart
# ===================================================================
def generate_prediction_bar(probs, true_label, cam_id, action_name, out_path):
    """Polished horizontal bar chart of class probabilities."""
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor="#0d1117")
    ax.set_facecolor("#0d1117")

    pred = int(np.argmax(probs))
    classes = [SUBSET_NAMES[i] for i in range(10)]

    # Color logic
    colors = []
    for i in range(10):
        if i == pred and i == true_label:
            colors.append("#2ecc71")
        elif i == pred:
            colors.append("#f39c12")
        elif i == true_label:
            colors.append("#e74c3c")
        else:
            colors.append("#2a3040")

    bars = ax.barh(range(10), probs, color=colors, edgecolor="#0d1117",
                   linewidth=0.8, height=0.7)

    for i, (bar, p) in enumerate(zip(bars, probs)):
        if p > 0.03:
            ax.text(p + 0.01, i, f"{p:.0%}", va="center", fontsize=8,
                    color="#e0e0e0", fontfamily="monospace")

    ax.set_yticks(range(10))
    ax.set_yticklabels(classes, fontsize=9, color="#c0c0c0", fontfamily="monospace")
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Confidence", fontsize=10, color="#888888", fontfamily="monospace")

    accent = CAMERA_ACCENT[cam_id]
    correct = pred == true_label
    mark = "OK" if correct else "MISS"
    ax.set_title(
        f"{CAMERA_NAMES[cam_id]}  |  GT: {action_name}  |  "
        f"Pred: {SUBSET_NAMES[pred]} ({probs[pred]:.0%}) {mark}",
        fontsize=11, fontweight="bold", color=accent, pad=10,
        fontfamily="monospace"
    )

    ax.tick_params(colors="#555555")
    ax.grid(axis="x", color="#1e2530", linewidth=0.5, alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color("#1e2530")

    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ===================================================================
#  Single-Frame Poster
# ===================================================================
def generate_poster(skeleton, action_name, cam_id, pred_name, conf, out_path):
    """A high-quality single-frame poster image of the skeleton."""
    skeleton = smooth_skeleton(skeleton, sigma=3)
    bounds = compute_bounds(skeleton)
    fig, ax = plt.subplots(figsize=(6, 7), facecolor="#0d1117")
    style_ax(ax, bounds)

    valid_mask = np.any(skeleton != 0, axis=(1, 2))
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        plt.close(fig)
        return

    # Draw motion trail (every 8th frame, fading)
    trail_frames = valid_idx[::max(1, len(valid_idx) // 6)]
    for k, t in enumerate(trail_frames):
        a = 0.08 + 0.12 * (k / max(len(trail_frames) - 1, 1))
        draw_skeleton_2d(ax, skeleton[t], alpha=a, glow=False)

    # Main pose (middle frame)
    mid = valid_idx[len(valid_idx) // 2]
    draw_skeleton_2d(ax, skeleton[mid], alpha=1.0, glow=True)

    accent = CAMERA_ACCENT[cam_id]
    correct = pred_name.lower() == action_name.lower()

    ax.set_title(
        f"{CAMERA_NAMES[cam_id]}  |  {action_name}",
        fontsize=13, fontweight="bold", color=accent, pad=12,
        fontfamily="monospace"
    )

    mark = "OK" if correct else "MISS"
    mark_color = "#2ecc71" if correct else "#e74c3c"
    label_y = bounds[2] + (bounds[3] - bounds[2]) * 0.06
    ax.text(
        (bounds[0] + bounds[1]) / 2, label_y,
        f"Prediction: {pred_name}  {conf:.0%}  {mark}",
        ha="center", va="bottom", fontsize=11, fontweight="bold",
        color=mark_color, fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d1117",
                  edgecolor=mark_color, alpha=0.9, linewidth=1.5)
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ===================================================================
#  Main
# ===================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Generate cross-camera action recognition sample visualizations"
    )
    parser.add_argument("--model", default="./output/models/best_model.pth")
    parser.add_argument("--data-dir", default="../SkeletonGraph-ActionRecognition/data/ntu")
    parser.add_argument("--output-dir", default="./output/samples")
    parser.add_argument("--num-actions", type=int, default=5)
    parser.add_argument("--gif", action="store_true", default=True)
    parser.add_argument("--no-gif", dest="gif", action="store_false")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  Cross-Camera Action Recognition  |  Sample Generator")
    print("=" * 65)

    # -- Load model --
    print(f"\n[1/4] Loading model from {args.model} ...")
    model = load_model(args.model)
    print(f"       Device: {DEVICE}")

    # -- Load dataset --
    print(f"[2/4] Loading NTU dataset from {args.data_dir} ...")
    dataset = NTUSubsetDataset(
        data_dir=args.data_dir, num_frames=64, normalize="none", augment=False
    )
    print(f"       Total samples: {len(dataset)}")

    if dataset.filenames is None:
        print("[ERR] filenames.npy not found — cannot do cross-view splits")
        return

    # -- Group by performance key (same person, same action, all 3 cameras) --
    print("[3/4] Matching same performances across cameras ...")

    # Parse filenames -> performance_key = 'S{setup}P{perf}R{rep}A{action}'
    # Group: perf_key -> {cam_id: dataset_idx}
    perf_groups = {}   # perf_key -> {cam_id: dataset_idx}
    for i, fname in enumerate(dataset.filenames):
        f = str(fname)
        cam = int(f[5:8])
        action_orig = int(f[17:20]) - 1   # NTU actions are 1-indexed
        perf_key = f[:5] + f[8:]           # remove camera part: S001P001R001A001.skeleton
        if perf_key not in perf_groups:
            perf_groups[perf_key] = {}
        perf_groups[perf_key][cam] = i

    # Filter: only performances with all 3 cameras present
    full_perfs = {k: v for k, v in perf_groups.items()
                  if all(c in v for c in [1, 2, 3])}
    print(f"       Total performances with all 3 cameras: {len(full_perfs)}")

    # Group by action label
    action_perfs = {}   # new_label -> list of perf_keys
    for perf_key, cam_map in full_perfs.items():
        # Use any camera to get the label
        idx = cam_map[1]
        label = int(dataset.labels[idx])
        if label not in action_perfs:
            action_perfs[label] = []
        action_perfs[label].append(perf_key)

    available_actions = sorted(action_perfs.keys())
    num_to_gen = min(args.num_actions, len(available_actions))
    selected_actions = available_actions[:num_to_gen]

    print(f"       Actions available: {len(available_actions)}")
    print(f"       Generating for: {num_to_gen} actions\n")

    # -- Generate --
    print(f"[4/4] Generating visualizations -> {out_dir}/\n")

    total_correct = 0
    total_samples = 0
    summary_lines = []

    for action_id in selected_actions:
        action_name = SUBSET_NAMES[action_id]
        action_dir = out_dir / action_name.replace(" ", "_")
        action_dir.mkdir(exist_ok=True)

        # Pick the best performance (highest average confidence across 3 cams)
        perf_keys = action_perfs[action_id]
        best_perf_key = None
        best_avg_conf = -1
        best_perf_data = None   # {cam_id: (clip, pred, conf, probs)}

        np.random.seed(42 + action_id)
        cand_keys = np.random.choice(
            perf_keys, size=min(8, len(perf_keys)), replace=False
        )

        for pk in cand_keys:
            cam_map = full_perfs[pk]
            cam_data = {}
            conf_sum = 0
            for cam_id in [1, 2, 3]:
                idx = cam_map[cam_id]
                real_idx = dataset.indices[idx]
                raw = np.array(dataset.data[real_idx])
                clip = temporal_sample(raw, num_frames=64)
                pred, conf, probs = predict(model, clip)
                cam_data[cam_id] = (clip, pred, conf, probs)
                conf_sum += conf

            avg_conf = conf_sum / 3
            if avg_conf > best_avg_conf:
                best_avg_conf = avg_conf
                best_perf_key = pk
                best_perf_data = cam_data

        print(f"  +-- ACTION {action_id}: {action_name}  (perf: {best_perf_key[:17]})")

        samples_by_cam = {}
        pred_info = {}

        for cam_id in [1, 2, 3]:
            clip, pred, conf, probs = best_perf_data[cam_id]
            samples_by_cam[cam_id] = clip
            pred_info[cam_id] = (pred, conf)
            correct = pred == action_id
            total_correct += int(correct)
            total_samples += 1

            mark = "OK" if correct else "MISS"
            print(f"  |  {CAMERA_NAMES[cam_id]:15s}  ->  "
                  f"{SUBSET_NAMES[pred]:15s}  {conf:5.1%}  {mark}")

            # Normalize for visualization (front-facing upright)
            clip_viz = normalize_for_viz(clip)

            # Probability bar chart
            bar_path = action_dir / f"cam{cam_id}_probs.png"
            generate_prediction_bar(probs, action_id, cam_id, action_name, str(bar_path))

            # Poster (high-res still)
            poster_path = action_dir / f"cam{cam_id}_poster.png"
            generate_poster(
                clip_viz, action_name, cam_id,
                SUBSET_NAMES[pred], conf, str(poster_path)
            )

            # GIF
            if args.gif:
                gif_path = action_dir / f"cam{cam_id}_skeleton.gif"
                generate_skeleton_gif(
                    clip_viz, str(gif_path),
                    title=f"{action_name}  |  {CAMERA_NAMES[cam_id]}",
                    accent=CAMERA_ACCENT[cam_id],
                    fps=8, smooth_sigma=3
                )

        # Cross-camera comparison grid
        grid_path = action_dir / "cross_camera_comparison.png"
        generate_cross_camera_grid(samples_by_cam, action_name, pred_info, str(grid_path))

        summary_lines.append(
            f"  {action_name:20s}  " +
            "  ".join(
                f"C{c}: {SUBSET_NAMES[pred_info[c][0]]:12s} {pred_info[c][1]:5.1%}"
                for c in [1, 2, 3]
            )
        )
        print(f"  +-- Saved to {action_dir}/\n")

    # -- Summary --
    acc = total_correct / total_samples if total_samples > 0 else 0
    print("=" * 65)
    print(f"  Overall cross-camera accuracy: {total_correct}/{total_samples} = {acc:.1%}")
    print("=" * 65)
    print("\n  Per-action breakdown:")
    for line in summary_lines:
        print(line)

    summary_path = out_dir / "cross_camera_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("Cross-Camera Action Recognition -- Sample Results\n")
        f.write("=" * 65 + "\n\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Overall accuracy: {total_correct}/{total_samples} = {acc:.1%}\n\n")
        for line in summary_lines:
            f.write(line + "\n")
    print(f"\n  Summary saved to {summary_path}")

    files_generated = sum(1 for _ in out_dir.rglob("*") if _.is_file())
    print(f"  Total files generated: {files_generated}")
    print("\nDone!")


if __name__ == "__main__":
    main()
