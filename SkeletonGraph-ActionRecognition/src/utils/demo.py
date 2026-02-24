"""
2s-AGCN Skeleton Action Recognition Demo
-----------------------------------------
Clean, stable visualization with:
  - GLOBAL normalization (single scale for entire clip = no jitter)
  - Temporal smoothing (gentle low-pass on joint positions)
  - Minimal, modern visual style
"""

import os
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import warnings
warnings.filterwarnings('ignore')

# ===================== CONFIG =====================
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH   = "./output/models/agcn/best_model.pth"
DATA_DIR    = "./data/ntu"
NUM_FRAMES  = 64
NUM_SAMPLES = 5
FPS         = 8           # smooth, easy to follow
SMOOTH_W    = 3           # temporal smoothing window (odd number)
VIEW_YAW    = 25         # degrees rotation around vertical axis (3/4 view)
VIEW_PITCH  = 10         # degrees slight downward tilt

# ===================== NTU 25 JOINTS =====================
JOINT_NAMES = [
    "base_spine",  "mid_spine",   "neck",        "head",         #  0- 3
    "l_shoulder",  "l_elbow",     "l_wrist",     "l_hand",       #  4- 7
    "r_shoulder",  "r_elbow",     "r_wrist",     "r_hand",       #  8-11
    "l_hip",       "l_knee",      "l_ankle",     "l_foot",       # 12-15
    "r_hip",       "r_knee",      "r_ankle",     "r_foot",       # 16-19
    "spine_shoulder", "l_handtip", "l_thumb",                    # 20-22
    "r_handtip",   "r_thumb",                                    # 23-24
]

NTU_ACTION_NAMES = {
    0: "drink water", 1: "eat meal", 2: "eat snack", 3: "brush teeth",
    4: "brush hair", 5: "drop", 6: "pickup", 7: "throw", 8: "sit down",
    9: "stand up", 10: "clapping", 11: "reading", 12: "writing",
    13: "tear up paper", 14: "wear jacket", 15: "take off jacket",
    16: "wear a shoe", 17: "take off a shoe", 18: "wear on glasses",
    19: "take off glasses", 20: "put on a hat", 21: "take off a hat",
    22: "cheer up", 23: "hand waving", 24: "kicking something",
    25: "reach into pocket", 26: "hopping", 27: "jump up",
    28: "make a phone call", 29: "playing with phone", 30: "typing",
    31: "pointing", 32: "taking a selfie", 33: "check time",
    34: "rub two hands together", 35: "nod head", 36: "shake head",
    37: "wipe face", 38: "salute", 39: "put palms together",
    40: "open a book", 41: "close a book", 42: "put on a backpack",
    43: "take off a backpack", 44: "throw from bottom up",
    45: "play with a yo-yo", 46: "play a game",
    47: "cross hands in front", 48: "sneeze/cough", 49: "staggering",
    50: "falling", 51: "touch pocket", 52: "playing with phone",
    53: "pushing", 54: "pulling", 55: "dabbing", 56: "fan self",
    57: "punch", 58: "kick", 59: "cracking knuckles",
}

# ===================== SKELETON TOPOLOGY =====================
# (joint_a, joint_b, body_part_key)
BONES = [
    # Torso + Head
    (0,  1,  "torso"), (1,  20, "torso"), (20, 2,  "torso"), (2,  3, "torso"),
    # Left arm
    (20, 4,  "l_arm"), (4,  5,  "l_arm"), (5,  6,  "l_arm"),
    (6,  7,  "l_arm"), (7, 21,  "l_arm"), (7, 22,  "l_arm"),
    # Right arm
    (20, 8,  "r_arm"), (8,  9,  "r_arm"), (9, 10,  "r_arm"),
    (10, 11, "r_arm"), (11, 23, "r_arm"), (11, 24, "r_arm"),
    # Left leg
    (0, 12,  "l_leg"), (12, 13, "l_leg"), (13, 14, "l_leg"), (14, 15, "l_leg"),
    # Right leg
    (0, 16,  "r_leg"), (16, 17, "r_leg"), (17, 18, "r_leg"), (18, 19, "r_leg"),
]

PART_STYLE = {
    #              line_color   joint_color
    "torso": ("#E8E8E8",  "#FFFFFF"),
    "l_arm": ("#5DADE2",  "#5DADE2"),
    "r_arm": ("#EC7063",  "#EC7063"),
    "l_leg": ("#58D68D",  "#58D68D"),
    "r_leg": ("#BB8FCE",  "#BB8FCE"),
}

# Which joints belong to each part (for dot coloring)
JOINT_PART = {}
for ja, jb, part in BONES:
    JOINT_PART.setdefault(ja, part)
    JOINT_PART.setdefault(jb, part)

# Large labeled joints
LABEL_JOINTS = {3: "Head", 7: "L.Hand", 11: "R.Hand", 15: "L.Foot", 19: "R.Foot"}
# Tiny fingertip joints (skip labels, small dots)
FINGERTIPS = {21, 22, 23, 24}

# ===================== HELPERS =====================

def temporal_smooth(frames_2d, window=3):
    """Simple moving-average smoothing along time axis.
    frames_2d : (T, 25, 2)
    """
    if window < 2:
        return frames_2d
    T = frames_2d.shape[0]
    out = frames_2d.copy()
    hw = window // 2
    for t in range(T):
        lo = max(0, t - hw)
        hi = min(T, t + hw + 1)
        out[t] = frames_2d[lo:hi].mean(axis=0)
    return out


def project_3d_to_2d(xyz):
    """Rotate 3D skeleton for a natural 3/4 view, then project to 2D.

    Pure frontal (X,Y) throws away depth — sitting looks like standing,
    legs overlap, forward reaches are invisible.  A small yaw + pitch
    rotation makes all these motions clearly visible.

    xyz : (..., 3)  raw Kinect coordinates (X right, Y up, Z away)
    Returns (..., 2)  projected (screen_x, screen_y)
    """
    yaw   = np.radians(VIEW_YAW)
    pitch = np.radians(VIEW_PITCH)

    # Rotation around Y-axis (yaw) — creates side-view component
    cy, sy = np.cos(yaw), np.sin(yaw)
    x  = xyz[..., 0] * cy + xyz[..., 2] * sy
    y  = xyz[..., 1]
    z  = -xyz[..., 0] * sy + xyz[..., 2] * cy

    # Rotation around X-axis (pitch) — slight top-down tilt
    cp, sp = np.cos(pitch), np.sin(pitch)
    y2 = y * cp - z * sp
    # x stays the same after X-axis rotation

    return np.stack([x, y2], axis=-1)


def prepare_clip(joint_tensor):
    """Convert model tensor (3, T, 25) -> smooth, globally-normalized (T, 25, 2).

    Key idea: compute ONE scale factor for the whole clip so proportions
    stay rock-steady across frames.
    """
    # joint_tensor: (3, T, 25)  C=xyz, T=frames, V=joints
    arr = joint_tensor.cpu().numpy()              # (3, T, 25)
    arr = np.transpose(arr, (1, 2, 0))            # (T, 25, 3)
    T, V = arr.shape[0], arr.shape[1]

    # ---- Replace NaN / all-zero frames with neighbor copy ----
    for t in range(T):
        if np.all(arr[t] == 0) or np.any(np.isnan(arr[t])):
            src = max(0, t - 1)
            arr[t] = arr[src]
    arr = np.nan_to_num(arr)

    # ---- Center at base_spine (joint 0) in full 3D BEFORE rotation ----
    centers = arr[:, 0:1, :].copy()               # (T, 1, 3)
    arr = arr - centers

    # ---- Project to 2D with 3/4 perspective view ----
    pts = project_3d_to_2d(arr)                   # (T, 25, 2)

    # ---- Global scale: one value for the ENTIRE clip ----
    all_dists = np.linalg.norm(pts.reshape(-1, 2), axis=1)
    valid = all_dists[all_dists > 0.001]
    if len(valid) > 0:
        scale = float(np.percentile(valid, 95))
    else:
        scale = 1.0
    scale = max(scale, 0.05)
    pts = pts / scale

    # ---- Temporal smoothing ----
    pts = temporal_smooth(pts, window=SMOOTH_W)

    return pts   # (T, 25, 2)


# ===================== LOAD MODULES =====================
print("\n" + "=" * 56)
print("  2s-AGCN  Skeleton Action Recognition Demo")
print("=" * 56)

try:
    from src.data.ntu_2s_dataset import NTU_2S_AGCN_Dataset
    from src.data.ntu_graph import NTUGraph
    from src.models.agcn import TwoStreamAGCN
    print("[OK] Modules loaded")
except Exception as e:
    print(f"[ERR] {e}"); sys.exit(1)

# ===================== LOAD DATA =====================
try:
    print("[..] Loading dataset ...")
    dataset = NTU_2S_AGCN_Dataset(DATA_DIR, num_frames=NUM_FRAMES)
    print(f"[OK] {len(dataset):,} samples")
except Exception as e:
    print(f"[ERR] {e}"); sys.exit(1)

# ===================== LOAD MODEL =====================
try:
    print("[..] Loading model ...")
    graph = NTUGraph()
    A = torch.tensor(graph.A, dtype=torch.float32, requires_grad=False)
    model = TwoStreamAGCN(num_classes=60, A_joint=A, A_bone=A).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    sd = ckpt.get("model", ckpt.get("state_dict", ckpt))
    model.load_state_dict(sd, strict=False)
    model.eval()
    print("[OK] Model ready")
except Exception as e:
    print(f"[ERR] {e}"); sys.exit(1)

# ===================== GENERATE =====================
print(f"\n[..] Rendering {NUM_SAMPLES} clips @ {FPS} fps ...\n")
os.makedirs("./output/animations", exist_ok=True)

results = []

for si in range(NUM_SAMPLES):
    try:
        idx = np.random.randint(len(dataset))
        joint, bone, gt_label = dataset[idx]
        gt_id = int(gt_label.item())
        gt_name = NTU_ACTION_NAMES.get(gt_id, f"class_{gt_id}")

        # --- inference ---
        with torch.no_grad():
            logits = model(joint.unsqueeze(0).to(DEVICE),
                           bone.unsqueeze(0).to(DEVICE))
            probs = torch.softmax(logits, dim=1)
            pred_id = probs.argmax(1).item()
            conf = probs[0, pred_id].item() * 100
        pred_name = NTU_ACTION_NAMES.get(pred_id, f"class_{pred_id}")
        ok = pred_id == gt_id
        results.append(dict(gt=gt_name, pred=pred_name, conf=conf, ok=ok))

        tag = "OK" if ok else "MISS"
        print(f"  [{si+1}/{NUM_SAMPLES}]  GT: {gt_name:<22s}  "
              f"Pred: {pred_name:<22s}  {conf:5.1f}%  {tag}")

        # --- prepare 2-D clip ---
        clip = prepare_clip(joint)   # (T, 25, 2)
        T = clip.shape[0]

        # compute tight axis limits once
        xmin, xmax = clip[:, :, 0].min(), clip[:, :, 0].max()
        ymin, ymax = clip[:, :, 1].min(), clip[:, :, 1].max()
        pad = 0.35
        xlo, xhi = xmin - pad, xmax + pad
        ylo, yhi = ymin - pad, ymax + pad
        # enforce minimum square-ish aspect
        xspan = xhi - xlo
        yspan = yhi - ylo
        if xspan < yspan * 0.6:
            extra = yspan * 0.6 - xspan
            xlo -= extra / 2; xhi += extra / 2
        if yspan < xspan * 0.6:
            extra = xspan * 0.6 - yspan
            ylo -= extra / 2; yhi += extra / 2

        # ===================== FIGURE =====================
        fig = plt.figure(figsize=(10, 7), dpi=100)
        fig.patch.set_facecolor("#0D1117")

        # skeleton axes (main area)
        ax = fig.add_axes([0.05, 0.10, 0.62, 0.78])
        ax.set_facecolor("#0D1117")

        # title
        fig.text(0.36, 0.95, gt_name.upper(),
                 fontsize=20, fontweight="bold", color="white",
                 ha="center", family="sans-serif")
        fig.text(0.36, 0.915, f"sample #{idx}",
                 fontsize=9, color="#6E7681", ha="center", family="monospace")

        # --- right-side info panel ---
        px = 0.78  # center x of right panel

        fig.text(px, 0.87, "PREDICTION", fontsize=9, color="#6E7681",
                 fontweight="bold", ha="center", family="sans-serif")
        fig.text(px, 0.81, pred_name.upper(), fontsize=13, color="white",
                 fontweight="bold", ha="center", family="sans-serif",
                 bbox=dict(boxstyle="round,pad=0.5", fc="#161B22",
                           ec="#30363D", lw=1))
        fig.text(px, 0.76, f"{conf:.1f}%", fontsize=10,
                 color="#8B949E", ha="center", family="monospace")

        rc = "#3FB950" if ok else "#F85149"
        fig.text(px, 0.68, "CORRECT" if ok else "WRONG",
                 fontsize=12, fontweight="bold", color="#0D1117",
                 ha="center", family="sans-serif",
                 bbox=dict(boxstyle="round,pad=0.4", fc=rc, ec=rc, lw=1.5))

        # body-part legend
        fig.text(px, 0.56, "BODY PARTS", fontsize=8, color="#6E7681",
                 fontweight="bold", ha="center", family="sans-serif")
        legend_items = [("Torso", "torso"), ("L Arm", "l_arm"),
                        ("R Arm", "r_arm"), ("L Leg", "l_leg"), ("R Leg", "r_leg")]
        for li, (lbl, key) in enumerate(legend_items):
            y = 0.52 - li * 0.035
            c = PART_STYLE[key][0]
            fig.text(px - 0.06, y, "---", fontsize=10, color=c,
                     fontweight="bold", family="monospace")
            fig.text(px - 0.02, y, lbl, fontsize=8, color="#C9D1D9",
                     family="sans-serif")

        # model card
        fig.text(px, 0.28,
                 "Model   2s-AGCN\nData    NTU RGB+D\nClasses 60\n"
                 f"Frames  {NUM_FRAMES}",
                 fontsize=8, color="#6E7681", family="monospace",
                 ha="center", va="top",
                 bbox=dict(boxstyle="round,pad=0.5", fc="#161B22",
                           ec="#21262D", lw=1))

        # frame counter text
        ftxt = fig.text(px, 0.08, "", fontsize=10, color="#58A6FF",
                        family="monospace", fontweight="bold", ha="center")

        # ===================== ANIMATE =====================
        def animate(t):
            ax.clear()
            ax.set_facecolor("#0D1117")
            ax.set_xlim(xlo, xhi)
            ax.set_ylim(ylo, yhi)
            ax.set_aspect("equal")
            ax.axis("off")

            if t >= T:
                return

            pts = clip[t]  # (25, 2)

            # --- faint floor line at foot level ---
            foot_y = min(pts[15, 1], pts[19, 1])
            ax.axhline(y=foot_y - 0.06, color="#21262D", lw=1, alpha=0.5)

            # --- draw bones ---
            for ja, jb, part in BONES:
                pa, pb = pts[ja], pts[jb]
                lc, _ = PART_STYLE[part]
                # thin glow
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]],
                        color=lc, lw=5, alpha=0.10,
                        solid_capstyle="round", zorder=1)
                # main line
                ax.plot([pa[0], pb[0]], [pa[1], pb[1]],
                        color=lc, lw=2.5, alpha=0.9,
                        solid_capstyle="round", zorder=2)

            # --- draw joints ---
            for j in range(25):
                x, y = pts[j]
                part = JOINT_PART.get(j, "torso")
                _, jc = PART_STYLE[part]

                if j in FINGERTIPS:
                    ax.plot(x, y, 'o', color=jc, ms=3, alpha=0.5, zorder=3)
                elif j in LABEL_JOINTS:
                    ax.plot(x, y, 'o', color=jc, ms=8,
                            markeredgecolor="white", markeredgewidth=1.2,
                            zorder=4)
                    ax.annotate(LABEL_JOINTS[j], (x, y),
                                textcoords="offset points",
                                xytext=(8, 6), fontsize=7,
                                color="#D0D0D0", fontweight="bold",
                                family="sans-serif", zorder=5)
                else:
                    ax.plot(x, y, 'o', color=jc, ms=5,
                            markeredgecolor="#444", markeredgewidth=0.5,
                            alpha=0.85, zorder=3)

            # frame counter
            filled = int(16 * (t + 1) / T)
            bar = "|" * filled + "." * (16 - filled)
            ftxt.set_text(f"Frame {t+1:02d}/{T}  [{bar}]")

        ani = FuncAnimation(fig, animate, frames=T,
                            interval=int(1000 / FPS),
                            repeat=True, repeat_delay=1500, blit=False)

        fname = (f"./output/animations/"
                 f"action_{si+1:02d}_{pred_id:02d}_{gt_name.replace(' ','_')}.gif")
        ani.save(fname, writer=PillowWriter(fps=FPS))
        print(f"           -> {os.path.basename(fname)}")

        plt.close(fig)

    except Exception as e:
        print(f"  [ERR] {e}")
        import traceback; traceback.print_exc()

# ===================== SUMMARY =====================
print("\n" + "=" * 56)
correct = sum(r['ok'] for r in results)
print(f"  Accuracy: {correct}/{len(results)}  "
      f"({100*correct/max(len(results),1):.0f}%)")
print(f"  GIFs  -> ./output/animations/")
print("=" * 56 + "\n")
