# Architecture Doc

How our cross-camera action recognition system is put together, module by module.

---

## 1. Overall Pipeline

Here's the full flow from camera input to predicted action:

```
Webcam / Video File
      |
      v
MediaPipe Pose Estimation    (extracts 33 body landmarks per frame,
      |                       we map them down to 25 NTU-format joints)
      v
Cross-Camera Normalization   (root-center + scale + rotation alignment
      |                       so skeleton looks the same from any angle)
      v
Sliding Window Buffer        (collects 32 frames of skeleton data,
      |                       triggers model inference every 8 new frames)
      v
2s-AGCN Model                (two-stream graph neural network:
      |                       one for joint positions, one for bone vectors)
      v
Temporal Smoother            (EMA smoothing + confidence threshold
      |                       to prevent the prediction from flickering)
      v
Predicted Action             (e.g., "kicking" with 94.2% confidence)
```

---

## 2. Module Breakdown

### 2.1 Pose Estimation — `src/pose_estimation/mediapipe_extractor.py`

This is our bridge from raw video to skeleton data. We use Google's MediaPipe Pose to detect 33 body landmarks in each frame, then map them to 25 NTU joints (since our model was pretrained on NTU data).

Some details:
- We use the new MediaPipe Task API (`PoseLandmarker`) since the old `mp.solutions.pose` was removed in v0.10.32
- We get 3D world coordinates from MediaPipe and flip the Y-axis to match the NTU convention (Kinect stores Y as "up", MediaPipe uses "down")
- If a joint isn't detected, we just fill it with zeros
- The `extract_both()` method does a single detection and returns both the skeleton array AND the annotated frame, so we don't waste time running MediaPipe twice per frame

Here's a subset of how we map MediaPipe landmarks to NTU joints:

| MediaPipe ID | NTU Joint | How |
|---|---|---|
| 23 + 24 | 0: Hip Center | Midpoint of left + right hip |
| 11 + 12 | 20: Shoulder Center | Midpoint of shoulders |
| 0 | 3: Head | Nose landmark |
| 12 | 8: Right Shoulder | Direct mapping |
| 14 | 9: Right Elbow | Direct mapping |
| 16 | 10: Right Wrist | Direct mapping |

(Full mapping is in the source file if you need it.)

### 2.2 Cross-Camera Normalization — `src/normalization/cross_camera_norm.py`

The whole point of this module is to make skeletons look the same regardless of where the camera is. We do this in three steps:

**Step 1 — Root centering:** Subtract the hip center (joint 0) from all joints so the skeleton is always at the origin.

$$\mathbf{x}_j^{(t)} \leftarrow \mathbf{x}_j^{(t)} - \mathbf{x}_0^{(t)}$$

**Step 2 — Scale normalization:** Divide all coordinates by the torso length (hip to shoulders) so everyone is the same "size":

$$\mathbf{x}_j^{(t)} \leftarrow \frac{\mathbf{x}_j^{(t)}}{d_{\text{torso}}}$$

where $d_{\text{torso}} = \|\mathbf{x}_{20} - \mathbf{x}_0\|_2$ (we use the median across frames for stability).

**Step 3 — Y-axis rotation alignment:** Rotate the skeleton around the vertical axis so the shoulders always face the same direction:

$$\mathbf{x}_j \leftarrow R_y(\theta) \cdot \mathbf{x}_j$$

where $\theta = \text{atan2}(s_z^R - s_z^L,\ s_x^R - s_x^L)$ from the shoulder positions.

**Important note:** During training, we only used step 1 (root centering). The pretrained model's BatchNorm layers already handle scale and rotation to some extent, and we found that applying full normalization actually hurt accuracy (dropped from ~88% to ~15% because it changed the feature distribution too much). The full pipeline is there for inference/visualization though.

### 2.3 Data Pipeline — `src/data/`

**`graph.py`** — Defines the NTU skeleton as a graph: 25 joints (nodes) connected by 24 bones (edges). We use a K=3 spatial partitioning strategy for the adjacency matrix (same as the original 2s-AGCN paper), with normalization:

$$\hat{A}_k = \Lambda_k^{-1/2} A_k \Lambda_k^{-1/2}$$

**`ntu_subset.py`** — Handles loading our 10-class subset from the full NTU dataset (56,880 → ~9,480 samples). Remaps the original labels [0, 6, 8, 9, 10, 23, 24, 27, 31, 50] to [0..9]. Also implements the standard cross-subject and cross-view train/test splits.

**`augmentation.py`** — Data augmentation during training:
- Random scale jitter (0.9x to 1.1x)
- Small Gaussian noise on joints (σ = 0.01)
- Random temporal cropping and resizing
- Random joint dropout (5% chance per joint)

### 2.4 Model — `src/models/agcn.py`

We use a **Two-Stream Adaptive Graph Convolutional Network (2s-AGCN)**. The idea is to have two separate GCN streams — one processes joint coordinates (x, y, z) and the other processes bone vectors (the difference between connected joints). The two streams vote on the final prediction.

Each stream has this structure:

```
Input: (batch, 3, 64, 25, 1)     [channels=xyz, frames=64, joints=25]
    |
    v
STGCNBlock(3 → 64)               Spatial graph conv + temporal conv
STGCNBlock(64 → 64)
STGCNBlock(64 → 128, stride=2)   Temporal resolution halved
STGCNBlock(128 → 256, stride=2)  Halved again
    |
    v
Global Average Pooling → (batch, 256)
    |
Dropout(0.5)
    |
FC(256 → 10)
```

What makes it "adaptive" is that the graph structure isn't fixed — the model learns which joints should be connected:

$$\mathbf{A}_{\text{adaptive}} = \mathbf{A}_{\text{physical}} + \mathbf{B} + \text{softmax}(\mathbf{C}^T \mathbf{C})$$

where $\mathbf{A}_{\text{physical}}$ is the fixed skeleton graph, $\mathbf{B}$ is a learnable bias, and $\text{softmax}(\mathbf{C}^T \mathbf{C})$ is a data-dependent attention matrix.

For the final prediction, we just add the logits from both streams together (score-level fusion).

**Transfer learning** — We start from 60-class pretrained weights, drop the old FC layer, and add a new 10-class one. Helper functions: `load_pretrained_60cls()`, `freeze_backbone()`, `unfreeze_all()`.

### 2.5 Training — `src/training/train.py`

We train in two phases to avoid destroying the pretrained features:

| Phase | Epochs | What happens | Learning rate |
|---|---|---|---|
| 1 | 1–10 | Only the FC layer trains, backbone is frozen | 0.001 |
| 2 | 11–60 | Everything trains with cosine annealing schedule | 0.001 → 0 |

Other settings:
- Loss: CrossEntropy with label smoothing (0.1)
- Optimizer: SGD, momentum 0.9, weight decay 0.0005
- Dropout: 0.5 before the final FC layer
- Early stopping if val accuracy doesn't improve for 15 epochs
- Best model checkpoint saved automatically

Training took about 5 minutes on our RTX 3060 Laptop GPU.

### 2.6 Temporal Smoothing — `src/temporal/prediction_smoother.py`

Without this, the real-time demo would show a different action every frame. We smooth things out in three layers:

1. **Sliding window** — We keep a buffer of 32 frames and run inference every 8 new frames. The buffer starts giving predictions when it's half full (16 frames), zero-padding the rest.

2. **EMA (Exponential Moving Average)** — We smooth the softmax scores over time:

$$\bar{p}_t = \alpha \cdot p_t + (1 - \alpha) \cdot \bar{p}_{t-1} \quad (\alpha = 0.5)$$

If the max confidence is below 25%, we just show "Unknown" instead of guessing.

3. **Action stabilizer** — Even after EMA, the label can still bounce around. The stabilizer holds onto the current prediction for at least 8 frames and only switches if the new action has higher confidence than the current one by at least 0.1.

### 2.7 Evaluation — `src/evaluation/evaluate.py`

Our evaluation script computes everything we need for reporting results:

| What | Details |
|---|---|
| Cross-Subject Accuracy | Standard NTU protocol (split by performer ID) |
| Cross-View Accuracy | Train on cameras 1+2, test on camera 3 |
| Per-Class Metrics | Precision, recall, F1 for each of our 10 classes |
| Confusion Matrix | Normalized heatmap saved as PNG |
| Temporal Stability | How often consecutive frames get different labels (flip rate) |
| Rotation Robustness | We synthetically rotate test skeletons 0°–180° and measure accuracy drop |

---

## 3. Tensor Shapes (Data Flow)

If you're debugging or extending the code, here's what the data looks like at each stage:

| Stage | Shape | Notes |
|---|---|---|
| Raw video frame | (H, W, 3) | BGR, uint8 |
| MediaPipe landmarks | (33, 4) | x, y, z, visibility |
| After NTU mapping | (25, 3) | x, y, z |
| Sliding window | (32, 25, 3) | 32 frames of skeleton |
| Model input (joint stream) | (1, 3, 32, 25, 1) | batch, channels, time, joints, persons |
| Model input (bone stream) | (1, 3, 32, 25, 1) | Computed as difference between connected joints |
| After global avg pool | (1, 256) | Feature vector per stream |
| Logits | (1, 10) | Raw 10-class scores |
| After softmax + EMA | (10,) | Smoothed probabilities |
| Final output | int | Class index (0–9) |

---

## 4. Design Decisions

Some choices we made and why:

1. **No data duplication** — The NTU data lives in the sibling project folder. We just point to it via config paths instead of copying 5 GB of data.
2. **Root centering only during training** — We tried full normalization but it broke the pretrained features. Root centering was enough.
3. **Modular code** — Each component (normalization, pose estimation, model, etc.) is in its own module so we can swap things out easily.
4. **Score-level fusion** — Simpler than feature-level fusion and works well enough for our use case.
5. **MediaPipe for real-time** — It's fast (~30 FPS), free, and works on CPU. Good enough for a demo even though Kinect data is more accurate.
6. **Transfer learning from 60 classes** — We only need 10 classes, but starting from scratch would give much worse results. The pretrained model already knows what a "skeleton doing stuff" looks like.
