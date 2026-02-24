# Cross-Camera Skeleton-Based Action Recognition with Video Pose Estimation

> **Course Project** — Skeleton-based human action recognition that works across different camera viewpoints using graph neural networks and real-time pose estimation.

We built a system that can recognize 10 human actions from skeleton data captured by multiple cameras. The core idea is to use a **Two-Stream Adaptive Graph Convolutional Network (2s-AGCN)** pretrained on 60 action classes and fine-tune it on our 10-class subset, while handling the camera viewpoint problem through normalization.

For real-time inference, we use **Google MediaPipe** to extract skeleton keypoints from a webcam feed, map them to the NTU joint format, and run the model on a sliding window of frames.

---

## How It Works

```
Webcam / Video
      |
      v
 MediaPipe Pose          Extracts 33 body landmarks from each video frame
      |                   and maps them to 25 NTU-format skeleton joints
      v
 Cross-Camera             Root-centering + scale normalization + rotation
 Normalization            alignment so the skeleton looks the same
      |                   regardless of where the camera is
      v
 Sliding Window           Collects 32 frames (~1 second) of skeleton data
 Buffer                   and triggers inference every 8 new frames
      |
      v
 2s-AGCN Model            Two-stream GCN: one stream for joint positions,
 (fine-tuned)             one for bone vectors. Outputs 10-class scores.
      |
      v
 Temporal Smoother        Smooths predictions over time using EMA so the
                          displayed action doesn't flicker
      |
      v
 Predicted Action         e.g., "kicking (94.2%)"
```

## Actions We Recognize

We picked 10 actions from the NTU RGB+D dataset that are visually distinct and relevant for real-world applications:

| # | NTU ID | Action | Why we picked it |
|---|--------|--------|------------------|
| 0 | A001 | Drink water | Common daily activity, subtle upper-body motion |
| 1 | A007 | Pick up | Involves bending — tests full-body tracking |
| 2 | A009 | Sit down | Posture change — useful for monitoring |
| 3 | A010 | Stand up | Opposite of sit down — tests distinction |
| 4 | A011 | Clapping | Repetitive hand motion |
| 5 | A024 | Hand waving | Common gesture, easy to test with webcam |
| 6 | A025 | Kicking | Full-body action with leg movement |
| 7 | A028 | Jump up | Vertical whole-body motion |
| 8 | A032 | Pointing | Single-arm gesture |
| 9 | A051 | Falling | Safety-critical action |

## Our Results

We evaluated on the standard NTU RGB+D protocols:

| Metric | Accuracy |
|--------|----------|
| **Cross-Subject** (different people in train vs test) | **88.36%** |
| **Cross-View** (train on cameras 1+2, test on camera 3) | **94.02%** |

Per-class breakdown (cross-subject):

| Action | Precision | Recall | F1 |
|--------|-----------|--------|-----|
| Drink water | 0.87 | 0.92 | 0.89 |
| Pick up | 0.97 | 0.97 | 0.97 |
| Sit down | 0.97 | 0.96 | 0.97 |
| Stand up | 0.88 | 0.71 | 0.79 |
| Clapping | 0.79 | 0.91 | 0.85 |
| Hand waving | 0.83 | 0.83 | 0.83 |
| Kicking | 0.87 | 0.95 | 0.91 |
| Jump up | 0.89 | 0.86 | 0.88 |
| Pointing | 0.95 | 0.92 | 0.94 |
| Falling | 0.83 | 0.80 | 0.81 |

We also generated cross-camera sample visualizations — see `output/samples/` for animated skeleton GIFs showing the same action captured from 3 different Kinect cameras simultaneously.

## Project Structure

```
Cross-CamActionRecognition+VideoPE/
├── configs/
│   └── default.yaml                # All hyperparameters and paths
├── scripts/
│   ├── train.py                    # Run this to train
│   ├── evaluate.py                 # Run this to evaluate
│   ├── run_realtime.py             # Run this for webcam demo
│   └── generate_samples.py         # Generate cross-camera visualizations
├── src/
│   ├── data/
│   │   ├── graph.py                # NTU skeleton graph adjacency matrix
│   │   ├── ntu_subset.py           # 10-class dataset loader + splits
│   │   └── augmentation.py         # Data augmentation (rotation, noise, etc.)
│   ├── models/
│   │   └── agcn.py                 # 2s-AGCN model + transfer learning helpers
│   ├── normalization/
│   │   └── cross_camera_norm.py    # Root-center + scale + rotation alignment
│   ├── pose_estimation/
│   │   └── mediapipe_extractor.py  # MediaPipe -> NTU-25 joint mapping
│   ├── temporal/
│   │   └── prediction_smoother.py  # EMA smoothing + confidence gating
│   ├── training/
│   │   └── train.py                # Two-phase transfer learning trainer
│   ├── evaluation/
│   │   └── evaluate.py             # Full evaluation suite
│   └── pipeline/
│       └── realtime_pipeline.py    # End-to-end real-time webcam pipeline
├── models/
│   └── pose_landmarker_full.task   # MediaPipe model file (downloaded)
├── output/
│   ├── models/                     # Trained model checkpoints
│   ├── evaluation/                 # Evaluation report + plots
│   ├── samples/                    # Cross-camera visualization outputs
│   └── logs/                       # Training logs
├── docs/
│   └── architecture.md             # Detailed technical documentation
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### What You Need

- Python 3.9+
- An NVIDIA GPU with CUDA (training takes ~5 min on a laptop GPU; CPU works but is slow)
- A webcam (for the real-time demo)

### Installation

```bash
cd Cross-CamActionRecognition+VideoPE
pip install -r requirements.txt
```

### Dataset

We use the NTU RGB+D skeleton dataset (56,880 samples, 60 classes, 3 camera views). The data lives in the sibling project folder — no need to copy anything:

```
SkeletonGraphLearning/
├── SkeletonGraph-ActionRecognition/     <-- Has the NTU data + pretrained weights
│   ├── data/ntu/
│   │   ├── data.npy       (56880 x 300 x 25 x 3, ~5.1 GB memmap)
│   │   ├── labels.npy
│   │   └── filenames.npy
│   └── output/models/agcn/best_model.pth   <-- Pretrained 60-class 2s-AGCN
│
└── Cross-CamActionRecognition+VideoPE/  <-- This project
```

Paths are configured in `configs/default.yaml` — just update them if your folder layout is different.

---

## How to Run

### 1. Training

```bash
python scripts/train.py
```

This runs a two-phase transfer learning process:
- **Phase 1** (epochs 1-10): We freeze the pretrained backbone and only train the new 10-class FC layer. This lets the model adapt its output without messing up the learned features.
- **Phase 2** (epochs 11-60): We unfreeze everything and fine-tune the whole network with a lower learning rate (cosine annealing schedule).

Training takes about 5 minutes on an RTX 3060 Laptop GPU. The best model is saved automatically to `output/models/best_model.pth`.

### 2. Evaluation

```bash
python scripts/evaluate.py
```

This produces:
- Cross-subject and cross-view accuracy numbers
- Per-class precision, recall, and F1 scores
- Confusion matrix heatmaps (saved as PNG)
- Temporal stability analysis (how often predictions flicker)
- Rotation robustness curve (accuracy vs. synthetic camera rotation)
- Text report saved to `output/evaluation/evaluation_report.txt`

### 3. Real-Time Webcam Demo

```bash
python scripts/run_realtime.py
```

Opens a fullscreen window with your webcam feed, skeleton overlay, and live action predictions. Press **Q** to quit.

You can also run on a video file:
```bash
python scripts/run_realtime.py --source path/to/video.mp4
```

### 4. Generate Cross-Camera Visualizations

```bash
python scripts/generate_samples.py --num-actions 10
```

This picks the **same performance** from all 3 Kinect cameras (same person, same take) and generates skeleton GIFs and comparison images for each action. Output goes to `output/samples/`.

---

## Technical Details

### Cross-Camera Normalization

The main challenge is that the same action looks different from different cameras. We handle this with a 3-step normalization pipeline:

1. **Root centering** — Shift all joints so the hip center (joint 0) is at the origin
2. **Scale normalization** — Divide by torso length (hip to neck distance) so all skeletons are the same "size"
3. **Y-axis rotation alignment** — Rotate around the vertical axis so the shoulder line always faces the same way

For training, we only use root centering (step 1) since the pretrained model already learned scale/rotation invariance through its BatchNorm layers. The full pipeline is available for inference.

### Transfer Learning

We start with a 60-class 2s-AGCN pretrained on the full NTU RGB+D dataset and adapt it to our 10 classes:

- Replace the final FC layer (256 → 10 instead of 256 → 60)
- Phase 1: Freeze backbone, LR = 0.001, 10 epochs
- Phase 2: Unfreeze all, LR = 0.001 with cosine decay, weight decay = 0.0005
- Dropout(0.5) before FC to prevent overfitting
- Label smoothing = 0.1

### Temporal Smoothing (Real-Time)

Raw per-frame predictions are noisy, so we smooth them:

- **Sliding window buffer**: Collects 32 frames, runs inference every 8 frames
- **EMA smoothing**: Exponential moving average (α=0.5) on softmax scores
- **Confidence gating**: Only show predictions above 25% confidence
- **Action stabilizer**: Holds the current prediction for at least 8 frames before switching

### Evaluation Protocols

| Protocol | Train Set | Test Set |
|----------|-----------|----------|
| Cross-Subject | 20 specific subjects | Remaining subjects |
| Cross-View | Cameras 1 + 2 | Camera 3 only |

These follow the standard NTU RGB+D evaluation protocol from the original dataset paper.

---

## References

1. Shi, L., et al. *"Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition."* CVPR, 2019.
2. Shahroudy, A., et al. *"NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis."* CVPR, 2016.
3. Lugaresi, C., et al. *"MediaPipe: A Framework for Building Perception Pipelines."* arXiv, 2019.

---

## License

This project is for academic/educational use only. The NTU RGB+D dataset has its own license — see the [ROSE Lab website](https://rose1.ntu.edu.sg/dataset/actionRecognition/) for details.
