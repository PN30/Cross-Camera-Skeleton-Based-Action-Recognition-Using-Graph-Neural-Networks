# Skeleton Graph Learning for Action Recognition

This is the base project where we explored skeleton-based human action recognition using Graph Convolutional Networks. We implemented and trained two architectures:

- **STGCN** (Spatial-Temporal Graph Convolutional Network) — treats the skeleton as a fixed graph and applies spatial + temporal convolutions
- **2s-AGCN** (Two-Stream Adaptive Graph Convolutional Network) — learns the graph structure during training and uses both joint positions and bone vectors

The pretrained **2s-AGCN model** from this project is used as the backbone for our cross-camera recognition system (see the sibling `Cross-CamActionRecognition+VideoPE` folder).

## Dataset

We use the **NTU RGB+D** dataset — one of the largest skeleton-based action recognition benchmarks out there:

- **56,880** skeleton sequences
- **60** action classes
- **3** camera views (Kinect v2 depth sensors)
- Each skeleton has **25 body joints** with 3D (x, y, z) coordinates
- Up to **300 frames** per sequence

The data is stored as memory-mapped NumPy arrays (about 5.1 GB total):

```
data/ntu/
├── data.npy       # (56880, 300, 25, 3) skeleton sequences
├── labels.npy     # (56880,) action class labels
├── filenames.npy  # original NTU filename for each sample
└── meta.json      # dataset info
```

## Project Structure

```
SkeletonGraph-ActionRecognition/
├── src/
│   ├── data/                        # Dataset loaders
│   │   ├── dataset.py               # Base NTU dataset class
│   │   ├── ntu_2s_dataset.py        # Two-stream (joint + bone) dataset
│   │   ├── ntu_graph.py             # Skeleton graph definition
│   │   └── st_dataset.py            # Spatial-temporal dataset
│   ├── models/                      # Model architectures
│   │   ├── stgcn.py                 # STGCN model
│   │   ├── agcn.py                  # AGCN model
│   │   ├── stgcn_temporal.py        # STGCN with temporal focus
│   │   ├── st_agcn_block.py         # Shared building blocks
│   │   └── two_stream_agcn.py       # Two-stream wrapper
│   ├── demo_skeleton_action.py      # Skeleton visualization demo
│   ├── train_stgcn.py               # STGCN training script
│   ├── train_2s_agcn_final.py       # 2s-AGCN training script
│   ├── evaluate_2s_agcn.py          # Evaluation script
│   └── visualize_embeddings.py      # t-SNE / UMAP visualizations
├── output/
│   ├── models/
│   │   └── agcn/
│   │       └── best_model.pth       # Pretrained 60-class 2s-AGCN
│   ├── evaluation/
│   │   └── evaluation_report.txt    # Full evaluation results
│   └── animations/                  # Skeleton visualizations
├── data/                            # NTU data (not in git, ~5 GB)
├── scripts/
│   └── convert_ntu_memmap.py        # Script to convert raw skeletons to memmap
├── notebooks/                       # Jupyter notebooks for exploration
├── tests/
├── requirements.txt
├── .gitignore
└── README.md
```

## Models

### STGCN
Our first attempt — uses a fixed graph structure based on the physical skeleton connections. Works okay but can't adapt to different actions that might use non-adjacent joints together (like clapping, where both hands come together but are far apart on the skeleton graph).

### 2s-AGCN
The main model we ended up using. Two key improvements over STGCN:
1. **Adaptive graph** — the model learns additional connections beyond the physical skeleton, so joints that are physically far apart but move together can still interact
2. **Two streams** — one stream processes joint coordinates (x, y, z), the other processes bone vectors (the direction and length of each bone). Both streams vote on the final prediction.

The pretrained 60-class 2s-AGCN checkpoint is at `output/models/agcn/best_model.pth` — this is what we use as the starting point for transfer learning in the cross-camera project.

## Getting Started

### Install

```bash
pip install -r requirements.txt
```

### Training

```bash
# Train 2s-AGCN on all 60 classes
python src/train_2s_agcn_final.py

# Train STGCN
python src/train_stgcn.py
```

### Evaluation

```bash
python src/evaluate_2s_agcn.py
```

### Skeleton Demo

```bash
python src/demo_skeleton_action.py
```

This shows animated skeleton visualizations of different actions — useful for understanding what the data actually looks like.

## Requirements

- Python 3.8+
- PyTorch >= 1.9.0
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn

Full list in `requirements.txt`.

## Notes

- The `data/` folder is gitignored since it's ~5 GB. You'll need the NTU RGB+D skeleton data to run training.
- Use `scripts/convert_ntu_memmap.py` to convert raw `.skeleton` files into the memory-mapped `.npy` format.
- The pretrained weights in `output/models/` are tracked in git so the cross-camera project can use them directly.

## References

1. Yan, S., Xiong, Y., & Lin, D. *"Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition."* AAAI, 2018.
2. Shi, L., et al. *"Two-Stream Adaptive Graph Convolutional Networks for Skeleton-Based Action Recognition."* CVPR, 2019.
3. Shahroudy, A., et al. *"NTU RGB+D: A Large Scale Dataset for 3D Human Activity Analysis."* CVPR, 2016.

## License

Academic / educational use only. The NTU RGB+D dataset has its own license — check the [ROSE Lab page](https://rose1.ntu.edu.sg/dataset/actionRecognition/).
