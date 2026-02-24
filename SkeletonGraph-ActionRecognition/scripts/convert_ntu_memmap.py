#!/usr/bin/env python3
"""
Convert a directory of NTU .skeleton files into on-disk numpy memmap + label files.

Outputs (in out_dir):
  - data.npy          # memmap of shape (N, maxT, 25, 3) dtype=float32
  - labels.npy        # shape (N,) dtype=int64
  - filenames.npy     # shape (N,) dtype=object (strings)
  - meta.json         # small metadata (N, maxT, J)

Usage (PowerShell / Anaconda Prompt):
  python scripts/convert_ntu_memmap.py --raw_dir ./data/ntu/raw_skeletons --out_dir ./data/ntu --overwrite
"""
import os
import json
import argparse
from typing import Tuple, List
import numpy as np
import sys

J = 25  # NTU joints

def read_num_frames(path: str) -> int:
    """Fast: read only first line which holds num_frames (NTU .skeleton)."""
    with open(path, 'r', errors='ignore') as f:
        first = f.readline()
        try:
            return int(first.strip())
        except Exception:
            # fallback: parse full file
            lines = [l for l in open(path, 'r', errors='ignore').read().splitlines() if l.strip()]
            if not lines:
                return 0
            try:
                return int(lines[0].strip())
            except Exception:
                return 0

def parse_skeleton_file(path: str) -> np.ndarray:
    """
    Parse a full NTU .skeleton file into array of shape (T, M, J, 3).
    If parsing fails, returns np.zeros((0,1,J,3), dtype=float32).
    """
    try:
        with open(path, 'r', errors='ignore') as f:
            lines = f.read().splitlines()
    except Exception:
        return np.zeros((0,1,J,3), dtype=np.float32)
    if not lines:
        return np.zeros((0,1,J,3), dtype=np.float32)
    idx = 0
    try:
        num_frames = int(lines[idx].strip()); idx += 1
    except Exception:
        return np.zeros((0,1,J,3), dtype=np.float32)
    frames: List[List[np.ndarray]] = []
    max_bodies = 0
    for _ in range(num_frames):
        if idx >= len(lines):
            break
        try:
            body_count = int(lines[idx].strip()); idx += 1
        except Exception:
            body_count = 0
            idx += 1
        bodies = []
        for _ in range(body_count):
            # skip body info line
            if idx >= len(lines):
                break
            _ = lines[idx].strip(); idx += 1
            if idx >= len(lines):
                break
            try:
                joint_count = int(lines[idx].strip()); idx += 1
            except Exception:
                joint_count = 0
                idx += 1
            joints = []
            for _ in range(joint_count):
                if idx >= len(lines):
                    break
                parts = lines[idx].strip().split(); idx += 1
                if len(parts) >= 3:
                    try:
                        x = float(parts[0]); y = float(parts[1]); z = float(parts[2])
                        joints.append([x, y, z])
                    except Exception:
                        joints.append([0.0, 0.0, 0.0])
                else:
                    joints.append([0.0, 0.0, 0.0])
            bodies.append(np.array(joints, dtype=np.float32))
        frames.append(bodies)
        if body_count > max_bodies:
            max_bodies = body_count
    M = max(1, max_bodies)
    T = len(frames)
    data = np.zeros((T, M, J, 3), dtype=np.float32)
    for t in range(T):
        for m, body in enumerate(frames[t]):
            if body.shape[0] >= J:
                data[t, m, :J, :] = body[:J, :3]
            else:
                data[t, m, :body.shape[0], :] = body
    return data

def primary_body_select(arr: np.ndarray) -> np.ndarray:
    """
    Given arr shape (T, M, J, 3), select primary body index via motion heuristic:
    compute per-body variance across time and choose argmax. Returns (T, J, 3).
    """
    T, M, J_, C = arr.shape
    if M == 1:
        return arr[:,0,:,:]
    # reshape to (T, M, J*C) then var over time -> (M,)
    resh = arr.reshape(T, M, -1)
    scores = resh.var(axis=0).sum(axis=1)
    idx = int(np.argmax(scores))
    return arr[:, idx, :, :]

def filename_to_label(fname: str) -> int:
    """
    Extract label from filename pattern SxxxCxxxPxxxRxxxAyyy.skeleton -> returns yyy-1 (0-based).
    Fallback 0 if parse fails.
    """
    base = os.path.basename(fname)
    # find 'A' token
    try:
        if 'A' in base:
            # token after last 'A' until . or non-digit
            a_idx = base.rfind('A')
            num = ''
            for ch in base[a_idx+1:]:
                if ch.isdigit():
                    num += ch
                else:
                    break
            if num:
                return int(num) - 1
    except Exception:
        pass
    return 0

def main(raw_dir: str, out_dir: str, overwrite: bool = False):
    raw_dir = os.path.abspath(raw_dir)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    files = sorted([os.path.join(raw_dir, f) for f in os.listdir(raw_dir) if f.endswith('.skeleton')])
    N = len(files)
    if N == 0:
        print("No .skeleton files found in", raw_dir)
        return

    print(f"Found {N} skeleton files. Scanning for max frame length...")
    maxT = 0
    # first pass: fast read of first line to get frame counts
    for i, f in enumerate(files):
        try:
            t = read_num_frames(f)
            if t > maxT:
                maxT = t
        except Exception:
            pass
        if (i+1) % 5000 == 0:
            print(f" Scanned {i+1}/{N} files, current maxT={maxT}")
    if maxT == 0:
        print("No frames detected. Aborting.")
        return
    print(f"Max frames across files = {maxT}")

    # prepare memmap and label arrays
    data_path = os.path.join(out_dir, "data.npy")
    labels_path = os.path.join(out_dir, "labels.npy")
    fn_path = os.path.join(out_dir, "filenames.npy")
    meta_path = os.path.join(out_dir, "meta.json")

    if os.path.exists(data_path) and not overwrite:
        print(f"{data_path} already exists. Use --overwrite to rebuild.")
        return

    print("Creating memmap: this will allocate disk space for (N, maxT, 25, 3) float32.")
    print("Shape:", (N, maxT, J, 3))
    data_mm = np.memmap(data_path, dtype=np.float32, mode='w+', shape=(N, maxT, J, 3))
    labels = np.zeros((N,), dtype=np.int64)
    filenames = np.array([os.path.basename(f) for f in files], dtype=object)

    print("Filling memmap with parsed skeletons (this can take a while)...")
    for i, f in enumerate(files):
        try:
            arr = parse_skeleton_file(f)  # (T, M, J, 3)
            if arr.shape[0] == 0:
                # empty fallback: zeros
                continue
            primary = primary_body_select(arr)  # (T, J, 3)
            T = primary.shape[0]
            if T > maxT:
                T = maxT
                primary = primary[:maxT]
            data_mm[i, :T, :, :] = primary.astype(np.float32)
            labels[i] = filename_to_label(os.path.basename(f))
        except Exception as e:
            # print once in a while
            if i % 1000 == 0:
                print(f"[warn] failed parsing {f}: {e}")
            continue
        if (i+1) % 2000 == 0:
            print(f" Processed {i+1}/{N}")
    # flush memmap
    data_mm.flush()
    # save labels and filenames as regular npy
    np.save(labels_path, labels)
    np.save(fn_path, filenames)

    meta = {"N": int(N), "maxT": int(maxT), "J": J, "dtype": "float32"}
    with open(meta_path, "w") as fh:
        json.dump(meta, fh, indent=2)

    print("Done. Saved:")
    print(" ", data_path)
    print(" ", labels_path)
    print(" ", fn_path)
    print(" ", meta_path)
    print("You can load data with: np.load('data.npy', mmap_mode='r') and labels with np.load('labels.npy')")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--overwrite", action="store_true", help="overwrite existing outputs")
    args = p.parse_args()
    main(args.raw_dir, args.out_dir, overwrite=args.overwrite)
