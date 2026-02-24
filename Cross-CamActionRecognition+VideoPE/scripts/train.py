#!/usr/bin/env python
"""Entry point: Train the 10-class cross-camera 2s-AGCN."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.training.train import train

if __name__ == "__main__":
    train()
