#!/usr/bin/env python
"""Entry point: Evaluate the trained 10-class model (conference-grade suite)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.evaluation.evaluate import evaluate

if __name__ == "__main__":
    evaluate()
