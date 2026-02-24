#!/usr/bin/env python
"""Entry point: Run real-time cross-camera action recognition."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from src.pipeline.realtime_pipeline import main

if __name__ == "__main__":
    main()
