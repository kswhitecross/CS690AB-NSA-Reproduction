"""Pytest root configuration.

Adds the repo root to sys.path so `import nsa` works in tests without
requiring `pip install -e .` to have been run. Once installed, this is a no-op.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
