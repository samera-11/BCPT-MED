#!/usr/bin/env python3
"""Compatibility entry point for the revised paper implementation in bcpt.py."""
from runpy import run_path
from pathlib import Path

if __name__ == "__main__":
    run_path(str(Path(__file__).with_name("bcpt.py")), run_name="__main__")
