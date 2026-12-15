#!/usr/bin/env python3
"""Workspace entry: inventory long videos, configure multi-GPU game splitting, resolve references, collect results.

    python pipeline/process_matches.py --workspace "$SNOOKER_PROCESSING_ROOT" inventory /path/to/origin_videos --output inv.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / 'snooker_processing'))
from workspace_cli import main  # noqa: E402

main()
