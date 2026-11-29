#!/usr/bin/env python3
"""Launch ScratchLM Training Studio."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scratchlm.gui.studio import main

if __name__ == "__main__":
    main()
