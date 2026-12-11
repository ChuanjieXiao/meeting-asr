#!/usr/bin/env python3
"""Entry point that applies local ASR tuning before handing over to wlk.

The server runs in its own process, so the patch cannot be applied from
server.py; it has to be installed in the same interpreter that loads
WhisperLiveKit. This wrapper does exactly that and then defers to the CLI.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import asr_tuning   # noqa: E402

asr_tuning.apply()

from whisperlivekit.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "wlk"
    sys.exit(main())
