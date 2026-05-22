"""Simple training logger — writes to console and file."""

import sys
from datetime import datetime
from pathlib import Path


class Logger:
    def __init__(self, log_path=None):
        self.log_path = log_path
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            self.f = open(log_path, "w", buffering=1)
        else:
            self.f = None

    def log(self, msg: str):
        ts  = datetime.now().strftime("%H:%M:%S")
        out = f"[{ts}] {msg}"
        print(out)
        if self.f:
            self.f.write(out + "\n")

    def __del__(self):
        if self.f:
            self.f.close()
