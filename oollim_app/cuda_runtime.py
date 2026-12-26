"""CUDA is opt-in. Only the private, single-profile worker retains encoders."""
import json
import os
import subprocess
import sys
from pathlib import Path

from .common import ROOT, OollimError


def require_cuda():
    import torch
    if not torch.cuda.is_available():
        raise OollimError("E_CUDA", "CUDA device unavailable.",
                          "Check the NVIDIA driver and CUDA PyTorch build or select --device cpu.")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.cuda.get_device_name(0)


class BatchWorker:
    """One serialized CUDA process per invocation. Reset after any failure."""

    def __init__(self, stop):
        self.stop = stop
        self.process = None

    def submit(self, request, log):
        if self.process is None or self.process.poll() is not None:
            self.close()
            self.process = subprocess.Popen(
                [sys.executable, "-m", "oollim_app.worker", "--cuda-batch"],
                cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", "NVIDIA_TF32_OVERRIDE": "0"},
                stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=os.name != "nt")
        self.process.stdin.write((json.dumps(str(request)) + "\n").encode())
        self.process.stdin.flush()
        return self.process

    def close(self):
        if self.process is not None:
            self.stop(self.process)
            self.process.stdin.close()
            self.process = None
