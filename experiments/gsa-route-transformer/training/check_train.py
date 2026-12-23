"""Disposable train_fit checks. No validation access and no production artifacts."""

import gc
import tempfile
from pathlib import Path

import torch

from refit import Run, WARM, read, require


def main():
    torch.cuda.set_per_process_memory_fraction(0.59)
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        a = Run("shared")
        print("fresh", a.update(), flush=True)
        a.save(folder)
        rec = read(folder / "latest.json")
        original = a.update()
        orig_params = {k: v.detach().cpu() for k, v in a.net.named_parameters()}
        del a
        gc.collect()
        b = Run("shared")
        b.resume(folder / rec["file"], rec["sha256"], False)
        second = b.update()
        err = max(
            float((v.detach().cpu() - orig_params[k]).abs().max())
            for k, v in b.net.named_parameters()
        )
        print("resume", original, second, "max_abs", err, flush=True)
        require(
            err < 1e-5 and abs(second["loss"] - original["loss"]) < 1e-4,
            "resume mismatch",
        )
        del b
        gc.collect()
        c = Run("adapt")
        # Exercise the LR schedule at the first unfrozen step. This synthetic
        # smoke run is never serialized as a trained checkpoint.
        c.step = WARM
        for _ in range(4):
            print("unfrozen", c.update(), flush=True)
        print("peak MiB", torch.cuda.max_memory_allocated() / 2**20, flush=True)


if __name__ == "__main__":
    main()
