"""Tiny CPU train/infer round trip; all fixtures are removed on exit."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import tifffile


def main():
    source = Path(__file__).with_name("astrodenoise.py")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="astrodenoise-smoke-") as directory:
        root = Path(directory)
        rng = np.random.default_rng(42)
        movie = rng.uniform(4, 20, (8, 64, 64)).astype(np.float32)
        for folder, filename, array in (
            ("train", "train.tif", movie + rng.normal(0, 1, movie.shape)),
            ("noisy", "val.tif", movie + rng.normal(0, 1, movie.shape)),
            ("reference", "val.tif", movie),
        ):
            path = root / folder / filename
            path.parent.mkdir()
            tifffile.imwrite(path, array.astype(np.float32), photometric="minisblack")
        run, pred = root / "run", root / "pred"
        subprocess.run([
            sys.executable, str(source), "train", "--train_dir", str(root / "train"),
            "--val_noisy_dir", str(root / "noisy"), "--val_clean_dir", str(root / "reference"),
            "--save_dir", str(run), "--epochs", "1", "--batch_size", "1",
            "--feature_size", "12", "--crop", "64",
        ], env=env, check=True)
        subprocess.run([
            sys.executable, str(source), "infer", "--model_path", str(run / "best_model.pth"),
            "--input_tiff", str(root / "noisy" / "val.tif"), "--output_dir", str(pred),
        ], env=env, check=True)
        output = tifffile.imread(pred / "val_v5_tiled_quant_float32.tif")
        if output.shape != movie.shape or output.dtype != np.float32 or not np.isfinite(output).all():
            raise ValueError("Unexpected quantitative TIFF output")
    print("CPU training and float32 inference smoke test passed.")


if __name__ == "__main__":
    main()
