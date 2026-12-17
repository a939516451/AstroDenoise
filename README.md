# AstroDenoise

AstroDenoise is a blind-frame self-supervised denoiser for astrocytic Ca²⁺ imaging. It uses a 2D SwinUNETR, a local variance gate computed from visible neighboring frames, and a lightweight 3D feature enhancer. The blanked center frame supplies the noisy training target but is not passed to the network. Training balances base and activity-weighted Charbonnier reconstruction with two background-reference terms.

## Installation

Use Python 3.8–3.12. For multi-GPU training, use Linux, NVIDIA GPUs, and a CUDA-enabled PyTorch 2.4.0 build compatible with your driver. Install that build before the remaining dependencies.

```bash
python -m pip install -r requirements.txt
```

Run `python smoke_test.py` for a CPU check using temporary synthetic TIFFs, one training epoch, and checkpoint-based inference. It does not need real recordings or pretrained weights.

## Data layout

Use grayscale TIFF stacks with axes **(time, height, width)**. Training uses noisy recordings only. Supply registered, equal-shape noisy/high-SNR pairs for validation. Give each pair matching filenames and relative paths in the two validation directories (e.g. `record_01.tif` in both). The loader can also match names that differ only by a `noisy`, `clean`, or `gt` token. Rename or symlink differently named paired files before running.

```text
data/train/record_01.tif
data/val_noisy/record_02.tif
data/val_reference/record_02.tif
```

Split recordings before training; disjoint files alone do not establish animal-level independence. The original in vivo movies and model weights are not bundled.

## Train

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --standalone --nproc_per_node=4 \
  astrodenoise.py train --train_dir data/train --val_noisy_dir data/val_noisy \
  --val_clean_dir data/val_reference --save_dir runs/astrodenoise_seed42
```

For one GPU or CPU, invoke `python astrodenoise.py train` with the same arguments and omit the distributed launcher. The default batch size is **per process**. The four-GPU command has a nominal global batch of 32; changing the number of GPUs or batch size changes training.

The release defaults follow the manuscript's training specification: 7 frames, 128 × 128 crops, feature width 48, 50 epochs, per-process batch size 8, AdamW at an initial learning rate of 3e-4, weight decay 1e-4, cosine minimum learning rate 1e-6, and seed 42. Loss coefficients are 1.00 (base), 0.20 (activity), 0.30 (all-neighbor reference), and 0.05 (adjacent-pair reference). Use the original checkpoint's saved `config` to confirm the settings for any previously reported run.

Each recording is normalized using its noisy input's minimum and maximum; the paired reference uses that same transform. The first and last three frames are excluded from training and validation at the default window size. The lowest mean per-video validation MSE selects `best_model.pth`. The run directory also contains `last_model.pth`, `config.json`, and `metrics.jsonl`.

## Denoise a TIFF

```bash
python astrodenoise.py infer --model_path runs/astrodenoise_seed42/best_model.pth \
  --input_tiff data/example.tif --output_dir predictions/
```

Use a trusted `astrodenoise_v5` checkpoint. Inference uses the saved architecture and crop size, endpoint replication in time, and overlapping Hann-weighted tiles (128-pixel tiles, 64-pixel stride at the default crop size). Output is restored to the input intensity scale and saved as float32 TIFF without extra clipping or rescaling. For quantitative comparison, use the float32 output, not the optional 8-bit copy. For downstream analyses that require ImageJ 8-bit images, apply the same display bounds to the raw recording and all methods before conversion.

For four-GPU inference on one host:

```bash
python infer_multi_gpu.py --gpus 0,1,2,3 --model_path runs/astrodenoise_seed42/best_model.pth \
  --input_tiff data/example.tif --output_dir predictions/
```

This splits the output frames across GPUs while preserving each frame's neighborhood in the original movie.

## Simulation and scope

In MATLAB from the repository root, run:

```matlab
addpath('simulation');
run_snr235(fullfile(pwd, 'snr235_astro'), '/path/to/NAOMi/code');
```

The supplied NAOMi batch generator defaults to five anatomy seeds (101–105), SNR settings 2, 3, and 5, and 500 frames per condition. It writes paired 8-bit TIFFs and metadata. The target SNR calibrates the Gaussian term; the Poisson term uses a factor of 100 and contributes additional variance. NAOMi must be installed separately with compatible MEX binaries or the MATLAB compiler needed to build them. The generator's 15 output conditions are not a manifest of the exact recordings analyzed in the paper.

This release covers core training, inference, and simulation generation. Paper-specific ablation runs, baseline settings, final analysis/figure scripts, and original checkpoints are not bundled.
