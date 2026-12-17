"""AstroDenoise V5: original architecture and Charbonnier/activity/background losses.
Data consistency fixes and training-size tiled inference. Four-GPU DDP supported.
Train from scratch. V3/V4 weights are not compatible. No gain calibration.
"""
import argparse
import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import tifffile
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from monai.networks.nets import SwinUNETR


def read_movie(path):
    a = tifffile.imread(path).astype(np.float32)
    if a.ndim != 3 or a.shape[0] < 2 or not np.isfinite(a).all():
        raise ValueError(f'{path}: need finite [T,H,W], T >= 2; got {a.shape}')
    return a


def files(folder):
    paths = sorted(p for p in Path(folder).rglob('*') if p.suffix.lower() in ('.tif', '.tiff'))
    if not paths:
        raise ValueError(f'No TIFF files: {folder}')
    return paths


def pair_key(relative_path):
    relative_path = Path(relative_path)
    # Ignore only explicit role tokens; keep seed, signal ID, SNR, etc.
    tokens = re.split(r'[_\-\s]+', relative_path.stem.casefold())
    tokens = [t for t in tokens if t not in {'noisy', 'clean', 'gt'}]
    return (str(relative_path.parent).casefold(), tuple(tokens))


def resolve_pairs(noisy_dir, clean_dir):
    noisy_paths, clean_paths = files(noisy_dir), files(clean_dir)
    by_key = {}
    for cp in clean_paths:
        by_key.setdefault(pair_key(cp.relative_to(clean_dir)), []).append(cp)
    pairs, used = [], set()
    for path in noisy_paths:
        relative = path.relative_to(noisy_dir)
        exact = Path(clean_dir) / relative
        candidates = [exact] if exact.is_file() else by_key.get(pair_key(relative), [])
        if len(candidates) != 1:
            detail = '\n'.join(str(p.relative_to(clean_dir)) for p in (candidates or clean_paths)[:20])
            raise ValueError(f'Cannot uniquely pair noisy file: {path}\n'
                             f'Clean candidates/files:\n{detail}\n'
                             'Only NOISY/CLEAN/GT role tokens are ignored. '
                             'Make corresponding names match; sorting is not used.')
        cp = candidates[0]
        if cp.resolve() in used:
            raise ValueError(f'Two noisy videos map to the same clean video: {cp}')
        used.add(cp.resolve())
        pairs.append((path, cp))
    if int(os.getenv('RANK', '0')) == 0:
        for np_, cp in pairs:
            print(f'[pair] {np_} -> {cp}', flush=True)
    return pairs


def load_pairs(noisy_dir, clean_dir=None):
    result = []
    pairs = resolve_pairs(noisy_dir, clean_dir) if clean_dir else [(p, None) for p in files(noisy_dir)]
    for path, cp in pairs:
        n = read_movie(path)
        c = None
        if clean_dir:
            c = read_movie(cp)
            if c.shape != n.shape:
                raise ValueError(f'Shape mismatch: {path} / {cp}')
        lo, scale = float(n.min()), float(n.max() - n.min())
        if scale <= 0:
            raise ValueError(f'Constant movie: {path}')
        # One input-derived transform per movie; never independently scale clean.
        result.append(dict(name=str(path), noisy=(n-lo)/scale,
                           clean=None if c is None else (c-lo)/scale,
                           lo=lo, scale=scale))
    return result


def window(movie, frame, t_win, blind):
    half = t_win // 2
    idx = np.clip(np.arange(frame-half, frame+half+1), 0, len(movie)-1)
    x = movie[idx].copy()
    if blind:
        x[half] = 0
    return x


class Frames(Dataset):
    def __init__(self, movies, t_win, crop, blind):
        self.movies, self.t_win, self.crop, self.blind = movies, t_win, crop, blind
        # Do not train at boundaries: replicated target noise could leak into context.
        h = t_win // 2
        self.index = [(i, t) for i, m in enumerate(movies)
                      for t in range(h, len(m['noisy'])-h)]
        if not self.index:
            raise ValueError('Training movies must have at least t_win frames')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        i, t = self.index[index]
        m = self.movies[i]
        x = torch.from_numpy(window(m['noisy'], t, self.t_win, self.blind))
        target = m['noisy'] if self.blind else m['clean']
        y = torch.from_numpy(target[t:t+1].copy())
        h, w = x.shape[-2:]
        pad = (0, max(0, self.crop-w), 0, max(0, self.crop-h))
        x, y = F.pad(x, pad, mode='replicate'), F.pad(y, pad, mode='replicate')
        h, w = x.shape[-2:]
        r = np.random.randint(h-self.crop+1)
        c = np.random.randint(w-self.crop+1)
        x, y = x[:, r:r+self.crop, c:c+self.crop], y[:, r:r+self.crop, c:c+self.crop]
        if np.random.rand() < .5:
            x, y = x.flip(-1), y.flip(-1)
        if np.random.rand() < .5:
            x, y = x.flip(-2), y.flip(-2)
        return x, y


class Lightweight3DEnhancer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv3d_1 = nn.Conv3d(in_channels, out_channels // 2, kernel_size=3, padding=1)
        self.conv3d_2 = nn.Conv3d(out_channels // 2, out_channels, kernel_size=3, padding=1)
        self.norm = nn.InstanceNorm3d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(self.conv3d_2(F.relu(self.conv3d_1(x))))

def charbonnier_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    eps: float = 1e-3,
    weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    loss = torch.sqrt((pred - target) ** 2 + eps ** 2)
    if weight is None:
        return loss.mean()

    weight = weight.to(dtype=loss.dtype, device=loss.device)
    return (loss * weight).sum() / torch.clamp(weight.sum(), min=1e-6)

def make_activity_score(
    target: torch.Tensor,
    input_window: Optional[torch.Tensor] = None,
    mode: str = "temporal_positive",
    spatial_kernel: int = 3,
) -> torch.Tensor:
    if target.dim() == 3:
        target = target.unsqueeze(1)

    if mode == "intensity" or input_window is None or input_window.shape[1] <= 1:
        score = target.detach()
    else:
        if input_window.dim() != 4:
            raise ValueError(
                f"Expected input window [B,T,H,W], got {tuple(input_window.shape)}"
            )

        center_idx = input_window.shape[1] // 2
        visible = torch.cat(
            [input_window[:, :center_idx], input_window[:, center_idx + 1:]],
            dim=1,
        )
        baseline = visible.detach().median(dim=1, keepdim=True).values
        residual = target.detach() - baseline
        if mode == "temporal_positive":
            score = torch.relu(residual)
        elif mode == "temporal_absolute":
            score = residual.abs()
        else:
            raise ValueError(f"Unsupported activity mode: {mode}")

    spatial_kernel = int(spatial_kernel)
    if spatial_kernel > 1:
        if spatial_kernel % 2 == 0:
            raise ValueError("--activity_spatial_kernel must be odd.")
        score = F.avg_pool2d(
            score,
            kernel_size=spatial_kernel,
            stride=1,
            padding=spatial_kernel // 2,
        )
    return score

def make_activity_weight(
    target: torch.Tensor,
    input_window: Optional[torch.Tensor] = None,
    quantile: float = 0.85,
    boost: float = 2.0,
    mode: str = "temporal_positive",
    spatial_kernel: int = 3,
) -> torch.Tensor:
    score = make_activity_score(
        target,
        input_window=input_window,
        mode=mode,
        spatial_kernel=spatial_kernel,
    )

    quantile = min(max(float(quantile), 0.0), 1.0)
    flat = score.flatten(1)
    threshold = torch.quantile(flat.float(), quantile, dim=1).to(score.dtype)
    threshold = threshold.view(-1, 1, 1, 1)
    activity_mask = (score > threshold).to(target.dtype)
    return 1.0 + float(boost) * activity_mask

def make_activity_background_masks(
    target: torch.Tensor,
    input_window: Optional[torch.Tensor] = None,
    quantile: float = 0.85,
    mode: str = "temporal_positive",
    spatial_kernel: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    score = make_activity_score(
        target,
        input_window=input_window,
        mode=mode,
        spatial_kernel=spatial_kernel,
    )

    quantile = min(max(float(quantile), 0.0), 1.0)
    flat = score.flatten(1)
    threshold = torch.quantile(flat.float(), quantile, dim=1).to(score.dtype)
    threshold = threshold.view(-1, 1, 1, 1)
    active_mask = (score > threshold).to(target.dtype)
    background_mask = 1.0 - active_mask
    return active_mask, background_mask

def temporal_neighbour_mean(
    input_window: torch.Tensor,
) -> torch.Tensor:
    if input_window.dim() != 4:
        raise ValueError(f"Expected input window [B,T,H,W], got {tuple(input_window.shape)}")

    t = input_window.shape[1]
    center_idx = t // 2
    if t <= 1:
        return input_window[:, center_idx:center_idx + 1]

    frames = []
    if center_idx > 0:
        frames.append(input_window[:, :center_idx])
    if center_idx + 1 < t:
        frames.append(input_window[:, center_idx + 1:])
    if not frames:
        return input_window[:, center_idx:center_idx + 1]

    neighbours = torch.cat(frames, dim=1)
    return neighbours.mean(dim=1, keepdim=True)

def background_temporal_mean_loss(
    pred: torch.Tensor,
    input_window: torch.Tensor,
    background_mask: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    if input_window.dim() != 4 or input_window.shape[1] < 2:
        return pred.new_tensor(0.0)

    mean_target = temporal_neighbour_mean(input_window)
    return charbonnier_loss(pred, mean_target, eps=eps, weight=background_mask)

def temporal_consistency_loss(
    pred: torch.Tensor,
    input_window: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    if input_window.dim() != 4 or input_window.shape[1] < 3:
        return pred.new_tensor(0.0)

    center_idx = input_window.shape[1] // 2
    prev_frame = input_window[:, center_idx - 1:center_idx]
    next_frame = input_window[:, center_idx + 1:center_idx + 2]

    # The center channel of input_window is deliberately zeroed for blind-spot
    # training. Therefore it must never be used as a real intensity reference.
    # Linear interpolation of the two visible adjacent frames preserves the
    # background level instead of incorrectly pulling predictions toward zero.
    local_center_target = 0.5 * (prev_frame + next_frame)
    return charbonnier_loss(pred, local_center_target, eps=eps)

def background_temporal_consistency_loss(
    pred: torch.Tensor,
    input_window: torch.Tensor,
    background_mask: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    if input_window.dim() != 4 or input_window.shape[1] < 3:
        return pred.new_tensor(0.0)

    center_idx = input_window.shape[1] // 2
    prev_frame = input_window[:, center_idx - 1:center_idx]
    next_frame = input_window[:, center_idx + 1:center_idx + 2]

    local_center_target = 0.5 * (prev_frame + next_frame)
    return charbonnier_loss(
        pred,
        local_center_target,
        eps=eps,
        weight=background_mask,
    )

class DynamicRegionDetector(nn.Module):
    def forward(self, x):
        # Keep the gate, but never treat the masked center as a measured sample.
        center = x.shape[1] // 2
        visible = torch.cat([x[:, :center], x[:, center+1:]], dim=1).float()
        t_var = torch.var(visible, dim=1, keepdim=True)
        m_var = t_var.mean(dim=[2,3], keepdim=True)
        s_var = t_var.std(dim=[2,3], keepdim=True)
        return torch.sigmoid(((t_var-(m_var+0.5*s_var))/(s_var+1e-8))*10.0)


class AstroV5(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        kwargs = dict(spatial_dims=2, in_channels=cfg['t_win'], out_channels=32,
                      feature_size=cfg['feature_size'], depths=(2,2,2,2),
                      num_heads=(4,4,8,8), use_checkpoint=True)
        if 'img_size' in inspect.signature(SwinUNETR).parameters:
            kwargs['img_size'] = (cfg['crop'], cfg['crop'])
        self.swin_2d = SwinUNETR(**kwargs)
        self.dynamic_detector = DynamicRegionDetector()
        self.lightweight_3d = Lightweight3DEnhancer(32,32)
        self.fusion_conv = nn.Conv2d(32,16,kernel_size=3,padding=1)
        self.output_conv = nn.Conv2d(16,1,kernel_size=1)

    def forward(self, x):
        h,w = x.shape[-2:]
        ph = max(64, ((h+31)//32)*32)-h
        pw = max(64, ((w+31)//32)*32)-w
        x = F.pad(x,(0,pw,0,ph),mode='replicate')
        t = x.shape[1]
        sp_feat = self.swin_2d(x)
        dyn_mask = self.dynamic_detector(x).to(sp_feat.dtype)
        # Preserve the user's original repeated-feature 3D branch.
        feat_3d = sp_feat.unsqueeze(2).expand(-1,-1,t,-1,-1)
        enh_center = self.lightweight_3d(feat_3d)[:,:,t//2]
        fused = sp_feat*(1-dyn_mask)+enh_center*dyn_mask
        pred = self.output_conv(F.relu(self.fusion_conv(fused)))
        return pred[...,:h,:w], dyn_mask[...,:h,:w]


def objective(pred, mask, target, x, cfg):
    # Compute small intensity differences/weighted reductions in float32 under AMP.
    pred, target, mask, x = pred.float(), target.float(), mask.float(), x.float()
    weight = make_activity_weight(target, input_window=x,
                                  quantile=cfg['activity_quantile'], boost=cfg['activity_boost'],
                                  mode=cfg['activity_mode'], spatial_kernel=cfg['activity_spatial_kernel'])
    q = cfg['activity_quantile'] if cfg['background_quantile'] < 0 else cfg['background_quantile']
    _, bg = make_activity_background_masks(target, input_window=x, quantile=q,
                                           mode=cfg['activity_mode'], spatial_kernel=cfg['activity_spatial_kernel'])
    eps = cfg['charbonnier_eps']
    parts = {'main':charbonnier_loss(pred,target,eps=eps),
             'active':charbonnier_loss(pred,target,eps=eps,weight=weight)}
    loss = parts['main']+cfg['active_weight']*parts['active']
    if cfg['background_weight'] > 0:
        parts['background'] = background_temporal_mean_loss(pred,x,bg,eps=eps)
        loss = loss+cfg['background_weight']*parts['background']
    if cfg['background_temporal_weight'] > 0:
        parts['background_temporal'] = background_temporal_consistency_loss(pred,x,bg,eps=cfg['temporal_eps'])
        loss = loss+cfg['background_temporal_weight']*parts['background_temporal']
    if cfg['temporal_weight'] > 0:
        parts['temporal'] = temporal_consistency_loss(pred,x,eps=cfg['temporal_eps'])
        loss = loss+cfg['temporal_weight']*parts['temporal']
    if cfg['mask_weight'] > 0:
        parts['mask'] = charbonnier_loss(pred*mask,target*mask,eps=eps)
        loss = loss+cfg['mask_weight']*parts['mask']
    return loss, parts


def tile_starts(length, size, stride):
    if not 0 < stride <= size or length < size:
        raise ValueError('Invalid tiling geometry')
    starts = list(range(0, length-size+1, stride))
    if starts[-1] != length-size:
        starts.append(length-size)
    return starts


def tiled_batch(x, size, evaluate, progress=None):
    """x=[B,T,H,W]. evaluate returns [B,H,W]. No per-tile normalization."""
    b, _, h, w = x.shape
    if size < 64 or size % 32:
        raise ValueError('Checkpoint crop must be a multiple of 32 >=64')
    padded = np.pad(x, ((0,0),(0,0),(0,max(0,size-h)),(0,max(0,size-w))), mode='edge')
    hp, wp = padded.shape[-2:]
    total = np.zeros((b,hp,wp),dtype=np.float32)
    weights = np.zeros((hp,wp),dtype=np.float32)
    taper = np.maximum(np.hanning(size), .05).astype(np.float32)
    weight = taper[:,None]*taper[None,:]
    for r in tile_starts(hp,size,size//2):
        for c in tile_starts(wp,size,size//2):
            p = evaluate(np.ascontiguousarray(padded[...,r:r+size,c:c+size]))
            if p.shape != (b,size,size):
                raise ValueError(f'Unexpected tile prediction shape: {p.shape}')
            total[:,r:r+size,c:c+size] += p*weight
            weights[r:r+size,c:c+size] += weight
            if progress is not None:
                progress(b)
    return (total/weights)[...,:h,:w]


@torch.no_grad()
def predict_frames(model, movie, cfg, indices, device, progress=None):
    model.eval()
    def evaluate(x):
        with torch.autocast(device_type=device.type, enabled=device.type=='cuda'):
            p, _ = model(torch.from_numpy(x).to(device))
        return p[:,0].float().cpu().numpy()
    x = np.stack([window(movie, t, cfg['t_win'], cfg['mode']=='blind') for t in indices])
    if cfg.get('inference_mode','tiled') == 'tiled':
        out = tiled_batch(x,int(cfg['crop']),evaluate,progress=progress)
    else:
        out = evaluate(x)
        if progress is not None:
            progress(len(indices))
    if not np.isfinite(out).all():
        raise FloatingPointError('Nonfinite model predictions')
    return out


def duration_text(seconds):
    seconds = max(0, int(seconds))
    return f'{seconds//3600:02d}:{seconds//60%60:02d}:{seconds%60:02d}'


@torch.no_grad()
def predict(model, movie, cfg, batch, device, show_progress=False):
    out = np.empty_like(movie)
    tiles = 1
    if cfg.get('inference_mode','tiled') == 'tiled':
        size = int(cfg['crop'])
        h,w = movie.shape[-2:]
        tiles = len(tile_starts(max(h,size),size,size//2))*len(tile_starts(max(w,size),size,size//2))
    started = time.monotonic()
    last_print = started
    completed_work = 0
    completed_frames = 0
    total_work = len(movie)*tiles
    def report(force=False):
        nonlocal last_print
        now = time.monotonic()
        if not force and now-last_print < 5.0:
            return
        elapsed = now-started
        eta = elapsed*(total_work-completed_work)/completed_work if completed_work else None
        eta_text = duration_text(eta) if eta is not None else '--:--:--'
        print(f'[PROGRESS] frames={completed_frames}/{len(movie)}; '
              f'work={100*completed_work/total_work:.1f}%; '
              f'elapsed={duration_text(elapsed)}; ETA={eta_text}', flush=True)
        last_print = now
    def advance(n):
        nonlocal completed_work
        completed_work += n
        report()
    if show_progress:
        print(f'[INFER] frames={len(movie)}; tiles/frame={tiles}; batch={batch}',flush=True)
        report(force=True)
    for start in range(0, len(movie), batch):
        stop = min(start+batch, len(movie))
        out[start:stop] = predict_frames(model,movie,cfg,range(start,stop),device,
                                       progress=advance if show_progress else None)
        completed_frames = stop
        if show_progress:
            report(force=(start == 0 or stop == len(movie)))
    return out


def block_traces(a):
    t,h,w = a.shape
    if min(h,w)<4:
        raise ValueError('Images must be at least 4x4')
    return a[:,:h//4*4,:w//4*4].reshape(t,h//4,4,w//4,4).mean((2,4)).reshape(t,-1)


def trace_diagnostic(p,c):
    p = p-np.percentile(p,15,axis=0)
    c = c-np.percentile(c,15,axis=0)
    amp = c.max(axis=0)
    keep = amp > max(1e-5,float(amp.max())*.1)
    if not keep.any():
        return None,None
    indices = c.argmax(axis=0)
    at_clean_peak = p[indices,np.arange(p.shape[1])]
    return float(np.median(at_clean_peak[keep]/amp[keep])),float(np.sqrt(np.mean((p[:,keep]-c[:,keep])**2)))


def validation_indices(start,end,rank,world,batch):
    return list(range(start+rank*batch,min(start+(rank+1)*batch,end)))


@torch.no_grad()
def validate_distributed(model,movies,cfg,batch,device,rank,world):
    """All ranks process disjoint frames of EVERY movie and synchronize each wave.

    Pool only for trace diagnostics; MSE uses original-resolution pixels.
    Only block traces are reduced, never full-resolution videos.
    """
    rows=[]
    half=cfg['t_win']//2
    for movie_id,m in enumerate(movies,1):
        total,h,w=m['noisy'].shape
        end=total-half
        count=end-half
        blocks=(h//4)*(w//4)
        traces=np.zeros((count,blocks),dtype=np.float32)
        sums=np.zeros(2,dtype=np.float64)
        if rank==0:
            print(f'[validation] movie {movie_id}/{len(movies)}: {m["name"]}; '
                  f'{count} interior frames shared across {world} GPU(s)',flush=True)
        for step,start in enumerate(range(half,end,world*batch),1):
            indices=validation_indices(start,end,rank,world,batch)
            partial=np.zeros(2,dtype=np.float64)
            if indices:
                p=predict_frames(model,m['noisy'],cfg,indices,device)
                delta=p-m['clean'][indices]
                partial[:]=[np.sum(delta.astype(np.float64)**2),delta.size]
                traces[np.asarray(indices)-half]=block_traces(p)
            packed=torch.tensor(partial,device=device,dtype=torch.float64)
            # Even ranks with an empty final slice participate in the collective.
            if world>1:
                dist.all_reduce(packed,op=dist.ReduceOp.SUM)
            sums+=packed.cpu().numpy()
            if rank==0 and (step==1 or step%10==0 or start+world*batch>=end):
                print(f'[validation] frames {min(start+world*batch,end)-half}/{count}',flush=True)
        pooled=torch.from_numpy(traces).to(device)
        if world>1:
            dist.all_reduce(pooled,op=dist.ReduceOp.SUM)
        p_trace=pooled.cpu().numpy()
        c_trace=block_traces(m['clean'][half:end])
        gain,trace_rmse=trace_diagnostic(p_trace,c_trace)
        mse=float(sums[0]/sums[1])
        rows.append(dict(file=m['name'],mse=mse,psnr=float(-10*np.log10(max(mse,1e-12))),
                         block_peak_gain=gain,block_trace_rmse=trace_rmse))
    return rows


def amplitude_diagnostic(pred, clean, half):
    # Coarse spatial block traces, not the original event/ROI amp_ratio metric.
    pred, clean = pred[half:-half], clean[half:-half]
    def traces(a):
        t,h,w = a.shape
        if min(h,w) < 4:
            raise ValueError('Images must be at least 4x4')
        return a[:,:h//4*4,:w//4*4].reshape(t,h//4,4,w//4,4).mean((2,4)).reshape(t,-1)
    p,c = traces(pred), traces(clean)
    p = p-np.percentile(p,15,axis=0)
    c = c-np.percentile(c,15,axis=0)
    amp = c.max(axis=0)
    keep = amp > max(1e-5, float(amp.max())*.1)
    if not keep.any():
        return None, None
    indices = c.argmax(axis=0)
    at_clean_peak = p[indices, np.arange(p.shape[1])]
    return float(np.median(at_clean_peak[keep]/amp[keep])), float(np.sqrt(np.mean((p[:,keep]-c[:,keep])**2)))


def train(args):
    world, rank = int(os.getenv('WORLD_SIZE','1')), int(os.getenv('RANK','0'))
    local = int(os.getenv('LOCAL_RANK','0'))
    device = torch.device(f'cuda:{local}' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group('nccl' if device.type=='cuda' else 'gloo')
    torch.manual_seed(args.seed+rank)
    np.random.seed(args.seed+rank)
    cfg = vars(args).copy()
    cfg.update(world_size=world, per_gpu_batch_size=args.batch_size,
               global_batch_size=args.batch_size*world)
    out = Path(args.save_dir)
    setup_error = [None]
    if rank == 0:
        try:
            out.mkdir(parents=True, exist_ok=True)
            if any(out.iterdir()):
                raise ValueError('Output directory is not empty; choose a new --save_dir')
        except Exception as exc:
            setup_error[0] = str(exc)
    if world > 1:
        dist.broadcast_object_list(setup_error, src=0)
    if setup_error[0]:
        raise ValueError(setup_error[0])
    if rank == 0:
        print(f'DDP world_size={world}; batch/GPU={args.batch_size}; '
              f'global batch={args.batch_size*world}; mode={args.mode}', flush=True)
        print('Loading videos into CPU memory separately on each process...', flush=True)
    if args.mode=='paired' and not args.train_clean_dir:
        raise ValueError('paired mode requires --train_clean_dir; do NOT use validation/test clean')
    if args.mode=='blind' and args.train_clean_dir:
        raise ValueError('Use --mode paired when supplying clean training targets')
    tr = load_pairs(args.train_dir, args.train_clean_dir)
    va = load_pairs(args.val_noisy_dir, args.val_clean_dir)
    train_paths = {Path(m['name']).resolve() for m in tr}
    if train_paths.intersection(Path(m['name']).resolve() for m in va):
        raise ValueError('Training and validation input files overlap')
    if any(len(m['noisy']) <= args.t_win for m in va):
        raise ValueError('Validation movies must exceed t_win frames')
    ds = Frames(tr,args.t_win,args.crop,args.mode=='blind')
    sampler = DistributedSampler(ds, shuffle=True) if world>1 else None
    loader = DataLoader(ds,batch_size=args.batch_size,shuffle=sampler is None,
                        sampler=sampler,num_workers=0,drop_last=False)
    model = AstroV5(cfg).to(device)
    raw = model
    if world>1:
        model = DDP(model,device_ids=[local] if device.type=='cuda' else None)
    opt = torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs,eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda',enabled=device.type=='cuda')
    if rank==0:
        (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
        print(f'Train frames={len(ds)}; validation movies={len(va)}; '
              f'steps/epoch={len(loader)}; output={out}', flush=True)
    if world>1:
        dist.barrier()
    best = float('inf')
    for epoch in range(1,args.epochs+1):
        epoch_start = time.monotonic()
        if sampler:
            sampler.set_epoch(epoch)
        model.train()
        losses = torch.zeros(2,device=device,dtype=torch.float64)
        for step, (x,y) in enumerate(loader, 1):
            x,y = x.to(device),y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                pred, mask = model(x)
                loss, loss_parts = objective(pred,mask,y,x,cfg)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite loss')
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            scaler.step(opt)
            scaler.update()
            losses += torch.tensor([loss.item()*len(x),len(x)],device=device)
            if rank == 0 and (step == 1 or step % args.log_every == 0 or step == len(loader)):
                print('loss components (rank 0, unweighted): '+str({k:float(v.detach()) for k,v in loss_parts.items()}), flush=True)
                print(f'Epoch {epoch}/{args.epochs} step {step}/{len(loader)} '
                      f'loss={loss.item():.6g} lr={opt.param_groups[0]["lr"]:.3g}', flush=True)
        sch.step()
        if world>1:
            dist.all_reduce(losses)
        rows = validate_distributed(raw,va,cfg,args.val_batch_size,device,rank,world)
        if rank==0:
            val_mse = float(np.mean([r['mse'] for r in rows]))
            record = dict(epoch=epoch,train_loss=float(losses[0]/losses[1]),val_mse=val_mse,
                          seconds=time.monotonic()-epoch_start,validation=rows)
            with (out/'metrics.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps(record)+'\n')
            print(json.dumps(record),flush=True)
            state = dict(format='astrodenoise_v5',config=cfg,model_state_dict=raw.state_dict(),
                         epoch=epoch,optimizer=opt.state_dict(),scheduler=sch.state_dict(),
                         scaler=scaler.state_dict(),metrics=record)
            torch.save(state,out/'last_model.pth')
            if val_mse < best:
                best = val_mse
                torch.save(state,out/'best_model.pth')
            if epoch % args.save_every == 0:
                torch.save(state,out/f'epoch_{epoch:03d}.pth')
        if world>1:
            dist.barrier()
    if world>1:
        dist.destroy_process_group()


def infer(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[LOAD] checkpoint: {args.model_path}',flush=True)
    ckpt = torch.load(args.model_path,map_location='cpu',weights_only=False)
    if ckpt.get('format') != 'astrodenoise_v5':
        raise ValueError('This script requires a NEW astrodenoise_v5 checkpoint')
    cfg = dict(ckpt['config'])
    cfg['inference_mode'] = args.inference_mode
    print(f"Inference mode={args.inference_mode}; checkpoint crop={cfg['crop']}; "
          f"epoch={ckpt['epoch']}; no amplitude multiplier",flush=True)
    print(f'[MODEL] initializing on {device}...',flush=True)
    model = AstroV5(cfg).to(device)
    model.load_state_dict(ckpt['model_state_dict'],strict=True)
    print(f'[READ] TIFF: {args.input_tiff}',flush=True)
    raw = read_movie(args.input_tiff)
    print(f'[READ DONE] shape={raw.shape}; preparing normalization...',flush=True)
    lo,scale = float(raw.min()),float(raw.max()-raw.min())
    if scale <= 0:
        raise ValueError('Constant input')
    p = predict(model,(raw-lo)/scale,cfg,args.batch_size,device,show_progress=True)*scale+lo
    out = Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    dest = out/(Path(args.input_tiff).stem+f'_v5_{args.inference_mode}_quant_float32.tif')
    if dest.exists():
        raise FileExistsError(dest)
    print(f'[SAVE] Writing TIFF: {dest}',flush=True)
    tifffile.imwrite(dest,p.astype(np.float32),photometric='minisblack',metadata={'axes':'TYX'})
    info = dict(model=str(Path(args.model_path).resolve()),epoch=ckpt['epoch'],input=args.input_tiff,
                raw_min=lo,raw_scale=scale,pred_min=float(p.min()),pred_max=float(p.max()),
                mode=cfg['mode'],t_win=cfg['t_win'],quantitative_clipped=False,
                inference_mode=args.inference_mode,crop=cfg['crop'],amplitude_multiplier=1.0)
    if args.save_uint8:
        # Only meaningful when raw data units are already 0..255.
        if raw.min()<0 or raw.max()>255:
            raise ValueError('uint8 copy requires raw input units within 0..255; float32 already saved')
        u8 = out/(Path(args.input_tiff).stem+f'_v5_{args.inference_mode}_fixed_uint8.tif')
        if u8.exists():
            raise FileExistsError(u8)
        tifffile.imwrite(u8,np.clip(p,0,255).round().astype(np.uint8),photometric='minisblack')
        info['uint8_clipped_fraction'] = float(np.mean((p<0)|(p>255)))
    dest.with_suffix('.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(f'Saved quantitative output: {dest}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    t = sub.add_parser('train')
    t.add_argument('--train_dir',required=True)
    t.add_argument('--train_clean_dir')
    t.add_argument('--val_noisy_dir',required=True)
    t.add_argument('--val_clean_dir',required=True)
    t.add_argument('--save_dir',required=True)
    t.add_argument('--mode',choices=['blind','paired'],default='blind')
    t.add_argument('--t_win',type=int,default=7)
    t.add_argument('--feature_size',type=int,default=48)
    t.add_argument('--crop',type=int,default=128)
    t.add_argument('--batch_size',type=int,default=8)
    t.add_argument('--val_batch_size',type=int,default=1)
    t.add_argument('--epochs',type=int,default=50)
    t.add_argument('--lr',type=float,default=3e-4)
    t.add_argument('--active_weight',type=float,default=0.2)
    t.add_argument('--activity_quantile',type=float,default=0.8)
    t.add_argument('--activity_boost',type=float,default=1.0)
    t.add_argument('--activity_mode',choices=['intensity','temporal_positive','temporal_absolute'],default='temporal_positive')
    t.add_argument('--activity_spatial_kernel',type=int,default=3)
    t.add_argument('--charbonnier_eps',type=float,default=0.001)
    t.add_argument('--background_weight',type=float,default=0.3)
    t.add_argument('--background_temporal_weight',type=float,default=0.05)
    t.add_argument('--background_quantile',type=float,default=-1)
    t.add_argument('--temporal_weight',type=float,default=0)
    t.add_argument('--temporal_eps',type=float,default=0.001)
    t.add_argument('--mask_weight',type=float,default=0)
    t.add_argument('--save_every',type=int,default=5)
    t.add_argument('--seed',type=int,default=42)
    t.add_argument('--log_every',type=int,default=20)
    t.add_argument('--inference_mode',choices=['tiled','full'],default='tiled',
                   help='Validation spatial context; default matches training crop')
    i = sub.add_parser('infer')
    i.add_argument('--model_path',required=True)
    i.add_argument('--input_tiff',required=True)
    i.add_argument('--output_dir',required=True)
    i.add_argument('--batch_size',type=int,default=1)
    i.add_argument('--save_uint8',action='store_true')
    i.add_argument('--inference_mode',choices=['tiled','full'],default='tiled')
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('batch_size must be positive')
    if a.command=='train':
        if a.t_win<3 or a.t_win%2!=1 or a.crop<64 or a.crop%32:
            p.error('t_win must be odd >=3; crop must be a multiple of 32 >=64')
        if min(a.epochs,a.save_every,a.val_batch_size,a.log_every)<1 or a.lr<=0:
            p.error('Invalid training parameters')
        if not 0<=a.activity_quantile<=1 or not (a.background_quantile==-1 or 0<=a.background_quantile<=1):
            p.error('Invalid activity/background quantile')
        if a.activity_spatial_kernel<1 or a.activity_spatial_kernel%2!=1:
            p.error('activity_spatial_kernel must be positive and odd')
        if min(a.active_weight,a.activity_boost,a.background_weight,a.background_temporal_weight,a.temporal_weight,a.mask_weight)<0:
            p.error('Loss weights must be nonnegative')
        if min(a.charbonnier_eps,a.temporal_eps)<=0:
            p.error('Loss eps must be positive')
        try:
            train(a)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()
    else:
        infer(a)


if __name__=='__main__':
    main()
