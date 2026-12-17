"""Single-host multi-GPU V5 inference. No training or DDP collectives.

One parent reads/normalizes the TIFF. Workers mmap the full input and write
disjoint frame ranges. Existing model, windows, spatial tiling and AMP are reused.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import tifffile


def frame_bounds(total, rank, workers):
    return total * rank // workers, total * (rank + 1) // workers


def duration(seconds):
    s = max(0, int(seconds))
    return f'{s//3600:02d}:{s//60%60:02d}:{s%60:02d}'


def worker(job_path, rank):
    # CUDA_VISIBLE_DEVICES is set by the parent BEFORE this process imports torch.
    import torch
    job = json.loads(Path(job_path).read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('v5_inference_source', job['source'])
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    if not torch.cuda.is_available():
        raise RuntimeError(f'Rank {rank}: CUDA unavailable')
    torch.cuda.set_device(0)
    device = torch.device('cuda:0')
    print(f'[GPU {job["gpus"][rank]}] loading checkpoint...', flush=True)
    checkpoint = torch.load(job['model'], map_location='cpu', weights_only=False)
    if checkpoint.get('format') != 'astrodenoise_v5':
        raise ValueError('Expected astrodenoise_v5 checkpoint')
    cfg = dict(checkpoint['config'])
    cfg['inference_mode'] = 'tiled'
    model = source.AstroV5(cfg).to(device)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    epoch = checkpoint.get('epoch')
    del checkpoint
    movie = np.load(job['input_npy'], mmap_mode='r')
    output = np.load(job['output_npy'], mmap_mode='r+')
    first, end = frame_bounds(len(movie), rank, len(job['gpus']))
    size = int(cfg['crop'])
    h, w = movie.shape[-2:]
    tiles = len(source.tile_starts(max(size,h),size,size//2)) * len(source.tile_starts(max(size,w),size,size//2))
    total_work = (end-first)*tiles
    work_done = 0
    frames_done = 0
    started = time.monotonic()
    last = started
    label = f'GPU {job["gpus"][rank]}'
    print(f'[{label}] frames [{first},{end}); tiles/frame={tiles}; checkpoint epoch={epoch}', flush=True)

    def report(force=False):
        nonlocal last
        now = time.monotonic()
        if not force and now-last < 5:
            return
        elapsed = now-started
        eta = duration(elapsed*(total_work-work_done)/work_done) if work_done else '--:--:--'
        percent = 100*work_done/total_work if total_work else 100
        print(f'[{label}] frames={frames_done}/{end-first}; work={percent:.1f}%; '
              f'elapsed={duration(elapsed)}; ETA={eta}', flush=True)
        last = now

    def advance(n):
        nonlocal work_done
        work_done += n
        report()

    report(True)
    with torch.no_grad():
        for start in range(first,end,job['batch_size']):
            stop = min(end,start+job['batch_size'])
            # Absolute indices into FULL movie preserve neighbors across GPU splits.
            pred = source.predict_frames(model,movie,cfg,range(start,stop),device,progress=advance)
            pred = pred*job['scale']+job['lo']
            if not np.isfinite(pred).all():
                raise FloatingPointError(f'Nonfinite raw output at frames {start}:{stop}')
            output[start:stop] = pred
            frames_done = stop-first
            report(start == first or stop == end)
    output.flush()
    (Path(job_path).parent/f'worker_{rank}.json').write_text(json.dumps(
        dict(rank=rank,gpu=job['gpus'][rank],first=first,end=end,epoch=epoch,
             crop=size,mode=cfg['mode'],t_win=cfg['t_win'])),encoding='utf-8')
    print(f'[{label}] DONE',flush=True)


def parent(args):
    source = Path(args.source).resolve()
    model = Path(args.model_path).resolve()
    input_path = Path(args.input_tiff).resolve()
    for p in (source,model,input_path):
        if not p.is_file():
            raise FileNotFoundError(p)
    gpus = [g.strip() for g in args.gpus.split(',') if g.strip()]
    if not gpus or len(gpus) != len(set(gpus)):
        raise ValueError('--gpus must contain distinct GPU identifiers')
    outdir = Path(args.output_dir).resolve()
    outdir.mkdir(parents=True,exist_ok=True)
    dest = outdir/(input_path.stem+'_v5_tiled_quant_float32.tif')
    metadata = dest.with_suffix('.json')
    if dest.exists() or metadata.exists():
        raise FileExistsError(f'Existing result or metadata: {dest}')
    started = time.monotonic()
    print(f'[READ] {input_path}',flush=True)
    raw = tifffile.imread(input_path).astype(np.float32)
    if raw.ndim != 3 or len(raw)<2 or not np.isfinite(raw).all():
        raise ValueError('Input must be finite [T,H,W], T >= 2')
    lo,scale = float(raw.min()),float(raw.max()-raw.min())
    if scale<=0:
        raise ValueError('Constant input')
    shape = raw.shape
    print(f'[READ DONE] shape={shape}; GPUs={gpus}; preparing shared input...',flush=True)
    # Temporary files live on the same filesystem as the final result.
    with tempfile.TemporaryDirectory(prefix='.v5_4gpu_',dir=str(outdir)) as temp:
        temp = Path(temp)
        np.subtract(raw,lo,out=raw)
        np.divide(raw,scale,out=raw)
        np.save(temp/'input.npy',raw)
        del raw
        mapped = np.lib.format.open_memmap(temp/'output.npy',mode='w+',dtype=np.float32,shape=shape)
        del mapped
        job = dict(source=str(source),model=str(model),gpus=gpus,
                   input_npy=str(temp/'input.npy'),output_npy=str(temp/'output.npy'),
                   lo=lo,scale=scale,batch_size=args.batch_size)
        job_path = temp/'job.json'
        job_path.write_text(json.dumps(job),encoding='utf-8')
        processes = []
        try:
            for rank,gpu in enumerate(gpus):
                env = os.environ.copy()
                env['CUDA_VISIBLE_DEVICES'] = gpu
                env['PYTHONUNBUFFERED'] = '1'
                env.setdefault('OMP_NUM_THREADS','4')
                processes.append(subprocess.Popen([sys.executable,str(Path(__file__).resolve()),
                    '--worker_job',str(job_path),'--rank',str(rank)],env=env))
            while True:
                codes = [p.poll() for p in processes]
                failures = [(i,c) for i,c in enumerate(codes) if c is not None and c != 0]
                if failures:
                    raise RuntimeError(f'GPU worker failed: {failures}; see traceback above')
                if all(c is not None for c in codes):
                    break
                time.sleep(.5)
        finally:
            for p in processes:
                if p.poll() is None:
                    p.terminate()
            for p in processes:
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()
        records = [json.loads((temp/f'worker_{r}.json').read_text(encoding='utf-8')) for r in range(len(gpus))]
        for r,record in enumerate(records):
            assert (record['first'],record['end']) == frame_bounds(shape[0],r,len(gpus))
            assert all(record[k]==records[0][k] for k in ('epoch','crop','mode','t_win'))
        predictions = np.load(temp/'output.npy',mmap_mode='r')
        print(f'[SAVE] All GPUs done. Writing {dest}',flush=True)
        staged = temp/'complete.tif'
        tifffile.imwrite(staged,predictions,photometric='minisblack',metadata={'axes':'TYX'})
        info = dict(model=str(model),epoch=records[0]['epoch'],input=str(input_path),
                    raw_min=lo,raw_scale=scale,pred_min=float(predictions.min()),pred_max=float(predictions.max()),
                    mode=records[0]['mode'],t_win=records[0]['t_win'],crop=records[0]['crop'],
                    inference_mode='tiled',quantitative_clipped=False,amplitude_multiplier=1.0,
                    gpus=gpus,workers=records,seconds=time.monotonic()-started)
        del predictions
        # Exclusive publication: never overwrite another completed result.
        os.link(str(staged),str(dest))
        with metadata.open('x',encoding='utf-8') as f:
            json.dump(info,f,indent=2)
    print(f'[DONE] {dest}; total elapsed={duration(time.monotonic()-started)}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',default=str(Path(__file__).with_name('astrodenoise.py')))
    p.add_argument('--model_path')
    p.add_argument('--input_tiff')
    p.add_argument('--output_dir')
    p.add_argument('--gpus',default=os.getenv('CUDA_VISIBLE_DEVICES','0,1,2,3'))
    p.add_argument('--batch_size',type=int,default=1)
    p.add_argument('--worker_job',help=argparse.SUPPRESS)
    p.add_argument('--rank',type=int,default=0,help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.batch_size<1:
        p.error('--batch_size must be positive')
    if a.worker_job:
        worker(a.worker_job,a.rank)
    else:
        if not all((a.model_path,a.input_tiff,a.output_dir)):
            p.error('--model_path, --input_tiff and --output_dir are required')
        parent(a)


if __name__ == '__main__':
    main()
