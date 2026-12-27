"""Offline Wan A/B test. Run explicitly with the video environment on an idle HIP device."""
import argparse
from contextlib import contextmanager
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

import av
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from launcher.diffusion import VideoBackend, launch, normalize_request, video_payload


def compare(reference, candidate):
    """Check decoded pixels, frame timing and the error in successive frame differences."""
    count = changed = total = absolute = squared = temporal = peak = 0
    previous = None
    with av.open(io.BytesIO(reference)) as a, av.open(io.BytesIO(candidate)) as b:
        for x, y in itertools.zip_longest(a.decode(video=0), b.decode(video=0)):
            if x is None or y is None or (x.width, x.height, x.pts, x.time_base) != (y.width, y.height, y.pts, y.time_base):
                raise ValueError('Frame count, shape or timestamp mismatch')
            error = x.to_ndarray(format='rgb24').astype(np.int16) - y.to_ndarray(format='rgb24')
            magnitude = np.abs(error)
            count += 1
            total += error.size
            changed += np.count_nonzero(error)
            absolute += int(magnitude.sum())
            squared += int(np.square(error, dtype=np.int32).sum())
            peak = max(peak, int(magnitude.max()))
            if previous is not None:
                temporal += int(np.abs(error - previous).sum())
            previous = error
    if count < 2:
        raise ValueError('Missing video frames')
    return dict(frames=count, changed_channels=changed, max_error=peak, mae=absolute / total,
                psnr_db=10 * math.log10(255**2 * total / squared) if squared else 'inf',
                temporal_mae=temporal / (total - previous.size))


@contextmanager
def monitor(path):
    done = threading.Event()
    peaks = {}
    stage = 'startup'

    def progress(update):
        nonlocal stage
        stage = update['stage']

    def sample():
        while not done.is_set():
            key = stage
            peaks[key] = max(peaks.get(key, 0), int(path.read_text()) / 2**20)
            done.wait(.02)

    int(path.read_text())
    thread = threading.Thread(target=sample)
    thread.start()
    try:
        yield progress, peaks
    finally:
        done.set()
        thread.join()


def measure(worker, args, options, payloads, reuse):
    backend = VideoBackend(worker.resolve(), args.models.resolve(), args.device)
    with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryFile() as log:
        with monitor(args.vram) as (progress, peaks):
            start = time.monotonic()
            clips = []
            for batch in ([payloads] if reuse else [[payload] for payload in payloads]):
                with launch(backend, options, directory, log) as process:
                    for payload in batch:
                        clips.append(process.generate(payload, progress, threading.Event()))
            elapsed = time.monotonic() - start
        log.seek(0)
        text = log.read().decode(errors='replace')
        return clips, dict(seconds=elapsed, peak_mib=max(peaks.values()), stage_mib=peaks,
                          budget_gib=options['max_vram'], encoder_hits=text.count('conditioning cache hit'),
                          kv_builds=text.count('kv=build'), kv_hits=text.count('kv=hit'),
                          retries=text.count('capacity retry'), rolling='Wan rolling VAE' in text,
                          stages=re.findall(r'\b(?:sample|vae_decode|encode_prompt) completed in [\d.]+ [ms]+', text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('request', type=Path, help='Single-clip KVMem request JSON')
    parser.add_argument('vram', type=Path, help='AMD mem_info_vram_used sysfs file')
    parser.add_argument('--candidate', type=Path, default=ROOT / 'build-video-hip/bin/sd-server')
    parser.add_argument('--models', type=Path, default=ROOT / 'models/video/Wan2.2-TI2V-5B')
    parser.add_argument('--device', default='ROCm0')
    parser.add_argument('--candidate-vram', type=float, help='Override only the candidate budget in GiB')
    parser.add_argument('--pair', action='store_true', help='Repeat with seed + 1, reusing only the candidate process')
    parser.add_argument('--runs', type=int, default=3)
    args = parser.parse_args()
    options, image = normalize_request(json.loads(args.request.read_text()))
    if args.runs < 1 or options['num_frames'] > 121 or any(options[k] for k in ('audio', 'interpolate', 'upscale')):
        parser.error('Use a positive run count and a single raw Wan clip of up to 121 frames')
    candidate = options
    if args.candidate_vram is not None:
        candidate, _ = normalize_request(dict(options, max_vram=args.candidate_vram))
    payloads = [video_payload(options, image)]
    if args.pair:
        payloads.append(dict(payloads[0], seed=(options['seed'] + 1) % 2**32))
    os.environ['KVMEM_WAN_PROFILE'] = '1'
    for i in range(args.runs):
        workers = [('baseline', args.baseline), ('candidate', args.candidate)]
        clips, result = {}, dict(run=i + 1, seed=options['seed'])
        for name, worker in (reversed(workers) if i % 2 else workers):
            new = name == 'candidate'
            clips[name], result[name] = measure(worker, args, candidate if new else options, payloads, new)
        result['quality'] = [compare(x, y) for x, y in zip(clips['baseline'], clips['candidate'])]
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
