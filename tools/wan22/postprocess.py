"""Benchmark MMAudio and RIFE on one silent Wan WebM, producing a new MP4."""

import argparse
import json
import os
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import av
import torch


@contextmanager
def track_vram(path):
    if path is None:
        yield
        return
    stop = threading.Event()
    initial = int(path.read_text())
    peak = initial

    def sample():
        nonlocal peak
        while not stop.wait(0.02):
            peak = max(peak, int(path.read_text()))

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join()
        print(json.dumps(dict(vram_initial=initial, vram_peak=peak, vram_final=int(path.read_text()))))


@contextmanager
def measure(stage):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    yield
    torch.cuda.synchronize()
    end = time.perf_counter()
    print(json.dumps(dict(stage=stage, seconds=end - start, end=end,
                          allocated=torch.cuda.max_memory_allocated(),
                          reserved=torch.cuda.max_memory_reserved())), flush=True)


def read_wan(path):
    frames = []
    with av.open(path) as source:
        if not source.streams.video:
            raise ValueError('Input does not contain video')
        stream = source.streams.video[0]
        stream.codec_context.thread_type = 'AUTO'
        fps = stream.guessed_rate
        if not fps or fps.denominator != 1 or not 1 <= fps.numerator <= 60:
            raise ValueError('Expected a Wan video with integer FPS')
        fps = fps.numerator
        for frame in source.decode(stream):
            if (len(frames) >= 121 or frame.width > 1280 or frame.height > 1280
                    or frame.width * frame.height > 1280 * 704 or frame.width % 2 or frame.height % 2):
                raise ValueError('Input exceeds the Wan console limits or has odd dimensions')
            if frame.time is None or abs(frame.time - len(frames) / fps) > 0.001:
                raise ValueError('Expected constant frame rate starting at zero')
            if frames and frames[0].shape[:2] != (frame.height, frame.width):
                raise ValueError('Frame dimensions changed')
            frames.append(frame.to_ndarray(format='rgb24'))
    if not frames:
        raise ValueError('The video has no decodable frames')
    return frames, fps


def encode(path, frames, fps, waveform, rate, shape):
    with av.open(path, 'w', format='mp4') as output:
        video = output.add_stream('libx264', rate=fps, options={'preset': 'veryfast', 'crf': '16'})
        video.codec_context.height, video.codec_context.width = shape[:2]
        video.codec_context.pix_fmt = 'yuv420p'
        if waveform is not None:
            audio = output.add_stream('aac', rate=rate)
            audio.codec_context.layout = 'mono'
            audio.codec_context.bit_rate = 160000
            samples = av.AudioFrame.from_ndarray(waveform[None], format='fltp', layout='mono')
            samples.sample_rate = rate
            samples.pts = 0
            output.mux(audio.encode(samples))
            output.mux(audio.encode())

        def write(index, rgb):
            frame = av.VideoFrame.from_ndarray(rgb, format='rgb24')
            frame.pts = index
            output.mux(video.encode(frame))

        # A single encoder preserves order. Queue at most one source/interpolated
        # pair so RGB conversion and encoding can overlap the next GPU call.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = deque()
            for index, rgb in enumerate(frames):
                if len(pending) == 2:
                    pending.popleft().result()
                pending.append(pool.submit(write, index, rgb))
            for future in pending:
                future.result()
        output.mux(video.encode())


def initialize(device=0):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('A ROCm build of PyTorch and a visible AMD GPU are required')
    torch.cuda.set_device(device)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    torch.set_num_threads(min(torch.get_num_threads(), 6))


class Pipeline:
    """Only CPU weights survive a request. All clip-specific data stays local."""
    def __init__(self, root, reference=False):
        self.root = root
        self.reference = reference
        self.audio = self.rife = None

    def prepare(self, source, audio, interpolate):
        with measure('decode'):
            frames, fps = read_wan(source)
            inputs = None
            if audio:
                if not 0.64 <= len(frames) / fps <= 8:
                    raise ValueError('Use a clip of 0.64 to 8 seconds for MMAudio')
                from audio import video_inputs
                inputs = video_inputs(frames, fps)
        if audio and self.audio is None:
            with measure('audio.prepare'):
                from audio import load_audio
                self.audio = load_audio(self.root)
        if interpolate and self.rife is None:
            with measure('rife.prepare'):
                from interpolate import load_rife
                self.rife = load_rife(self.root, self.reference)
        return frames, fps, inputs

    def render(self, clip, output, prompt, seed, steps, interpolate, progress):
        frames, fps, inputs = clip
        waveform = rate = None
        if inputs is not None:
            from audio import generate_audio
            progress('audio')
            waveform = generate_audio(self.audio, inputs, prompt, seed, steps, measure, self.reference)
            rate = inputs[0].sampling_rate
        shape = frames[0].shape
        if interpolate:
            from interpolate import Interpolator
            progress('interpolate')
            with measure('rife.load'):
                interpolator = Interpolator(self.rife, shape)
            try:
                with measure('rife.encode'):
                    encode(output, interpolator.frames(frames), fps * 2, waveform, rate, shape)
            finally:
                with measure('rife.release'):
                    del interpolator
                    self.rife.cpu()
                    torch.cuda.empty_cache()
        else:
            progress('mux')
            encode(output, frames, fps, waveform, rate, shape)
            torch.cuda.empty_cache()
        factor = 2 if interpolate else 1
        return dict(fps=fps * factor, frames=len(frames) * factor,
                    samples=len(waveform) if waveform is not None else 0)


@torch.inference_mode()
def run(args, output):
    initialize()
    pipeline = Pipeline(args.models, args.reference)
    clip = pipeline.prepare(args.source, True, True)
    for index in range(args.cycles):
        start = time.perf_counter()
        result = pipeline.render(clip, output, args.prompt, args.seed, args.steps, True, lambda _: None)
        print(json.dumps(dict(cycle=index + 1, seconds=time.perf_counter() - start, **result)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--vram-file', type=Path, help='AMD sysfs mem_info_vram_used to sample every 20 ms')
    parser.add_argument('--prompt', required=True, help='Describe the desired ambient sounds')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=25)
    parser.add_argument('--cycles', type=int, default=1, help='Repeat with CPU weights cached, saving the last run')
    parser.add_argument('--reference', action='store_true', help='Resident audio models, separate CFG, FP32 RIFE')
    args = parser.parse_args()
    if args.cycles < 1 or args.steps < 1:
        parser.error('steps and cycles must be positive')
    if args.output.suffix.lower() != '.mp4' or args.output.exists():
        parser.error('Choose a new .mp4 file')
    with tempfile.TemporaryDirectory(dir=args.output.parent) as folder:
        output = Path(folder) / 'result.mp4'
        with track_vram(args.vram_file):
            run(args, output)
        os.link(output, args.output)  # atomically publish without overwriting an existing file


if __name__ == '__main__':
    main()
