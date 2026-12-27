"""Own one optional Wan postprocessor. All model imports stay in its HIP environment."""
import json
import math
import os
from pathlib import Path
import re
import socket
import tempfile
import threading
import time

from launcher.diffusion import POST_DEFAULTS, VideoMemoryError, output_size
from launcher.process_linux import OwnedProcess

DEFAULT_IDLE = 120
WEIGHTS = {
    'audio': {
        'mmaudio_large_44k_v2.pth': 4122474715, 'v1-44.pth': 1221942998,
        'synchformer_state_dict.pth': 950058171, 'open_clip_pytorch_model.bin': 3947081637,
        'bigvgan_generator.pt': 489041291, 'config.json': 1403, 'open_clip_config.json': 735,
    },
    'interpolate': {'flownet_v4.25.pkl': 24636301},
    'upscale': {'realesr-general-x4v3.pth': 4885111, 'realesr-general-wdn-x4v3.pth': 4885111},
}


def idle_seconds(value):
    if type(value) is not int or not 0 <= value <= 86400:
        raise ValueError('Expected idle_seconds between 0 and 86400')
    return value


class PostProcessor:
    def __init__(self, state_dir, private_log, device, root=None):
        data_home = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share'))
        self.root = (root or data_home / 'kvmem/wan22-post').absolute()
        self.python = self.root / 'venv/bin/python'
        self.script = Path(__file__).resolve().parents[2] / 'tools/wan22/worker.py'
        self.device = str(device)
        self.settings = state_dir / 'video-post.json'
        self.private_log = private_log
        self.log = state_dir / 'videos/postprocess.log'
        self.lock = threading.Lock()
        self.process = self.channel = self.timer = None
        self.busy = False
        self.last_used = 0
        self.loaded = []
        try:
            self.idle = idle_seconds(json.loads(self.settings.read_text())['idle_seconds'])
        except (OSError, KeyError, TypeError, ValueError):
            self.idle = DEFAULT_IDLE

    def _missing(self, feature):
        paths = [self.python, self.script]
        if feature == 'audio':
            paths.append(self.root / 'MMAudio/mmaudio/model/networks.py')
        elif feature == 'interpolate':
            paths.extend(self.root / 'rife425' / name for name in ('IFNet_HDv3_v4_25.py', 'warplayer.py'))
        elif feature == 'upscale':
            paths.append(self.script.with_name('upscale.py'))
        missing = [str(path) for path in paths if not path.is_file()]
        if not os.access(self.python, os.X_OK) and str(self.python) not in missing:
            missing.append(str(self.python))
        if not re.fullmatch(r'ROCm[0-9]+', self.device):
            missing.append('ROCm device')
        for name, size in WEIGHTS[feature].items():
            path = self.root / 'models' / name
            try:
                if path.is_file() and path.stat().st_size == size:
                    continue
            except OSError:
                pass
            missing.append(str(path))
        return missing

    def check(self, options):
        for key in WEIGHTS:
            if options[key] and (missing := self._missing(key)):
                raise ValueError('Missing or invalid postprocessing component: ' + missing[0])

    def inspect(self):
        missing = {key: self._missing(key) for key in WEIGHTS}
        segments = os.access(self.python, os.X_OK) and self.script.with_name('segments.py').is_file()
        with self.lock:
            if not self.busy and self.process and self.process.poll() is not None:
                self._stop()
            remaining = self.idle + self.last_used - time.monotonic()
            return dict(missing=missing, segments=segments, idle_seconds=self.idle, loaded=self.loaded,
                        state='busy' if self.busy else 'idle' if self.process else 'stopped',
                        remaining_seconds=max(0, math.ceil(remaining)) if self.timer else None)

    def configure(self, data):
        with self.lock:
            if isinstance(data, dict) and set(data) == {'idle_seconds'}:
                seconds = idle_seconds(data['idle_seconds'])
                with tempfile.TemporaryDirectory(dir=self.settings.parent) as temp:
                    path = Path(temp) / self.settings.name
                    path.write_text(json.dumps(data), encoding='utf-8')
                    path.replace(self.settings)
                self.idle = seconds
                self._schedule()
            elif isinstance(data, dict) and set(data) == {'release'} and data['release'] is True:
                if self.busy:
                    raise ValueError('Postprocessing is running')
                self._stop()
            else:
                raise ValueError('Expected idle_seconds or release')

    def _cancel_timer(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None

    def _schedule(self):
        # Called with the cache lock. A cancelled timer can be waiting for the
        # lock, so its callback must check that it still owns the deadline.
        self._cancel_timer()
        if self.busy or self.process is None:
            return
        delay = self.last_used + self.idle - time.monotonic()
        if delay <= 0:
            self._stop()
            return
        self.timer = threading.Timer(delay, self._expire)
        self.timer.daemon = True
        self.timer.start()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._stop()

    def _stop(self):
        self._cancel_timer()
        if self.channel:
            self.channel.close()
            self.channel = None
        if self.process:
            self.process.close()
            self.process = None
        self.loaded = []

    def release_idle(self):
        with self.lock:
            if self.busy:
                return False
            cached = self.process is not None
            self._stop()
            return cached

    def wan_options(self, options):
        """Choose an allocation plan without mutating the saved user options."""
        with self.lock:
            if not self.process:
                return options
            # HIP sees the same logical device as Wan, including visibility masks.
            # Keep 12 GiB for automatic placement or 8 GiB for offloaded weights.
            # The measured VAE peak extends beyond the managed graph budget.
            automatic = not options['max_vram'] and options['offload'] == 'auto'
            budget = options['max_vram'] or (12 if automatic else 8)
            reserve = 3 if automatic else 1
            try:
                self.channel.sendall(b'{"memory":true}')
                if self._receive()['free'] >= (budget + reserve) * 2**30:
                    # Negative sd-server values reserve space against live free
                    # memory at allocation time, including its own HIP context.
                    return dict(options, max_vram=-reserve) if automatic else options
            except (RuntimeError, OSError, ValueError, KeyError):
                pass
            self._stop()
            return options

    def _start(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (self.root, self.root / 'MMAudio'))),
                   HF_HUB_OFFLINE='1', OMP_NUM_THREADS='6', OPENBLAS_NUM_THREADS='1', PYTHONNOUSERSITE='1')
        args = ['-B', '-u', str(self.script), str(self.root / 'models'), self.device[4:]]
        self.channel, peer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.channel.settimeout(0.25)
        with peer, self.private_log(self.log, truncate=True) as log:
            self.process = OwnedProcess(self.python, log, env, args=args, stdin=peer, cwd=self.root)

    def _receive(self):
        packet = self.channel.recv(8192)
        if not packet:
            raise RuntimeError('Postprocessor exited. See postprocess.log')
        response = json.loads(packet)
        if not isinstance(response, dict):
            raise ValueError('Invalid postprocessor message')
        if 'error' in response:
            if response.get('oom'):
                raise VideoMemoryError('Insufficient GPU memory for postprocessing')
            raise RuntimeError(response['error'] or 'Postprocessing failed. See postprocess.log')
        return response

    def run(self, source, options, progress, cancelled):
        keys = (*POST_DEFAULTS, 'width', 'height', 'num_frames', 'fps', 'seed')
        request = {key: options[key] for key in keys}
        if options['upscale']:
            request['target'] = output_size(options['width'], options['height'])
        start = time.monotonic()
        progress({'stage': 'post_loading'})
        with self.lock:
            self._cancel_timer()
            if self.process and self.process.poll() is not None:
                self._stop()
            reused = self.process is not None
            self.busy = True
        success = False
        try:
            if not reused:
                self._start()
            self.channel.sendall(json.dumps(dict(request, source=str(source)), ensure_ascii=False).encode())
            while not cancelled.is_set():
                if time.monotonic() - start >= 600:
                    raise RuntimeError('Postprocessing timed out. See postprocess.log')
                try:
                    message = self._receive()
                except TimeoutError:
                    continue
                if 'stage' in message:
                    progress(message)
                    continue
                result = message.get('result')
                factor = options['interpolation_factor'] if options['interpolate'] else 1
                samples = round(options['num_frames'] / options['fps'] * 44100) if options['audio'] else 0
                expected = dict(frames=options['num_frames'] * factor, fps=options['fps'] * factor, samples=samples)
                if options['upscale']:
                    expected['width'], expected['height'] = request['target']
                if result != expected or not source.with_suffix('.mp4').stat().st_size:
                    raise ValueError('Invalid postprocessor result')
                success = True
                return dict(result, reused=reused, seconds=time.monotonic() - start)
        finally:
            with self.lock:
                self.busy = False
                if success and not cancelled.is_set():
                    self.loaded = [name for name, key in [('MMAudio', 'audio_loaded'), ('RIFE', 'rife_loaded'),
                                                          ('Real-ESRGAN', 'upscale_loaded')]
                                   if message.get(key)]
                    self.last_used = time.monotonic()
                    self._schedule()
                else:
                    self._stop()
