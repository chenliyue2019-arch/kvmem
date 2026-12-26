"""Wan2.2 TI2V-5B launch plan and private stable-diffusion.cpp worker."""
import base64
from contextlib import contextmanager
from dataclasses import dataclass
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import sys
import tempfile
import time

MODEL = 'wan2.2-ti2v-5b'
POST_DEFAULTS = dict(audio=False, audio_prompt='', audio_steps=25, interpolate=False)
# File names from QuantStack, city96 and Comfy-Org. Both ComfyUI and flat
# layouts are accepted. Only the console operator chooses the model root.
COMPONENTS = {
    'diffusion_models': ('Wan2.2-TI2V-5B-Q6_K.gguf', 4211683680, b'wan'),
    'text_encoders': ('umt5-xxl-encoder-Q8_0.gguf', 6043068256, b't5encoder'),
    'vae': ('wan2.2_vae.safetensors', 1409400960, None),
}


class VideoMemoryError(RuntimeError):
    """The selected GPU could not satisfy a video allocation."""


def inspect_models(root):
    result = {}
    for folder, (name, size, architecture) in COMPONENTS.items():
        path = root / folder / name
        if not path.is_file() and (root / name).is_file():
            path = root / name
        error = None
        try:
            if not path.is_file():
                error = 'missing'
            elif path.stat().st_size != size:
                error = 'size'
            else:
                with path.open('rb') as stream:
                    header = stream.read(256)
                if architecture:
                    if not header.startswith(b'GGUF') or b'general.architecture' not in header or architecture not in header:
                        error = 'architecture'
                elif header[8:9] != b'{' or b'data_offsets' not in header:
                    error = 'format'
        except OSError:
            error = 'unreadable'
        result[folder] = dict(path=str(path), name=name, bytes=size, error=error)
    return result


def normalize_request(data):
    if not isinstance(data, dict) or data.get('model', MODEL) != MODEL:
        raise ValueError('Expected a Wan2.2 TI2V-5B request')
    defaults = dict(model=MODEL, prompt='', negative_prompt='', width=832, height=480,
                    num_frames=33, fps=16, steps=20, cfg_scale=6, seed=-1, sampler='euler',
                    flow_shift=3, vae_tiling=True, max_vram=0, max_ram=0, offload='auto',
                    exclusive=False, init_image=None, **POST_DEFAULTS)
    unknown = data.keys() - defaults.keys()
    if unknown:
        raise ValueError('Unknown video option: ' + ', '.join(sorted(unknown)))
    options = {**defaults, **data}
    for field in ('prompt', 'negative_prompt', 'audio_prompt'):
        if (not isinstance(options[field], str) or len(options[field]) > 8192 or
                re.search(r'[\0\ud800-\udfff]', options[field])):
            raise ValueError('Invalid ' + field)
    if not options['prompt'].strip():
        raise ValueError('A text prompt is required')
    ranges = {'width': (128, 1280), 'height': (128, 1280), 'num_frames': (5, 121),
              'fps': (1, 60), 'steps': (1, 100), 'audio_steps': (1, 100), 'seed': (-1, 2**32 - 1),
              'cfg_scale': (1, 30), 'flow_shift': (0.1, 30),
              'max_vram': (0, 1024), 'max_ram': (0, 16384)}
    for field, (lower, upper) in ranges.items():
        value = options[field]
        types = (int, float) if field in ('cfg_scale', 'flow_shift', 'max_vram', 'max_ram') else (int,)
        if type(value) not in types or not lower <= value <= upper:
            raise ValueError(f'Invalid {field} ({lower}–{upper})')
    if options['width'] % 32 or options['height'] % 32 or options['width'] * options['height'] > 1280 * 704:
        raise ValueError('Wan 5B dimensions must be multiples of 32, up to 1280 × 704 pixels in total')
    if options['num_frames'] % 4 != 1:
        raise ValueError('Wan frame count must be 4n + 1')
    if options['sampler'] not in ('euler', 'heun', 'dpm++2m'):
        raise ValueError('Unsupported sampler')
    if options['offload'] not in ('auto', 'cpu', 'disk'):
        raise ValueError('Unsupported weight placement')
    for key in ('vae_tiling', 'exclusive', 'audio', 'interpolate'):
        if type(options[key]) is not bool:
            raise ValueError('Expected boolean ' + key)
    if options['audio'] and not 0.64 <= options['num_frames'] / options['fps'] <= 8:
        raise ValueError('MMAudio requires a duration of 0.64 to 8 seconds')
    if options['seed'] == -1:
        options['seed'] = secrets.randbits(32)
    image = options.pop('init_image')
    if image is not None:
        if not isinstance(image, str) or not re.fullmatch('data:image/(?:png|jpeg|webp);base64', image.partition(',')[0]):
            raise ValueError('Expected a PNG, JPEG or WebP data URL')
        raw = base64.b64decode(image.partition(',')[2], validate=True)
        if not (raw.startswith((b'\x89PNG\r\n\x1a\n', b'\xff\xd8\xff')) or
                (raw.startswith(b'RIFF') and raw[8:12] == b'WEBP')):
            raise ValueError('Invalid image content')
    return options, image


def video_payload(options, image):
    request = {field: options[field] for field in ('prompt', 'negative_prompt', 'width', 'height', 'fps', 'seed')}
    request.update(video_frames=options['num_frames'], init_image=image, output_format='webm',
                   sample_params=dict(sample_method=options['sampler'], scheduler='discrete',
                                      flow_shift=options['flow_shift'], sample_steps=options['steps'],
                                      guidance={'txt_cfg': options['cfg_scale']}),
                   vae_tiling_params=dict(enabled=options['vae_tiling'], temporal_tiling=options['vae_tiling'],
                                          tile_size_w=256, tile_size_h=256, target_overlap=0.25))
    return request


@dataclass(frozen=True)
class VideoBackend:
    worker: Path
    model_dir: Path
    device: str

    def inspect(self):
        components = inspect_models(self.model_dir)
        worker_ok = self.worker.is_file() and os.access(self.worker, os.X_OK)
        supported = sys.platform == 'linux'
        return dict(model=MODEL, directory=str(self.model_dir), components=components,
                    device=self.device, worker=str(self.worker), installed=worker_ok, supported=supported,
                    ready=supported and worker_ok and not any(item['error'] for item in components.values()))

    def command(self, options, port, key_file):
        state = self.inspect()
        if not state['ready']:
            raise ValueError('Check sd-server and all three Wan2.2 model files')
        files = state['components']
        argv = [str(self.worker), '--listen-ip', '127.0.0.1', '--listen-port', str(port),
                '--api-key-file', str(key_file), '--no-media-view', '--max-pending-jobs', '1',
                '--diffusion-model', files['diffusion_models']['path'],
                '--t5xxl', files['text_encoders']['path'], '--vae', files['vae']['path'],
                '--backend', self.device, '--max-vram', str(options['max_vram'] or -1),
                '--max-ram', str(options['max_ram'])]
        if options['offload'] != 'auto':
            argv.extend(['--params-backend', options['offload']])
        return argv


class Worker:
    """Use one loopback-only, authenticated process per job. Exiting frees all GPU buffers."""
    def __init__(self, process, port, key):
        self.process = process
        self.port = port
        self.key = key

    def request(self, path, body=None, timeout=30):
        if self.process.poll() is not None:
            raise RuntimeError(f'sd-server exited ({self.process.returncode}). See video.log')
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=timeout)
        try:
            headers = {'Authorization': 'Bearer ' + self.key, 'Content-Type': 'application/json'}
            payload = json.dumps(body).encode() if body is not None else None
            conn.request('POST' if payload is not None else 'GET', '/sdcpp/v1/' + path, payload, headers)
            response = conn.getresponse()
            data = json.loads(response.read())
            if response.status >= 400:
                raise RuntimeError(str(data.get('error', data))[:512])
            return data
        finally:
            conn.close()

    def generate(self, payload, progress, cancel):
        deadline = time.monotonic() + 120
        while not cancel.is_set():
            try:
                caps = self.request('capabilities', timeout=3)
                break
            except (OSError, http.client.HTTPException):
                if time.monotonic() > deadline:
                    raise RuntimeError('Timed out starting sd-server. See video.log')
                cancel.wait(0.2)
        else:
            return
        if 'webm' not in caps['output_formats_by_mode'].get('vid_gen', []):
            raise RuntimeError('Requires sd-server built with SD_WEBM and SD_WEBP')
        submitted = self.request('vid_gen', payload)
        path = 'jobs/' + submitted['id']
        while not cancel.wait(0.4):
            job = self.request(path)
            progress(job['progress'])
            if job['status'] == 'completed':
                result = job['result']
                video = base64.b64decode(result['b64_json'], validate=True)
                if (not video.startswith(b'\x1aE\xdf\xa3') or result['frame_count'] != payload['video_frames']
                        or result['fps'] != payload['fps']):
                    raise ValueError('Invalid WebM output or frame count / FPS mismatch')
                return video
            if job['status'] in ('failed', 'cancelled'):
                raise RuntimeError(job['error']['message'])
        self.request(path + '/cancel', {}, timeout=3)


@contextmanager
def launch(backend, options, directory, log):
    from launcher.process_linux import OwnedProcess

    with tempfile.TemporaryDirectory(dir=directory) as workdir:
        key = secrets.token_hex(32)
        key_file = Path(workdir) / 'key'
        key_file.write_text(key, encoding='ascii')
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', 0))
            port = probe.getsockname()[1]
        argv = backend.command(options, port, key_file)
        process = OwnedProcess(argv[0], log, args=argv[1:], cwd=workdir)
        try:
            yield Worker(process, port, key)
        finally:
            process.close()
