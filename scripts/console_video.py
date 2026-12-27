"""Serial Wan generation and optional postprocessing on the console's GPU."""
from collections import deque
from contextlib import ExitStack
import base64
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time

from launcher.diffusion import (POST_DEFAULTS, VideoBackend, VideoMemoryError, launch, normalize_request,
                                segment_frames, video_payload, wan_budget)
from console_memory import OOM

JOB_PATH = re.compile(r'/v1/videos/(video_[0-9a-f]{24})(?:/(content|original|cancel|postprocess))?')
TERMINAL = ('completed', 'cancelled', 'failed')
MAX_VIDEO_REQUEST = 24 * 1024 * 1024


def selected_gpu(rows, device):
    """Map a logical ROCm ordinal through the process visibility masks."""
    if not re.fullmatch(r'ROCm[0-9]+', device):
        return None
    visible = [row for row in rows if row.get('vendor') == 'amd']
    for mask in (os.getenv('ROCR_VISIBLE_DEVICES'), os.getenv('HIP_VISIBLE_DEVICES', os.getenv('CUDA_VISIBLE_DEVICES'))):
        if mask is None:
            continue
        selected = []
        for item in mask.split(','):
            name = item.strip()
            if name.isdecimal() and len(name) < 6 and int(name) < len(visible):
                selected.append(visible[int(name)])
            else:
                matches = [row for row in visible if name and row.get('uuid') == name]
                if len(matches) != 1:
                    return None
                selected.extend(matches)
        visible = selected
    index = int(device[4:])
    return visible[index] if index < len(visible) else None


def valid_file(path, size):
    return not path.is_symlink() and path.is_file() and size == path.stat().st_size


def default_backend(root, worker=None, model_dir=None, device='ROCm0'):
    binary = 'sd-server.exe' if os.name == 'nt' else 'sd-server'
    if worker is None:
        worker = root / 'workers' / 'diffusion' / binary
        if not worker.is_file():
            worker = root / 'build-video-hip' / 'bin' / binary
    model_dir = model_dir or root / 'models' / 'video' / 'Wan2.2-TI2V-5B'
    return VideoBackend(worker.resolve(), model_dir.resolve(), device)


class VideoQueue:
    def __init__(self, control, private_log, backend=None, post_dir=None):
        self.control = control
        self.private_log = private_log
        self.backend = backend or default_backend(control.backend_root)
        self.directory = control.state_dir / 'videos'
        self.records = {}
        self.pending = deque()
        self.thread = None
        self.active = None
        self.gpu_snapshot = None
        self.segment = None
        self._continuation = None
        self.cancelled = threading.Event()
        self.closing = False
        self.lock = control.lock
        self.post = None
        if sys.platform == 'linux':
            from launcher.video_post import PostProcessor
            self.post = PostProcessor(control.state_dir, private_log, self.backend.device, post_dir)
        if self.directory.is_symlink():
            return
        for path in self.directory.glob('video_*.json'):
            if not JOB_PATH.fullmatch('/v1/videos/' + path.stem) or path.is_symlink():
                continue
            try:
                record = json.loads(path.read_text(encoding='utf-8'))
                if (not isinstance(record, dict) or record.get('id') != path.stem
                        or not isinstance(record.get('options'), dict)
                        or not isinstance(record.get('created'), (int, float))):
                    continue
                original = record.get('original_bytes', record.get('bytes'))
                if not valid_file(path.with_suffix('.webm'), original):
                    continue
                if record.get('status') == 'completed':
                    if record.get('format') == 'mp4' and not valid_file(path.with_suffix('.mp4'), record.get('bytes')):
                        continue
                elif record.get('status') not in ('failed', 'cancelled') or 'original_bytes' not in record:
                    continue
                self.records[path.stem] = record
            except (OSError, ValueError):
                continue

    def ensure_llm_allowed(self):
        with self.lock:
            if any(r['status'] not in TERMINAL and r['options']['exclusive'] for r in self.records.values()):
                raise ValueError('An exclusive video job is queued or running')
            if self.post:
                self.post.release_idle()

    def gpu(self):
        if self.gpu_snapshot:
            return selected_gpu(self.gpu_snapshot().get('gpus', []), self.backend.device)

    def _available(self):
        gpu = self.gpu()
        if not gpu or not gpu.get('total_bytes') or gpu.get('used_bytes') is None:
            return None
        used = gpu['used_bytes']
        # A sample taken during the previous pass can lag process exit by a
        # second. Check the same physical device before evicting a warm cache.
        pci = gpu.get('pci_bus_id')
        if gpu.get('source') == 'linux-amd-sysfs' and pci:
            try:
                used = int((Path('/sys/bus/pci/devices') / pci / 'mem_info_vram_used').read_text())
            except (OSError, ValueError):
                pass
        return gpu['total_bytes'], gpu['total_bytes'] - used

    def config(self):
        return dict(self.backend.inspect(), gpu=self.gpu(), post=self.post.inspect() if self.post else None)

    def configure(self, data):
        if not self.post:
            raise ValueError('Video postprocessing requires Linux HIP')
        self.post.configure(data)
        return self.config()

    def snapshot(self, job_id=None):
        with self.lock:
            if job_id is not None:
                record = self.records.get(job_id)
                return dict(record) if record else None
            return {'data': sorted((dict(r) for r in self.records.values()),
                                   key=lambda r: r['created'], reverse=True)}

    def submit(self, data, source_id=None):
        if source_id:
            with self.lock:
                source = self.records.get(source_id)
                if not source or (source['status'] != 'completed' and 'original_bytes' not in source):
                    raise ValueError('Original video unavailable')
            if not isinstance(data, dict) or data.keys() - POST_DEFAULTS.keys() - {'exclusive', 'vram_wait'}:
                raise ValueError('Only postprocessing options, vram_wait and exclusive are accepted')
            data = {**source['options'], **POST_DEFAULTS, **data}
        options, image = normalize_request(data)
        if not source_id and options['num_frames'] > 121 and (not self.post or not self.post.inspect()['segments']):
            raise ValueError('Long video requires the PyAV postprocessing environment')
        if options['audio'] or options['interpolate'] or options['upscale']:
            if not self.post:
                raise ValueError('Video postprocessing requires Linux HIP')
            self.post.check(options)
        elif source_id:
            raise ValueError('Select audio, interpolation or upscaling')
        if not source_id and not self.backend.inspect()['ready']:
            raise ValueError('Check sd-server, Q6_K, UMT5 Q8_0 and Wan2.2 VAE in the Video tab')
        with self.lock:
            if source_id and source_id not in self.records:
                raise ValueError('Original video unavailable')
            if self.closing or len(self.pending) >= 4:
                raise ValueError('Video queue is full or shutting down')
            if options['exclusive']:
                state = self.control.status(probe_health=False)
                if state.get('state') in ('starting', 'ready') or state.get('service_error') or state.get('budget_planning'):
                    raise ValueError('Stop the active language service or use shared GPU mode')
            self.directory.mkdir(exist_ok=True, mode=0o700)
            if self.directory.is_symlink():
                raise ValueError('Video output directory must not be a symlink')
            job_id = 'video_' + secrets.token_hex(12)
            record = dict(id=job_id, created=time.time(), status='queued', options=options,
                          mode='i2v' if image else 't2v', progress={'stage': 'queued'})
            if source_id:
                record.update(source_id=source_id, mode=source.get('mode', 't2v'))
            self.records[job_id] = record
            self.pending.append((record, image))
            if self.thread is None:
                self.thread = threading.Thread(target=self._run, name='wan-video', daemon=True)
                self.thread.start()
            return dict(record)

    def cancel(self, job_id):
        with self.lock:
            record = self.records.get(job_id)
            if not record:
                return None
            if record['status'] == 'generating':
                self.cancelled.set()
                record['status'] = 'cancelling'
            elif record['status'] == 'queued':
                self.pending = deque(item for item in self.pending if item[0]['id'] != job_id)
                record['status'] = 'cancelled'
            return dict(record)

    def delete(self, job_id):
        with self.lock:
            record = self.records.get(job_id)
            if not record:
                return None
            if record['status'] not in TERMINAL:
                raise ValueError('Cancel this job before deleting it')
            if any(r.get('source_id') == job_id and r['status'] not in TERMINAL for r in self.records.values()):
                raise ValueError('Original video is in use')
            if self.directory.is_symlink():
                raise ValueError('Invalid video directory')
            for ext in ('.json', '.webm', '.mp4'):
                (self.directory / (job_id + ext)).unlink(missing_ok=True)
            del self.records[job_id]
            return dict(id=job_id, deleted=True)

    def content(self, job_id, original=False):
        with self.lock:
            record = self.records.get(job_id, {})
            if record.get('status') != 'completed' and not (original and 'original_bytes' in record):
                return None
            suffix = '.mp4' if not original and record.get('format') == 'mp4' else '.webm'
            path = self.directory / (job_id + suffix)
            if not self.directory.is_symlink() and path.is_file() and not path.is_symlink():
                return path.open('rb')

    def close(self):
        with self.lock:
            self.closing = True
            for record, _ in self.pending:
                record['status'] = 'cancelled'
            self.pending.clear()
            self.cancelled.set()
            thread = self.thread
        if thread:
            thread.join()
        if self.post:
            self.post.release_idle()

    def _progress(self, value):
        with self.lock:
            self.records[self.active]['progress'] = dict(value, segment=self.segment) if self.segment else value

    def _wait_for_memory(self, options, minimum):
        # Admission threshold only. The HIP allocator remains authoritative.
        timeout = options['vram_wait']
        deadline = time.monotonic() + timeout
        while timeout and not self.cancelled.is_set():
            available = self._available()
            if not available:
                return
            total, free = available
            needed = min(minimum * 2**30, total * .85)
            if free >= needed:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise VideoMemoryError('Timed out waiting for free GPU memory')
            if self.post:
                self.post.release_idle()
            self._progress(dict(stage='waiting_vram', free_gib=round(free / 2**30, 1),
                                need_gib=round(needed / 2**30, 1), remaining=round(remaining)))
            self.cancelled.wait(min(1, remaining))

    def _release_continuation(self):
        if self._continuation:
            resources, _, _ = self._continuation
            self._continuation = None
            resources.close()

    def _generate(self, options, image):
        path = self.directory / 'video.log'
        with ExitStack() as resources:
            if self._continuation:
                _, worker, _ = self._continuation
                resources.callback(self._release_continuation)
                offset = path.stat().st_size
            else:
                log = resources.enter_context(self.private_log(path, truncate=True))
                worker = resources.enter_context(launch(self.backend, options, self.directory, log))
                offset = 0
            try:
                video = worker.generate(video_payload(options, image), self._progress, self.cancelled)
            except (RuntimeError, OSError, http.client.HTTPException) as error:
                # A failed GPU allocation can surface as a generic prompt encoding error.
                with path.open('rb') as stream:
                    stream.seek(max(offset, path.stat().st_size - 32768))
                    tail = stream.read(32768).decode('utf-8', errors='replace')
                # Intermediate prechecks are recoverable. Only diagnose the
                # final attempt, including a rejection before hipMalloc.
                final = tail.rsplit('wan-plan capacity retry:', 1)[-1]
                if (OOM.search(final) or re.search(r'hip(?:Malloc|Error)[^\n]*out of memory', final, re.I)
                        or 'device memory precheck on ' in final or 'device memory precheck on ' in str(error)):
                    raise VideoMemoryError('Insufficient GPU memory. Free VRAM or reduce resolution and frames.') from error
                raise
            if (self.segment == 1 and video and not self.cancelled.is_set()
                    and os.getenv('KVMEM_WAN_REUSE', os.getenv('KVMEM_WAN_PLAN', '1')) == '1'):
                # Owned by this serial job through the bridge only. No worker
                # survives an error, cancellation, second pass or postprocessing.
                self._continuation = (resources.pop_all(), worker, options)
            return video

    def _original(self, record, image, media):
        if 'source_id' in record:
            source = self.directory / (record['source_id'] + '.webm')
            previous = self.records[record['source_id']]
            if not valid_file(source, previous.get('original_bytes', previous.get('bytes'))):
                raise ValueError('Original video unavailable')
            # New variants share the immutable original and can be deleted independently.
            os.link(source, media, follow_symlinks=False)
            return
        options = record['options']
        counts = segment_frames(options['num_frames'])
        if len(counts) == 1:
            self._render_clip(options, image, media)
            return
        folder = media.parent
        # Fail before the first expensive pass if PyAV or PNG support is missing.
        self._bridge('check', folder, counts[0], options)
        self.segment = 1
        try:
            self._render_clip(dict(options, num_frames=counts[0]), image, media)
            if not media.is_file():
                return
            # Only a fully written pass is eligible for recovery.
            media.replace(folder / 'first.webm')
            if self.cancelled.is_set():
                return
            self._bridge('tail', folder, counts[0], options)
            reference = 'data:image/png;base64,' + base64.b64encode((folder / 'tail.png').read_bytes()).decode()
            self.segment = 2
            second = dict(options, num_frames=counts[1], seed=(options['seed'] + 1) % 2**32)
            self._render_clip(second, reference, folder / 'second.webm')
            if not self.cancelled.is_set():
                self._bridge('join', folder, counts[0], options)
                (folder / 'joined.webm').replace(media)
        finally:
            self.segment = None
            self._release_continuation()

    def _bridge(self, action, folder, first_count, options):
        self._progress({'stage': 'preparing' if action == 'check' else 'joining'})
        script = self.post.script.with_name('segments.py')
        with self.private_log(self.directory / 'segments.log', truncate=True) as log:
            result = subprocess.run([self.post.python, '-I', script, action, folder, str(first_count),
                                     str(options['num_frames']), str(options['fps'])],
                                    stdout=log, stderr=log, timeout=30)
        if result.returncode:
            if action == 'check':
                raise RuntimeError('Verify PyAV and Pillow in the video postprocessing environment. See segments.log')
            raise RuntimeError('Could not connect Wan segments. See segments.log')

    def _render_clip(self, options, image, media):
        large = options['width'] * options['height'] > 832 * 480 or options['num_frames'] > 65
        # A live worker already owns its working set. Waiting for that same
        # amount again would deadlock against our own resident weights.
        if not self._continuation:
            self._wait_for_memory(options, 8 if large else 6)
        if self.cancelled.is_set():
            return
        self._progress({'stage': 'loading'})
        plan = options
        if self._continuation:
            previous = self._continuation[2]
            plan = dict(options, offload=previous['offload'], max_vram=previous['max_vram'])
        elif not options['max_vram'] and options['offload'] == 'auto':
            available = self._available()
            if available:
                total, free = (value / 2**30 for value in available)
                budget = wan_budget(options, total, free)
                if budget:
                    plan = dict(options, max_vram=budget)
        budgeted = plan
        if self.post and not self._continuation:
            plan = self.post.wan_options(plan)
        try:
            video = self._generate(plan, image)
        except VideoMemoryError:
            if self.cancelled.is_set():
                return
            reclaimed = self.post and self.post.release_idle()
            if not reclaimed and not (options['vram_wait'] and self._available()):
                raise
            retry = budgeted
            if not reclaimed:
                # A different process may have started after admission. Free
                # device weights without changing the seed or clip dimensions.
                if options['offload'] != 'auto':
                    raise
                retry = dict(options, offload='cpu', max_vram=min(options['max_vram'] or 8, 8))
            self._wait_for_memory(options, 8 if large else 6)
            if self.cancelled.is_set():
                return
            self._progress({'stage': 'loading'})
            video = self._generate(retry, image)
        if not self.cancelled.is_set():
            media.write_bytes(video)

    def _execute(self, record, image):
        options = record['options']
        with tempfile.TemporaryDirectory(dir=self.directory) as staging:
            media = Path(staging) / (record['id'] + '.webm')
            first = media.with_name('first.webm')
            completed = dict(record, status='completed', format='webm')
            original_ready = False
            try:
                self._original(record, image, media)
                original_ready = media.is_file()
                if original_ready and (options['audio'] or options['interpolate'] or options['upscale']):
                    minimum = 3 if options['audio'] or options['upscale'] else 1
                    self._wait_for_memory(options, minimum)
                    if not self.cancelled.is_set():
                        result = self.post.run(media, options, self._progress, self.cancelled)
                        completed.update(format='mp4', post=result)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError, http.client.HTTPException) as error:
                if 'source_id' in record or not (original_ready or first.is_file()):
                    raise
                completed.update(status='failed', error=str(error)[:512])
                if isinstance(error, VideoMemoryError):
                    completed['error_code'] = 'insufficient_vram'
            if not original_ready and first.is_file():
                first.replace(media)
                completed.update(requested_frames=options['num_frames'],
                                 options=dict(options, num_frames=segment_frames(options['num_frames'])[0]))
                original_ready = True
            with self.lock:
                if self.cancelled.is_set():
                    if 'source_id' in record or not original_ready:
                        return
                    completed.update(status='cancelled', format='webm')
                    for key in ('post', 'error', 'error_code'):
                        completed.pop(key, None)
                files = [media]
                if completed['format'] == 'mp4':
                    files.append(media.with_suffix('.mp4'))
                if completed['format'] == 'mp4' or completed['status'] != 'completed':
                    completed['original_bytes'] = media.stat().st_size
                completed['bytes'] = files[-1].stat().st_size
                completed.update(finished=time.time(), progress={'stage': completed['status']})
                metadata = media.with_suffix('.json')
                metadata.write_text(json.dumps(completed, ensure_ascii=False), encoding='utf-8')
                # Commit metadata last so recovery sees only complete results.
                published = []
                try:
                    for path in files:
                        published.append(path.replace(self.directory / path.name))
                    metadata.replace(self.directory / metadata.name)
                except OSError:
                    for path in published:
                        path.unlink(missing_ok=True)
                    raise
                record.update(completed)

    def _run(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.thread = None
                    return
                record, image = self.pending.popleft()
                self.active = record['id']
                self.cancelled.clear()
                record.update(status='generating', started=time.time(), progress={'stage': 'loading'})
            try:
                self._execute(record, image)
            except (OSError, RuntimeError, ValueError, LookupError, TypeError, AttributeError, http.client.HTTPException,
                    subprocess.SubprocessError) as error:
                with self.lock:
                    if record['status'] not in TERMINAL and not self.cancelled.is_set():
                        record.update(status='failed', error=str(error)[:512])
                        if isinstance(error, VideoMemoryError):
                            record['error_code'] = 'insufficient_vram'
            finally:
                with self.lock:
                    if record['status'] not in TERMINAL and self.cancelled.is_set():
                        record['status'] = 'cancelled'
                    self.active = None
