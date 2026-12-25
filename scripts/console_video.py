"""Serial video generation on the console's GPU, with durable local WebM results."""
from collections import deque
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import threading
import time

from launcher.diffusion import VideoBackend, launch, normalize_request, video_payload
from console_memory import OOM

JOB_PATH = re.compile(r'/v1/videos/(video_[0-9a-f]{24})(?:/(content|cancel))?')
TERMINAL = ('completed', 'cancelled', 'failed')
MAX_VIDEO_REQUEST = 24 * 1024 * 1024


class VideoMemoryError(RuntimeError):
    """A device allocation failed before the worker reported its stage error."""


def default_backend(root, worker=None, model_dir=None, device='ROCm0'):
    binary = 'sd-server.exe' if os.name == 'nt' else 'sd-server'
    if worker is None:
        worker = root / 'workers' / 'diffusion' / binary
        if not worker.is_file():
            worker = root / 'build-video-hip' / 'bin' / binary
    model_dir = model_dir or root / 'models' / 'video' / 'Wan2.2-TI2V-5B'
    return VideoBackend(worker.resolve(), model_dir.resolve(), device)


class VideoQueue:
    def __init__(self, control, private_log, backend=None):
        self.control = control
        self.private_log = private_log
        self.backend = backend or default_backend(control.backend_root)
        self.directory = control.state_dir / 'videos'
        self.records = {}
        self.pending = deque()
        self.thread = None
        self.active = None
        self.cancelled = threading.Event()
        self.closing = False
        self.lock = control.lock
        if self.directory.is_symlink():
            return
        for path in self.directory.glob('video_*.json'):
            if not JOB_PATH.fullmatch('/v1/videos/' + path.stem) or path.is_symlink():
                continue
            try:
                media = path.with_suffix('.webm')
                record = json.loads(path.read_text(encoding='utf-8'))
                if (isinstance(record, dict) and record.get('id') == path.stem and
                        record.get('status') == 'completed' and isinstance(record.get('options'), dict) and
                        isinstance(record.get('created'), (int, float)) and media.is_file() and
                        not media.is_symlink() and record.get('bytes') == media.stat().st_size):
                    self.records[path.stem] = record
            except (OSError, ValueError):
                continue

    def ensure_llm_allowed(self):
        with self.lock:
            if any(r['status'] not in TERMINAL and r['options']['exclusive'] for r in self.records.values()):
                raise ValueError('An exclusive video job is queued or running')

    def snapshot(self, job_id=None):
        with self.lock:
            if job_id is not None:
                record = self.records.get(job_id)
                return dict(record) if record else None
            return {'data': sorted((dict(r) for r in self.records.values()),
                                   key=lambda r: r['created'], reverse=True)}

    def submit(self, data):
        options, image = normalize_request(data)
        if not self.backend.inspect()['ready']:
            raise ValueError('Check sd-server, Q6_K, UMT5 Q8_0 and Wan2.2 VAE in the Video tab')
        with self.lock:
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
            if self.directory.is_symlink():
                raise ValueError('Invalid video directory')
            for ext in ('.webm', '.json'):
                (self.directory / (job_id + ext)).unlink(missing_ok=True)
            del self.records[job_id]
            return dict(id=job_id, deleted=True)

    def content(self, job_id):
        with self.lock:
            if self.records.get(job_id, {}).get('status') != 'completed':
                return None
            path = self.directory / (job_id + '.webm')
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

    def _progress(self, value):
        with self.lock:
            self.records[self.active]['progress'] = value

    def _generate(self, options, image):
        path = self.directory / 'video.log'
        with self.private_log(path, truncate=True) as log:
            try:
                with launch(self.backend, options, self.directory, log) as worker:
                    return worker.generate(video_payload(options, image), self._progress, self.cancelled)
            except (RuntimeError, OSError, http.client.HTTPException) as error:
                # A failed GPU allocation can surface as a generic prompt encoding error.
                with path.open('rb') as stream:
                    stream.seek(max(0, path.stat().st_size - 32768))
                    tail = stream.read(32768).decode('utf-8', errors='replace')
                if OOM.search(tail) or re.search(r'hip(?:Malloc|Error)[^\n]*out of memory', tail, re.I):
                    raise VideoMemoryError('Insufficient GPU memory. Free VRAM or reduce resolution and frames.') from error
                raise

    def _execute(self, record, image):
        video = self._generate(record['options'], image)
        if self.cancelled.is_set():
            return
        completed = dict(record, status='completed', finished=time.time(), bytes=len(video))
        with tempfile.TemporaryDirectory(dir=self.directory) as staging:
            media = Path(staging) / (record['id'] + '.webm')
            metadata = media.with_suffix('.json')
            media.write_bytes(video)
            metadata.write_text(json.dumps(completed, ensure_ascii=False), encoding='utf-8')
            with self.lock:
                if self.cancelled.is_set():
                    return
                # Commit metadata last so recovery sees only complete results.
                output = media.replace(self.directory / media.name)
                try:
                    metadata.replace(self.directory / metadata.name)
                except OSError:
                    output.unlink(missing_ok=True)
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
