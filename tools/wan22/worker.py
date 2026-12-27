"""Private, sequential HIP worker. fd 0 is a socket shared only with the console."""
import json
from pathlib import Path
import socket
import sys
import time
import traceback

import torch

from postprocess import Pipeline, initialize


@torch.inference_mode()
def process(pipeline, request, progress):
    source = Path(request['source'])
    progress('post_loading')
    clip = pipeline.prepare(source, request['audio'], request['interpolate'], request['upscale'])
    frames, fps, _ = clip
    if (len(frames), fps, frames[0].shape[:2]) != (
            request['num_frames'], request['fps'], (request['height'], request['width'])):
        raise ValueError('Original video dimensions, frame count or frame rate changed')
    # The driver can reclaim sd-server allocations a little after waitpid.
    # Allow that transient pressure to clear before loading the first stage.
    needed = (2560 if request['audio'] or request['upscale'] else 512) * 2**20
    deadline = time.monotonic() + 2
    while torch.cuda.mem_get_info()[0] < needed and time.monotonic() < deadline:
        time.sleep(0.05)
    result = pipeline.render(clip, source.with_suffix('.mp4'), request['audio_prompt'],
                             request['seed'], request['audio_steps'], request['interpolate'], progress,
                             request['interpolation_factor'], request.get('target'))
    return dict(result=result, audio_loaded=pipeline.audio is not None, rife_loaded=pipeline.rife is not None,
                upscale_loaded=pipeline.upscale is not None)


def serve(channel, models, device):
    def send(**message):
        channel.sendall(json.dumps(message).encode())

    def progress(stage, completed=0, total=0):
        send(stage=stage, completed=completed, total=total)

    try:
        initialize(device)
        pipeline = Pipeline(models)
        while packet := channel.recv(131072):
            request = json.loads(packet)
            if request.get('memory'):
                send(free=torch.cuda.mem_get_info()[0])
            else:
                send(**process(pipeline, request, progress))
    except Exception as error:
        traceback.print_exc()
        send(error=str(error)[:512], oom=isinstance(error, torch.cuda.OutOfMemoryError))


if __name__ == '__main__':
    with socket.fromfd(0, socket.AF_UNIX, socket.SOCK_SEQPACKET) as connection:
        serve(connection, Path(sys.argv[1]), int(sys.argv[2]))
