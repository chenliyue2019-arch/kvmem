"""CPU-only bridge between two Wan passes. Keep PyAV out of the console."""
from fractions import Fraction
from io import BytesIO
from pathlib import Path
import sys

import av


def tail(source, target, count):
    with av.open(str(source)) as clip:
        stream = clip.streams.video[0]
        stream.codec_context.thread_type = 'AUTO'
        decoded = 0
        for frame in clip.decode(stream):
            decoded += 1
        if decoded != count:
            raise ValueError('Unexpected first segment frame count')
        frame.to_image().save(target, format='PNG')


def join(first, second, output, first_count, count, fps):
    # VP8 has one packet per frame, in presentation order. Omit the last
    # packet of part one, keeping the independently decodable next keyframe.
    with av.open(str(first)) as a, av.open(str(second)) as b, av.open(str(output), 'w') as dst:
        template = a.streams.video[0]
        video = dst.add_stream_from_template(template)
        written = 0
        for clip in (a, b):
            stream = clip.streams.video[0]
            codec = stream.codec_context
            if (codec.name != 'vp8' or stream.guessed_rate != fps
                    or (codec.width, codec.height) != (template.codec_context.width, template.codec_context.height)):
                raise ValueError('Inconsistent Wan segments')
            packets = (p for p in clip.demux(stream) if p.size)
            for index, packet in enumerate(packets):
                if index == 0 and not packet.is_keyframe:
                    raise ValueError('Missing segment keyframe')
                if clip is a and index == first_count - 1:
                    break
                packet.stream = video
                packet.time_base = Fraction(1, fps)
                packet.pts = packet.dts = written
                packet.duration = 1
                dst.mux(packet)
                written += 1
        if written != count:
            raise ValueError('Unexpected combined frame count')


if __name__ == '__main__':
    action, folder, first_count, count, fps = sys.argv[1:]
    directory = Path(folder)
    first = directory / 'first.webm'
    if action == 'check':
        if not hasattr(av.container.OutputContainer, 'add_stream_from_template'):
            raise RuntimeError('Update PyAV to support WebM remuxing')
        av.VideoFrame(2, 2, 'rgb24').to_image().save(BytesIO(), format='PNG')
    elif action == 'join':
        join(first, directory / 'second.webm', directory / 'joined.webm', int(first_count), int(count), int(fps))
    elif action == 'tail':
        tail(first, directory / 'tail.png', int(first_count))
    else:
        raise ValueError('Invalid segment action')
