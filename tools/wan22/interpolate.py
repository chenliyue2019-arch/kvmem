"""RIFE 4.25 with one pair on the device at a time."""

import numpy as np
import torch
import torch.nn.functional as F
from rife425.IFNet_HDv3_v4_25 import IFNet


def load_rife(root, reference):
    state = torch.load(root / 'flownet_v4.25.pkl', map_location='cpu', mmap=True, weights_only=True)
    with torch.device('meta'):
        model = IFNet()
    # The checkpoint also contains training-only layers.
    model.load_state_dict({key: state['module.' + key] for key in model.state_dict()}, assign=True)
    return model.eval().to(dtype=torch.float32 if reference else torch.float16)


class Interpolator:
    def __init__(self, model, shape):
        height, width = shape[:2]
        self.pad = (0, -width % 64, 0, -height % 64)
        height += self.pad[3]
        width += self.pad[1]
        self.model = model.cuda()
        self.dtype = next(model.parameters()).dtype
        self.half_time = torch.full((1, 1, height, width), 0.5, device='cuda', dtype=self.dtype)
        self.divisor = torch.tensor([(width - 1) / 2, (height - 1) / 2], device='cuda')
        y, x = torch.meshgrid(torch.linspace(-1, 1, height, device='cuda'),
                              torch.linspace(-1, 1, width, device='cuda'), indexing='ij')
        self.grid = torch.stack([x, y])[None]

    def prepare(self, frame):
        image = torch.from_numpy(frame).cuda().permute(2, 0, 1)[None]
        image = image.to(dtype=self.dtype, memory_format=torch.contiguous_format).div_(255)
        if any(self.pad):
            image = F.pad(image, self.pad)
        return image, self.model.encode(image)

    def warp_pair(self, source, flow):
        # Keep the subpixel coordinates in FP32, even for FP16 convolutions.
        offset = flow.view(2, 2, *flow.shape[-2:]).float() / self.divisor.view(1, 2, 1, 1)
        grid = (self.grid + offset).permute(0, 2, 3, 1)
        warped = F.grid_sample(source, grid, padding_mode='border', align_corners=True)
        return warped.to(self.dtype).chunk(2)

    def midpoint(self, left, right):
        a, fa = left
        b, fb = right
        if self.dtype == torch.float32:
            return self.model(a, b, self.half_time, self.divisor, self.grid, fa, fb)

        # Apply the same flow to RGB and head features in a single grid_sample.
        # Only the current refinement level needs to stay alive.
        source = torch.cat([torch.cat([a, fa], 1), torch.cat([b, fb], 1)]).float()
        net = self.model
        flow, mask, features = net.block0(torch.cat([a, b, fa, fb, self.half_time], 1),
                                          scale=net.scale_list[0])
        for block, scale in zip((net.block1, net.block2, net.block3, net.block4), net.scale_list[1:]):
            left_warp, right_warp = self.warp_pair(source, flow)
            inputs = torch.cat([left_warp[:, :3], right_warp[:, :3], left_warp[:, 3:],
                                right_warp[:, 3:], self.half_time, mask, features], 1)
            delta, mask, features = block(inputs, flow, scale)
            del inputs, left_warp, right_warp
            flow = flow + delta
        a, b = self.warp_pair(source[:, :3], flow)
        weight = mask.sigmoid()
        return a * weight + b * (1 - weight)

    def frames(self, frames, factor=2):
        if factor == 2:
            self.half_time.fill_(.5)
        frames = iter(frames)
        first = next(frames)
        height, width = first.shape[:2]
        left = self.prepare(first)
        for second in frames:
            yield first
            right = self.prepare(second)
            # Hold on abrupt cuts instead of blending unrelated shots.
            diff = first[::8, ::8].astype(np.int16) - second[::8, ::8]
            cut = np.abs(diff).mean() > 0.3 * 255
            for part in range(1, factor):
                if cut:
                    yield first
                    continue
                if factor != 2:
                    self.half_time.fill_(part / factor)
                mid = self.midpoint(left, right)[0, :, :height, :width]
                rgb = mid.permute(1, 2, 0).mul_(255).round_().clamp_(0, 255).byte()
                yield rgb.contiguous().cpu().numpy()
                del mid, rgb
            first, left = second, right
        # Preserve the final frame's full display interval.
        for _ in range(factor):
            yield first
