"""Real-ESRGAN general x4v3. Enhance each source once before interpolation."""
import torch
from torch import nn
import torch.nn.functional as F


def load_upscale(root):
    layers = []
    for index in range(33):
        layers.extend([nn.Conv2d(3 if index == 0 else 64, 64, 3, padding=1), nn.PReLU(64)])
    layers.extend([nn.Conv2d(64, 48, 3, padding=1), nn.PixelShuffle(4)])
    model = nn.Sequential(*layers)

    def weights(name):
        return torch.load(root / name, map_location='cpu', weights_only=True)['params']

    normal = weights('realesr-general-x4v3.pth')
    mild = weights('realesr-general-wdn-x4v3.pth')
    # Mild denoising preserves fine fur and texture across adjacent frames.
    model.load_state_dict({key.removeprefix('body.'): torch.lerp(mild[key], value, .3)
                           for key, value in normal.items()})
    return model.eval().half().to(memory_format=torch.channels_last)


def enhance(model, frames, shape):
    for frame in frames:
        rgb = torch.from_numpy(frame).cuda().permute(2, 0, 1)[None].half().div_(255)
        high = model(rgb)
        high += F.interpolate(rgb, scale_factor=4, mode='nearest')
        # Downsample on the device. Only transfer the final RGB frame.
        detail = F.interpolate(high.float(), size=shape[:2], mode='bicubic', antialias=True, align_corners=False)
        base = F.interpolate(rgb.float(), size=shape[:2], mode='bicubic', align_corners=False)
        result = base.lerp_(detail, .63)[0].permute(1, 2, 0)
        output = result.mul_(255).round_().clamp_(0, 255).byte().contiguous().cpu().numpy()
        # The generator suspends while RIFE works on the next frame pair.
        del high, detail, base, result, rgb
        yield output
