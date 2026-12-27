"""Local MMAudio Large 44K V2 inference for a short, constant-rate Wan clip."""

import json
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import open_clip
import torch
from accelerate import init_empty_weights
from mmaudio.ext.autoencoder.vae import get_my_vae
from mmaudio.ext.bigvgan_v2.bigvgan import BigVGAN, load_hparams_from_json
from mmaudio.ext.synchformer import Synchformer
from mmaudio.model.flow_matching import FlowMatching
from mmaudio.model.networks import get_my_mmaudio
from mmaudio.model.sequence_config import CONFIG_44K
from mmaudio.model.utils.features_utils import FeaturesUtils, patch_clip
from torchvision.transforms import Normalize, v2


def checkpoint(path):
    return torch.load(path, map_location='cpu', mmap=True, weights_only=True)


def load_audio(root):
    # Keep non-persistent buffers (CLIP mask and timestep frequencies) on CPU.
    config = json.loads((root / 'open_clip_config.json').read_text())
    with init_empty_weights():
        clip = open_clip.CLIP(**config['model_cfg'])
        sync = Synchformer()
        net = get_my_mmaudio('large_44k_v2')
        vae = get_my_vae('44k')
        vocoder = BigVGAN(load_hparams_from_json(root / 'config.json'), use_cuda_kernel=False)

    clip.load_state_dict(checkpoint(root / 'open_clip_pytorch_model.bin'), assign=True)
    clip.bfloat16().eval()
    sync_weights = checkpoint(root / 'synchformer_state_dict.pth')
    sync.vfeat_extractor.load_state_dict({
        key.removeprefix('vfeat_extractor.'): value for key, value in sync_weights.items()
        if key.startswith('vfeat_extractor.')
    }, assign=True)
    del sync_weights
    sync.bfloat16().eval()
    features = FeaturesUtils(enable_conditions=False)
    features.clip_model = patch_clip(clip)
    features.synchformer = sync
    features.tokenizer = open_clip.get_tokenizer('ViT-H-14-378-quickgelu')
    preprocess = config['preprocess_cfg']
    features.clip_preprocess = Normalize(preprocess['mean'], preprocess['std'])

    weights = checkpoint(root / 'mmaudio_large_44k_v2.pth')
    weights.pop('t_embed.freqs', None)  # recomputed by MMAudio's TimestepEmbedder
    net.load_state_dict(weights, assign=True)
    del weights
    net.initialize_rotations()
    net.bfloat16().eval()

    vae.load_state_dict(checkpoint(root / 'v1-44.pth'), assign=True)
    del vae.encoder
    vae.remove_weight_norm()
    vocoder.load_state_dict(checkpoint(root / 'bigvgan_generator.pt')['generator'], assign=True)
    vocoder.remove_weight_norm()
    decoder = torch.nn.ModuleList([vae, vocoder]).bfloat16().eval()
    return features.eval(), net, decoder


def sample_frames(frames, fps, rate, count, size):
    # Bound the temporary full-resolution RGB batch even for an 8 s HD clip.
    indices = ((np.arange(count) * fps + rate - 1) // rate).clip(max=len(frames) - 1)
    batches = []
    for start in range(0, count, 16):
        batch = np.stack([frames[i] for i in indices[start:start + 16]])
        batch = torch.from_numpy(batch).permute(0, 3, 1, 2)
        batches.append(v2.functional.resize(batch, size, v2.InterpolationMode.BICUBIC))
    return torch.cat(batches)


def video_inputs(frames, fps):
    duration = len(frames) / fps
    cfg = replace(CONFIG_44K, duration=duration)
    clip = sample_frames(frames, fps, cfg.clip_frame_rate, cfg.clip_seq_len, [384, 384])
    sync = sample_frames(frames, fps, cfg.sync_frame_rate, int(duration * cfg.sync_frame_rate), [224])
    sync = v2.functional.center_crop(sync, [224, 224])
    return cfg, clip[None].float().div_(255), sync[None].float().div_(255).sub_(0.5).mul_(2)


def soundtrack(models, frames, fps, prompt, seed, steps, measure, reference, progress):
    # Balance overlapping windows so even a clip just above 8 s has enough
    # context on each side. Absolute sample offsets prevent rounding drift.
    count = len(frames)
    overlap = max(1, round(.4 * fps))
    stride = 8 * fps - overlap
    windows = max(1, (count - overlap + stride - 1) // stride)
    rate = CONFIG_44K.sampling_rate
    track = np.empty(round(count / fps * rate), dtype=np.float32)
    written = 0
    for index in range(windows):
        start = index * (count - overlap) // windows
        stop = (index + 1) * (count - overlap) // windows + overlap
        progress('audio', index, windows)
        inputs = video_inputs(frames[start:stop], fps)
        samples = generate_audio(models, inputs, prompt, (seed + index) % 2**32, steps, measure, reference)
        offset = round(start / fps * rate)
        end = round(stop / fps * rate)
        if offset + len(samples) < end:
            samples = np.pad(samples, (0, end - offset - len(samples)), mode='edge')
        if written > offset:
            fade = np.linspace(0, np.pi / 2, written - offset, dtype=np.float32)
            track[offset:written] *= np.cos(fade)
            track[offset:written] += samples[:written - offset] * np.sin(fade)
        track[written:end] = samples[written - offset:end - offset]
        written = end
    if windows > 1:
        track /= max(1., float(np.max(np.abs(track))) / .98)
    return track, rate


def sample_latents(net, cfg, clip, sync, text, seed, steps, reference):
    net.update_seq_lengths(cfg.latent_seq_len, cfg.clip_seq_len, cfg.sync_seq_len)
    rng = torch.Generator(device='cuda').manual_seed(seed)
    noise = torch.randn(1, cfg.latent_seq_len, net.latent_dim, generator=rng,
                        device='cuda', dtype=torch.bfloat16)
    sampler = FlowMatching(num_steps=steps)
    if reference:
        positive = net.preprocess_conditions(clip, sync, text[:1])
        negative = net.get_empty_conditions(1, negative_text_features=text[1:])

        def separate(t, x):
            return net.ode_wrapper(t, x, positive, negative, 4.5)

        return net.unnormalize(sampler.to_data(separate, noise))

    # One batched forward per Euler step for the positive and negative branches.
    conditions = net.preprocess_conditions(
        torch.cat([clip, net.get_empty_clip_sequence(1)]),
        torch.cat([sync, net.get_empty_sync_sequence(1)]), text)
    times = torch.ones(2, device='cuda', dtype=noise.dtype)

    def predict(t, x):
        flow = net.predict_flow(x.expand(2, -1, -1), t * times, conditions)
        positive, negative = flow.chunk(2)
        return 4.5 * positive - 3.5 * negative

    return net.unnormalize(sampler.to_data(predict, noise))


@contextmanager
def gpu_stage(module, name, measure):
    # Rebind the original CPU storage after inference instead of copying
    # immutable weights back across PCIe. Non-persistent buffers use cpu().
    host = module.state_dict()
    try:
        with measure(name + '.load'):
            module.cuda()
        yield
    finally:
        with measure(name + '.release'):
            module.load_state_dict(host, assign=True)
            module.cpu()
            torch.cuda.empty_cache()


def generate_audio(models, inputs, prompt, seed, steps, measure, reference=False):
    features, net, decoder = models
    cfg, clip_frames, sync_frames = inputs
    prompts = [prompt, 'music, speech, distortion, clipping']
    if reference:
        with gpu_stage(torch.nn.ModuleList(models), 'audio', measure):
            with measure('audio.generate'):
                text = torch.cat([features.encode_text([p]) for p in prompts])
                clip = features.encode_video_with_clip(clip_frames.to('cuda', torch.bfloat16), 40)
                sync = features.encode_video_with_sync(sync_frames.to('cuda', torch.bfloat16), 40)
                latents = sample_latents(net, cfg, clip, sync, text, seed, steps, True)
                audio = decode(decoder, latents)
    else:
        with gpu_stage(features.clip_model, 'clip', measure), measure('clip.encode'):
            text = features.encode_text(prompts)
            clip = features.encode_video_with_clip(clip_frames.to('cuda', torch.bfloat16), 4)
        with gpu_stage(features.synchformer.vfeat_extractor, 'sync', measure), measure('sync.encode'):
            sync = features.encode_video_with_sync(sync_frames.to('cuda', torch.bfloat16), 4)
        with gpu_stage(net, 'mmaudio', measure), measure('mmaudio.sample'):
            latents = sample_latents(net, cfg, clip, sync, text, seed, steps, False)
        with gpu_stage(decoder, 'decoder', measure), measure('decoder.generate'):
            audio = decode(decoder, latents)
    samples = round(cfg.duration * cfg.sampling_rate)
    audio = audio[:samples]
    if len(audio) != samples or not np.isfinite(audio).all() or not audio.any():
        raise ValueError('Invalid audio generated by MMAudio')
    return audio


def decode(decoder, latents):
    vae, vocoder = decoder
    mel = vae.decode(latents.transpose(1, 2))
    return vocoder(mel).flatten().float().cpu().numpy()
