"""Compare a synthetic Gufo --trajectory against local Comfy on identical noise and sigmas.

This diagnostic intentionally overrides native reference resolution and scheduler;
it is not a timing run. The two encoders, image resamplers and LoRA paths still differ.
"""
from pathlib import Path

from comfy_edit_profile import (models, sd, utils, torch, instruction, synthetic,
                                QwenImage21Cache, WohlieQwen21PrepareReferences,
                                WohlieQwen21EncodePrompts, ModelSamplingFlux)
import comfy.sample
import comfy.samplers
from PIL import Image
import numpy as np


root = Path('/bench/trajectory')


def load(name):
    return torch.from_numpy(np.fromfile(root / (name + '.f32'), dtype=np.float32))


def compare(name, actual, expected):
    assert actual.shape == expected.shape, name
    a, b = actual.float().cpu().flatten(), expected.float().cpu().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    print(name, 'rel', float((a-b).norm()/a.norm()), 'cos',
          float(torch.nn.functional.cosine_similarity(a, b, dim=0)), flush=True)


def latent(name):
    return load(name).view(1, 58, 40, 64).movedim(-1, 1).contiguous()


@torch.inference_mode()
def main():
    vae, clip, base = models()
    model = sd.load_lora_for_models(base, None, utils.load_torch_file('/lightning.safetensors'), 1., 0.)[0]
    shift = 0.5 + (40 * 58 - 256) * 0.4 / (8192 - 256)
    model = ModelSamplingFlux().patch(model, shift, shift, 640, 928)[0]
    model = QwenImage21Cache.execute(model, 'off', 'default')[0]
    refs, _ = WohlieQwen21PrepareReferences.execute(vae, 1024, synthetic(1)).result
    assert refs[0][0].shape[1:3] == (1248, 864)
    pos, neg = WohlieQwen21EncodePrompts.execute(clip, instruction(1), '', 1., refs).result
    noise, sigmas = latent('noise'), load('sigmas')
    assert sigmas.shape == (5,) and sigmas[0] == 1 and sigmas[-1] == 0

    def compare_step(i, denoised, x, steps):
        assert steps == 4
        if not i:
            assert torch.equal(x.cpu(), noise), 'starting noise changed'
            compare('noise', x, noise)
        velocity = (x-denoised)/sigmas[i]
        if not i:
            compare('velocity.0', velocity, latent('dit.0.output'))
        updated = x + velocity*(sigmas[i+1]-sigmas[i])
        compare(f'latent.{i}', updated, latent(f'latent.{i}'))

    samples = comfy.sample.sample_custom(model, noise, 1., comfy.samplers.sampler_object('euler'),
                                         sigmas, pos, neg, torch.zeros_like(noise), callback=compare_step,
                                         disable_pbar=True, seed=21021)
    image = vae.decode(samples).cpu()
    target = load('vae.decoded').view(1, 928, 640, 4).clamp(-1, 1)*.5+.5
    compare('decoded.RGBA', image, target)
    Image.fromarray((image[0].clamp(0, 1)*255).round().byte().numpy()).save(root / 'comfy.png')


if __name__ == '__main__':
    main()
