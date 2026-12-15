"""Local synthetic edit measurement. Run inside the ComfyUI image, not its server."""
from edit_replay import instruction
import collections
import faulthandler
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
sys.path.insert(0, 'custom_nodes/WohlieQwen')
import comfy.options
comfy.options.enable_args_parsing()
import torch
import nodes
import comfy.sd as sd
import comfy.utils as utils
from comfy_extras.nodes_model_advanced import ModelSamplingFlux
from comfy_extras.nodes_qwen import QwenImage21Cache
from qwen21_references import WohlieQwen21PrepareReferences, WohlieQwen21EncodePrompts

utils.PROGRESS_BAR_ENABLED = False
trace = collections.Counter()
phase = 'load'
step = 0


def observe(module, args):
    global step
    if type(module).__name__ == 'QwenImage21Transformer2DModel':
        step += 1
    if hasattr(module, 'out_features') and hasattr(module, 'in_features') and args:
        x = args[0]
        if x.ndim >= 2:
            trace[phase, step, x.numel() // x.shape[-1], module.out_features,
                  module.in_features, str(x.dtype), tuple(x.stride()),
                  getattr(module, 'quant_format', None), getattr(module, '_full_precision_mm', False)] += 1


def observe_backend():
    from comfy_kitchen.backends.eager.quantization import registry
    original = registry.get_implementation

    def select(operation, *args, **kwargs):
        impl = original(operation, *args, **kwargs)
        if operation.startswith('int8_linear'):
            operands = kwargs['kwargs']
            x, w = operands['x'], operands['weight']
            trace[phase, step, x.numel() // x.shape[-1], *w.shape, str(x.dtype),
                  tuple(x.stride()), operation, impl.__module__] += 1
        return impl

    registry.get_implementation = select


def timed(label, call):
    global phase
    phase = label
    torch.cuda.synchronize()
    start = time.perf_counter()
    faulthandler.dump_traceback_later(90, exit=True)
    try:
        value = call()
        torch.cuda.synchronize()
    finally:
        faulthandler.cancel_dump_traceback_later()
    print(json.dumps(dict(stage=label, seconds=time.perf_counter()-start,
                          peak=torch.cuda.max_memory_allocated())), flush=True)
    return value


def models():
    vae = sd.VAE(sd=utils.load_torch_file(glob.glob('/M/vae/*.safetensors')[0]))
    clip = sd.load_clip(ckpt_paths=glob.glob('/M/text_encoders/qwen3vl*.safetensors'),
                        clip_type=sd.CLIPType.QWEN_IMAGE)
    model = sd.load_diffusion_model(glob.glob('/M/diffusion_models/*.safetensors')[0])
    return vae, clip, model


def synthetic(count):
    import numpy as np
    from PIL import Image, ImageDraw

    images = {}
    for i in range(count):
        im = Image.new("RGB", (640, 928), "white")
        draw = ImageDraw.Draw(im)
        if count > 1 and not i:
            for j, fill in enumerate(("#c45135", "#476782", "#efbd64")):
                draw.ellipse((75+j*140, 320+j*48, 260+j*140, 516+j*48),
                             fill=fill, outline="#4a301b", width=9)
                for k in range(6):
                    draw.line((110+j*140+k*12, 453+j*48, 129+j*140+k*12, 483+j*48),
                              fill="#573e2d", width=3)
        else:
            ink, skin = "#423024", "#f7ca99"
            draw.rounded_rectangle((156, 520, 484, 876), 76, "#416da6", ink, 8)
            draw.ellipse((168, 214, 472, 590), skin, ink, 8)
            for x in [265, 372]:
                draw.ellipse((x-9, 352, x+9, 380), ink)
            draw.arc((263, 414, 377, 510), 15, 165, ink, width=6)
            draw.ellipse((291+i*6, 390, 366+i*6, 443), "#df4932", ink, 5)
            draw.pieslice((150, 100, 490, 449), 180, 360, "#eeae3b", ink, 8)
            draw.rounded_rectangle((143-i*8, 262, 490, 313), 22, "#f5b53c", ink, 7)
        images[f'image_{i+1}'] = torch.from_numpy(np.asarray(im).copy()).float().unsqueeze(0)/255
    return images


@torch.inference_mode()
def main():
    global step
    torch.manual_seed(21021)
    if os.getenv('TRACE_SHAPES'):
        torch.nn.modules.module.register_module_forward_pre_hook(observe)
        observe_backend()
    vae, clip, base = timed('load', models)
    model = timed('adapter', lambda: sd.load_lora_for_models(
        base, None, utils.load_torch_file('/lightning.safetensors'), 1., 0.)[0])
    shift = 0.5 + (40 * 58 - 256) * 0.4 / (8192 - 256)
    model = ModelSamplingFlux().patch(model, shift, shift, 640, 928)[0]
    for case in os.getenv('CASES', '1:off,1:gpu,3:gpu').split(','):
        count, cache = case.split(':')
        current = QwenImage21Cache.execute(model, cache, 'default')[0]
        print(json.dumps(dict(references=count, cache=cache)), flush=True)
        torch.cuda.reset_peak_memory_stats()
        step = 0
        refs = synthetic(int(count))
        for run in range(int(os.getenv('RUNS', '1'))):
            step = 0
            seed = 21021 + (run == 4)
            torch.cuda.reset_peak_memory_stats()
            print(json.dumps(dict(run=run, seed=seed)), flush=True)
            prompt = instruction(int(count))
            if run == 5:
                prompt = prompt.replace('left-facing', 'right-facing')
            reuse = bool(os.getenv('REUSE_INPUTS'))
            if not run or (not reuse and run < 4):
                prepared, latent = timed('references', lambda: WohlieQwen21PrepareReferences.execute(
                    vae, 768, refs).result)
                assert latent['samples'].shape[-2:] == (58, 40)
            if run in (0, 5) or (not reuse and run < 4):
                pos, neg = timed('encoder', lambda: WohlieQwen21EncodePrompts.execute(
                    clip, prompt, '', 1., prepared).result)
            samples = timed('denoise', lambda: nodes.common_ksampler(
                current, seed, int(os.getenv('STEPS', '4')), 1., 'euler', 'simple', pos, neg, latent)[0])
            pixels = timed('decode', lambda: vae.decode(samples['samples']))
            assert torch.isfinite(pixels).all() and pixels.shape[1:3] == (928, 640)
            if os.getenv('SAVE_SYNTHETIC'):
                from PIL import Image
                for name, value in [('out', pixels), *(refs.items() if not run else [])]:
                    Image.fromarray((value[0].cpu().clamp(0, 1)*255).round().byte().numpy()).save(
                        f'/bench/{count}-{cache}-{run}-{name}.png')
            for key, n in trace.items():
                print(json.dumps([*key, n]), flush=True)
            trace.clear()


if __name__ == '__main__':
    main()
