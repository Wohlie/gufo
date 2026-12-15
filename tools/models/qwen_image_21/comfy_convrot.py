"""Measure installed Comfy Kitchen HIP against explicit ConvRot arithmetic, locally."""
import glob
import statistics
import torch
import comfy_kitchen as ck
from comfy_kitchen.backends import hip
from safetensors import safe_open


def error(actual, ref):
    a, b = actual.float().flatten(), ref.float().flatten()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    return (float((a-b).norm()/b.norm()), float(torch.nn.functional.cosine_similarity(a, b, dim=0)))


def ms(fn):
    fn()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = []
    for _ in range(5):
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop))
    return round(statistics.median(samples), 4)


@torch.inference_mode()
def main():
    torch.manual_seed(21021)
    device = 'cuda'
    print('HIP backend:', ck.list_backends()['hip']['available'])
    h4 = torch.ones(4,4,device=device) - 2*torch.eye(4,device=device).flip(1)
    h = torch.kron(h4, h4)
    h = torch.kron(h, h) / 16
    for k in (4096, 12288):
        x = torch.randn(33,k,device=device,dtype=torch.bfloat16)
        x[0].zero_()
        x[1].fill_(1)
        q, s = hip._rotate_quant_int8(x, 256)
        print('K', k, 'zero scale', float(s[0]), 'ones scale', float(s[1]))
        for rounded in (False, True):
            rot = (x.reshape(-1,256).float() @ h).view_as(x)
            if rounded:
                rot = rot.bfloat16().float()
            scale = (rot.abs().amax(1)/127).clamp(min=1e-30)
            for bfdiv in (False, True):
                f = torch.bfloat16 if bfdiv else torch.float32
                pred = (rot.to(f)/scale[:,None].to(f)).round().clamp(-128,127).to(torch.int8)
                print('rounded', rounded, 'bfdiv', bfdiv, 'max scale error',float((scale-s).abs().max()),'mismatches',int((q!=pred).sum()),'of',q.numel())
    for path, modules in [('/M/diffusion_models/*', ('transformer_blocks.0.attn.to_q', 'transformer_blocks.0.img_mlp.gate_up', 'transformer_blocks.0.img_mlp.out')),
                          ('/M/text_encoders/qwen3vl*', ('model.layers.0.self_attn.k_proj', 'model.layers.0.mlp.up_proj', 'model.embed_tokens', 'model.visual.blocks.0.attn.qkv'))]:
        with safe_open(glob.glob(path)[0], framework='pt') as file:
            for name in modules:
                w = file.get_tensor(name+'.weight')
                if 'embed_tokens' in name:
                    idx = torch.tensor([0,151655,1,1,21021])
                    codes = w[idx].cuda()
                    scales = file.get_tensor(name+'.weight_scale')[idx].cuda()
                    ref = ((codes.float()*scales).reshape(-1,256) @ h).reshape_as(codes)
                    from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout as layout
                    params = layout.Params(scale=scales,orig_shape=codes.shape,orig_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256)
                    got = layout.dequantize_embedding(codes, params, torch.arange(len(idx), device=device))
                    print(name, error(got, ref.bfloat16()))
                    continue
                w = w.cuda()
                n,k = w.shape
                if w.dtype == torch.bfloat16:
                    x = torch.randn(33,k,device=device,dtype=w.dtype)
                    print(name, w.dtype, error(x @ w.T, x.float() @ w.float().T))
                    continue
                scales = file.get_tensor(name+'.weight_scale').cuda()
                for m in (1, 8, 33, 256, 2320, 4096) if name.endswith('to_q') else (33,2320):
                    x = torch.randn(m,k,device=device,dtype=torch.bfloat16)
                    fn = lambda: ck.int8_linear(x,w,scales,None,x.dtype,convrot=True,convrot_groupsize=256)
                    got = fn()
                    q,s = hip._rotate_quant_int8(x,256)
                    # FP64 represents all intermediate integer sums exactly.
                    ref = (q[:33].double() @ w[:128].double().T).float() * (s[:33,None]*scales[:128].reshape(1,-1))
                    print(name,m,n,k,'ms',ms(fn),'rotate_ms',ms(lambda:hip._rotate_quant_int8(x,256)),'sample l2,cos',error(got[:33,:128], ref.bfloat16()),flush=True)


if __name__ == '__main__':
    main()
