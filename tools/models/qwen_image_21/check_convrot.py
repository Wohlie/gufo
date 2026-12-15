"""Compare local HIP projection candidates with the installed Kitchen HIP functions."""
import ctypes
import glob
import torch
from safetensors import safe_open
from comfy_convrot import error, ms, hip, ck
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout as layout


def launch(lib, name, *args):
    pointers = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else a for a in args]
    result = getattr(lib, name)(*pointers, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream))
    if result:
        raise RuntimeError(f'{name} failed: {result}')


@torch.inference_mode()
def main():
    torch.manual_seed(21021)
    lib = ctypes.CDLL('/bench/convrot.so')
    device = 'cuda'
    failed = False
    for path, modules in [('/M/diffusion_models/*', ('transformer_blocks.0.attn.to_q', 'transformer_blocks.0.img_mlp.gate_up', 'transformer_blocks.0.img_mlp.out')),
                          ('/M/text_encoders/qwen3vl*', ('model.layers.0.self_attn.k_proj', 'model.layers.0.self_attn.q_proj',
                                                        'model.layers.0.mlp.up_proj', 'model.layers.0.mlp.down_proj', 'model.embed_tokens'))]:
        with safe_open(glob.glob(path)[0], framework='pt') as file:
            for name in modules:
                w = file.get_tensor(name+'.weight')
                scales = file.get_tensor(name+'.weight_scale')
                if 'embed_tokens' in name:
                    idx = torch.tensor([0,151655,1,1,21021])
                    codes = w[idx].cuda()
                    s = scales[idx].cuda()
                    params = layout.Params(scale=s,orig_shape=codes.shape,orig_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256)
                    ids = torch.tensor([1,4,0,2,2], device=device,dtype=torch.int32)
                    ref = layout.dequantize_embedding(codes, params, ids.long())
                    out = torch.empty_like(ref)
                    launch(lib,'embed',codes,s,ids,out,len(ids),codes.shape[1])
                    print(name, error(out,ref))
                    assert error(out,ref)[0] < .01
                    continue
                n,k = w.shape
                if n == 24576:
                    n //= 2
                w = w[:n].cuda()
                scales = scales[:n].cuda()
                packed = torch.empty_like(w)
                launch(lib,'pack',w,packed,n,k)
                assert torch.equal(packed.view(k//16,n,16).transpose(0,1),w.view(n,k//16,16))
                sizes = (1,8,9,32,33,256,2320,4096) if name.endswith('to_q') else (33,2320)
                if name.startswith('model.layers'):
                    sizes = (625, 1797)
                    # In encoding (not generation), installed Comfy sets
                    # _full_precision_mm=True and dequantizes for F.linear.
                    params = layout.Params(scale=scales, orig_shape=w.shape, orig_dtype=torch.float32,
                                           convrot=True, convrot_groupsize=256)
                    fp_weight = layout.dequantize(w, params)
                for m in sizes:
                    x = torch.randn(m,k,device=device,dtype=torch.bfloat16)
                    if m > 1:
                        x[0].zero_()
                    q = torch.empty(m,k,device=device,dtype=torch.int8)
                    s = torch.empty(m,device=device)
                    y = torch.empty(m,n,device=device,dtype=torch.bfloat16)
                    rotate = lambda: launch(lib,'rotate',x,q,s,m,k)
                    rotate()
                    q0,s0 = hip._rotate_quant_int8(x,256)
                    qrows = q.view(k//16,m,16).transpose(0,1).reshape(m,k)
                    diff = int((qrows!=q0).sum())
                    assert not (m > 1 and qrows[0].any()) and torch.isfinite(s).all()
                    reference = lambda: ck.int8_linear(x,w,scales,None,x.dtype,convrot=True,convrot_groupsize=256)
                    ref = reference()
                    # Exact signed accumulation independent of the activation producer.
                    sums = qrows[:33].double() @ w[:128].double().T
                    oracle = (sums.float()*(s[:33,None]*scales[:128].reshape(1,-1))).bfloat16()
                    print('shape',m,n,k,'qdiff',diff,'scale_err',float((s-s0).abs().max()),'rotate',ms(rotate),'kitchen',ms(reference),flush=True)
                    gemm = lambda: launch(lib,'gemm',packed,scales,q,s,y,m,n,k)
                    gemm()
                    assert torch.equal(y[:33,:128],oracle), (m,n,k,'signed product mismatch')
                    rel,cos = error(y,ref)
                    failed |= rel > .01
                    print('Gufo ms',ms(gemm),'total',ms(lambda:(rotate(),gemm())), 'rel',rel,'cos',cos,flush=True)
                    if name.startswith('model.layers'):
                        fp_ref = torch.nn.functional.linear(x.float(), fp_weight)
                        rel, cos = error(y, fp_ref)
                        print('encoder FP32', name, m, 'rel', rel, 'cos', cos, flush=True)
                        failed |= rel > .01
                if name.startswith('model.layers'):
                    del fp_weight
    assert not failed


if __name__ == '__main__':
    main()
