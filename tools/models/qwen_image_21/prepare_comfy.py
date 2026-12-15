#!/usr/bin/env python3
"""Prepare a local Gufo Base root without converting or copying model weights.

Usage: prepare_comfy.py COMFY_ORG_QWEN_IMAGE_2_1 TOKENIZER_JSON OUTPUT
The installed Diffusers source is read with docker cp, including from a stopped
container. No container code is executed; only literal config defaults are used.
"""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import struct
import subprocess
import tempfile


# File size and SHA-256 of just the JSON header of each Comfy-Org release.
# This pins every name, shape, dtype and byte range, NOT the weight payload.
FILES = {
    "text_encoder/model.safetensors": (
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors", 9350798360, 140992,
        "b55c03ca5443ee1514738dbf69dceddf9074ae5e745bce5a2310754e0b37078d",
    ),
    "transformer/diffusion_pytorch_model.safetensors": (
        "diffusion_models/qwen_image_2.1_int8_convrot.safetensors", 7256783064, 74448,
        "64ac1c737e46bf4f181d302e4836591306e26e4f62d547b2bef08270c9c97567",
    ),
    "vae/diffusion_pytorch_model.safetensors": (
        "vae/qwen_image_2.1_vae_bf16.safetensors", 675509688, 28872,
        "c091c3d231f352db5fb44840e22388d2abe9c2c37b4daf97bdc6cc3448387759",
    ),
}
QUANT = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def check_weights(path, size, length, digest):
    if path.stat().st_size != size:
        raise ValueError(f"{path}: unexpected file size")
    with path.open("rb") as stream:
        if stream.read(8) != struct.pack("<Q", length):
            raise ValueError(f"{path}: unexpected header length")
        raw = stream.read(length)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{path}: unrecognized tensor header")
        header = json.loads(raw)
        matrices = rows = 0
        for key, tensor in header.items():
            if key == "__metadata__" or tensor["dtype"] != "I8":
                continue
            name = key.removesuffix(".weight")
            n, k = tensor["shape"]
            if k % 256:
                raise ValueError(f"{path}: invalid ConvRot width for {key}")
            for suffix in (".comfy_quant", ".weight_scale"):
                sidecar = name + suffix
                start, end = header[sidecar]["data_offsets"]
                stream.seek(8 + length + start)
                data = stream.read(end - start)
                if len(data) != end - start:
                    raise ValueError(f"{path}: truncated {sidecar}")
                if suffix == ".comfy_quant":
                    try:
                        pairs = json.loads(data.decode("utf-8"), object_pairs_hook=tuple)
                        valid = (isinstance(pairs, tuple) and len(pairs) == len(QUANT)
                                 and dict(pairs) == QUANT and dict(pairs)["convrot"] is True)
                    except (ValueError, TypeError) as error:
                        raise ValueError(f"{path}: invalid {sidecar}") from error
                else:
                    valid = len(data) == n * 4 and all(
                        value > 0 and math.isfinite(value)
                        for value, in struct.iter_unpack("<f", data)
                    )
                if not valid:
                    raise ValueError(f"{path}: invalid {sidecar}")
            matrices += 1
            rows += n
    print(f"{path.name}: {len(header) - 1} tensors, {matrices} ConvRot matrices, {rows} scales")


def defaults(container, module, name):
    # Extract a single source file, never import or execute the model package.
    source = f"{container}:/opt/venv/lib/python3.12/site-packages/diffusers/{module}.py"
    with tempfile.TemporaryDirectory() as directory:
        local = Path(directory) / "source.py"
        subprocess.run(["docker", "cp", source, str(local)], check=True)
        tree = ast.parse(local.read_bytes())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            for member in node.body:
                if isinstance(member, ast.FunctionDef) and member.name == "__init__":
                    args = member.args
                    config = {arg.arg: ast.literal_eval(value) for arg, value in
                              zip(reversed(args.args), reversed(args.defaults))}
                    return dict(config, _class_name=name, _diffusers_version="0.37.0.dev0")
    raise ValueError(f"{source}: missing {name} constructor")


def encode(config):
    return (json.dumps(config, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def configs(container):
    vae = defaults(container, "models/autoencoders/autoencoder_kl_qwenimage21",
                   "AutoencoderKLQwenImage21")
    scheduler = defaults(container, "schedulers/scheduling_flow_match_euler_discrete",
                         "FlowMatchEulerDiscreteScheduler")
    # Checkpoint overrides, not the generic FlowMatch constructor defaults.
    scheduler.update(max_image_seq_len=8192, max_shift=0.9, shift_terminal=0.02,
                     use_dynamic_shifting=True)
    dit = defaults(container, "models/transformers/transformer_qwenimage21",
                   "QwenImage21Transformer2DModel")
    # Comfy's llama.Qwen3VL_8BConfig and qwen3vl.QWEN3VL_VISION; Gufo consumes
    # the Transformers spellings of these fields, not Comfy's Python classes.
    text = dict(hidden_size=4096, intermediate_size=12288, num_hidden_layers=36,
                num_attention_heads=32, num_key_value_heads=8, head_dim=128,
                vocab_size=151936, rms_norm_eps=1e-6, rope_theta=5000000,
                hidden_act="silu", attention_bias=False,
                rope_scaling=dict(rope_type="default", mrope_interleaved=True,
                                  mrope_section=[24, 20, 20]))
    vision = dict(hidden_size=1152, intermediate_size=4304, depth=27, num_heads=16,
                  patch_size=16, spatial_merge_size=2, temporal_patch_size=2,
                  num_position_embeddings=2304, out_hidden_size=4096,
                  deepstack_visual_indexes=[8, 16, 24], hidden_act="gelu_pytorch_tanh")
    # qwen3vl.Qwen3VL uses process_qwen2vl_images on pixels in [0,1].
    processor = dict(patch_size=16, temporal_patch_size=2, merge_size=2,
                     rescale_factor=1 / 255, do_convert_rgb=True, do_normalize=True,
                     do_rescale=True, do_resize=True, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    return {
        "model_index.json": dict(_class_name="QwenImage21Pipeline", gufo_weights="comfy_convrot"),
        "vae/config.json": vae,
        "scheduler/scheduler_config.json": scheduler,
        "transformer/config.json": dit,
        "text_encoder/config.json": dict(model_type="qwen3_vl", text_config=text, vision_config=vision),
        "processor/preprocessor_config.json": processor,
    }


def prepare(source, tokenizer, output, container):
    if output.exists() or output.is_symlink():
        raise ValueError(f"refusing to overwrite {output}")
    lock = Path(__file__).resolve().parents[3] / "src/models/qwen_image_21/models.lock.json"
    files = json.loads(lock.read_bytes())["models"]["qwen-image-2.1"]["weights"]["files"]
    pinned = {entry["path"]: entry for entry in files}
    token_path = "processor/tokenizer.json"
    token = pinned[token_path]
    if tokenizer.stat().st_size != token["size"]:
        raise ValueError(f"{tokenizer}: unexpected tokenizer size")
    sha = hashlib.sha256()
    with tokenizer.open("rb") as stream:
        while chunk := stream.read(65536):
            sha.update(chunk)
    if sha.hexdigest() != token["sha256"]:
        raise ValueError(f"{tokenizer}: tokenizer SHA-256 mismatch")
    links = {token_path: tokenizer.resolve(strict=True)}
    for target, (filename, size, length, digest) in FILES.items():
        path = (source / filename).resolve(strict=True)
        check_weights(path, size, length, digest)
        links[target] = path
    metadata = {name: encode(config) for name, config in configs(container).items()}
    for name in ("vae/config.json", "scheduler/scheduler_config.json"):
        if hashlib.sha256(metadata[name]).hexdigest() != pinned[name]["sha256"]:
            raise ValueError(f"{name}: installed defaults do not match the Base lockfile")
    if hashlib.sha256(metadata["transformer/config.json"]).hexdigest() != (
        "3e64be674ff9cf15412ebaa996e7bcbdb1132f0bb3e6e0b6bacbe1dfd78397d3"
    ):
        raise ValueError("transformer/config.json: unrecognized QwenImage21Transformer2DModel defaults")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "model"
        for name, data in metadata.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_bytes(data)
        for name, path in links.items():
            (root / name).symlink_to(path)
        root.rename(output)
    print(f"Verified Base tokenizer, scheduler and VAE SHA-256; prepared {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--container", default="comfyui-comfyui-1")
    args = parser.parse_args()
    try:
        prepare(args.source, args.tokenizer, args.output, args.container)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
