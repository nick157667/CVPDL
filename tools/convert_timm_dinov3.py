"""Convert timm DINOv3 ViT weights (HF: timm/vit_{size}_patch16_dinov3.lvd1689m)
into the official facebookresearch/dinov3 state-dict layout so that
models/__init__.py can load them via torch.hub unchanged.

Official DINOv3 weights are gated; the timm copies are ungated and carry the
same DINOv3 License. Key mapping:
    blocks.i.gamma_{1,2}  -> blocks.i.ls{1,2}.gamma
    reg_token             -> storage_tokens
    blocks.i.attn.qkv.bias  (absent in timm, all-zero)  -> zeros
    blocks.i.attn.qkv.bias_mask  -> [1]*q, [0]*k, [1]*v   (mask_k_bias=True)
    mask_token (unused at inference) -> zeros
    rope_embed.periods: computed buffer, taken from the freshly built model

Usage: python tools/convert_timm_dinov3.py {small|base|large} <model.safetensors> <out.pth>
"""
import sys

import torch
from safetensors.torch import load_file

HUB = {'small': 'dinov3_vits16', 'base': 'dinov3_vitb16', 'large': 'dinov3_vitl16'}


def main(size: str, src: str, out: str) -> None:
    sd = load_file(src)
    new = {}
    for k, v in sd.items():
        k2 = k.replace('.gamma_1', '.ls1.gamma').replace('.gamma_2', '.ls2.gamma')
        k2 = 'storage_tokens' if k2 == 'reg_token' else k2
        new[k2] = v

    ref = torch.hub.load('facebookresearch/dinov3', HUB[size], source='github', pretrained=False)
    ref_sd = ref.state_dict()
    for k, v in ref_sd.items():
        if k in new:
            continue
        if k.endswith('attn.qkv.bias'):
            new[k] = torch.zeros_like(v)
        elif k.endswith('attn.qkv.bias_mask'):
            o = v.shape[0]
            m = torch.ones_like(v)
            m[o // 3: 2 * o // 3] = 0
            new[k] = m
        elif k == 'mask_token':
            new[k] = torch.zeros_like(v)
        elif k.startswith('rope_embed.'):
            new[k] = v
    missing, unexpected = ref.load_state_dict(new, strict=True), None
    print('strict load OK:', missing)
    for k, v in ref_sd.items():
        assert new[k].shape == v.shape, (k, new[k].shape, v.shape)
    torch.save(new, out)
    print(f'saved {len(new)} tensors -> {out}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
