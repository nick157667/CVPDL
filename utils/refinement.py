"""Mask refinement: upsampling and CRF."""

import torch
import torch.nn.functional as F


def upsample_mask(mask: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Upsample a feature-resolution binary mask to (H, W)."""
    return F.interpolate(
        mask[None, None].float(), size=(H, W),
        mode='bilinear', align_corners=False,
    )[0, 0] > 0.5


def init_crf(image_size: int, device: str) -> tuple:
    """Initialize the GPU CRF module for boundary refinement.

    Returns:
        (crf_module, band_px, p_core) tuple.
    """
    import CRF as CRF_lib
    scale = float(image_size) / 512.0
    params = CRF_lib.FrankWolfeParams(
        scheme='fixed', stepsize=1.0, regularizer='l2',
        lambda_=1.0, lambda_learnable=False,
        x0_weight=0.0, x0_weight_learnable=False,
    )
    crf = CRF_lib.DenseGaussianCRF(
        classes=2,
        alpha=12.0 * scale, beta=0.03, gamma=4.0 * scale,
        spatial_weight=3.0, bilateral_weight=20.0,
        compatibility=1.0, init='potts', solver='fw',
        iterations=10, params=params,
    ).to(device)
    return crf, 10, 0.95


@torch.no_grad()
def crf_refine(crf_module, band_px: int, p_core: float, tgt_image: torch.Tensor, init_mask: torch.Tensor) -> torch.Tensor:
    """Refine a binary mask using GPU CRF on a narrow band around the boundary."""
    from utils.data import denormalize
    device = tgt_image.device
    H, W = init_mask.shape

    r = max(1, band_px // 2)
    ys, xs = torch.meshgrid(
        torch.arange(-r, r + 1, device=device),
        torch.arange(-r, r + 1, device=device), indexing='ij',
    )
    kernel = ((xs**2 + ys**2) <= r * r).float()[None, None]
    m0 = init_mask.float()[None, None]
    y = F.conv2d(m0, kernel, padding=r)
    ksum = float(kernel.sum().item())
    dil = (y > 0).squeeze()
    ero = (y == ksum).squeeze()
    band = dil ^ ero
    inside_core = ero
    outside_core = ~dil

    prob_fg = init_mask.float().clone()
    prob_fg[inside_core] = p_core
    prob_fg[outside_core] = 1.0 - p_core
    prob_fg[band] = 0.5

    logit_fg = torch.logit(prob_fg.clamp(1e-6, 1 - 1e-6))
    logits = torch.stack([-logit_fg, logit_fg], dim=0).unsqueeze(0).contiguous()

    img01 = denormalize(tgt_image[0]).clamp(0, 1).unsqueeze(0)
    logits_ref = crf_module(img01.to(device=device, dtype=torch.float32), logits)

    mask_crf = logits_ref[0, 1] > logits_ref[0, 0]
    result = init_mask.clone()
    result[band] = mask_crf[band]
    result[inside_core] = True
    result[outside_core] = False
    return result


# ──────── [Ours] PAMR: Pixel-Adaptive Mask Refinement ────────
# Araslanov & Roth, "Single-Stage Semantic Segmentation from Image Labels",
# CVPR 2020. Parameter-free: each pixel's label is repeatedly replaced by a
# colour-affinity-weighted average of its (dilated) 3x3 neighbours.

def _local_unfold(x: torch.Tensor, dilation: int) -> torch.Tensor:
    """(B,C,H,W) -> (B,C,8,H,W): the 8 neighbours at the given dilation."""
    B, C, H, W = x.shape
    xp = F.pad(x, [dilation] * 4, mode='replicate')
    cols = F.unfold(xp, kernel_size=3, dilation=dilation)  # (B, C*9, H*W)
    cols = cols.view(B, C, 9, H, W)
    return torch.cat([cols[:, :, :4], cols[:, :, 5:]], dim=2)


@torch.no_grad()
def pamr_refine(image: torch.Tensor, mask: torch.Tensor, size: int = 320,
                iters: int = 10, dilations=(1, 2, 4, 8, 12, 24),
                band_patches: float = 1.0) -> torch.Tensor:
    """Refine a binary feature-resolution mask with PAMR.

    Args:
        image: (1,3,H,W) normalized target image.
        mask:  (h,w) bool mask.
    Returns:
        (size,size) bool mask.
    """
    img = F.interpolate(image.float(), size=(size, size), mode='bilinear', align_corners=False)
    prob = F.interpolate(mask[None, None].float(), size=(size, size), mode='bilinear', align_corners=False)
    probs = torch.cat([1 - prob, prob], dim=1)

    # Affinities (computed once): -|I_i - I_j| / (0.1 * std_neighbourhood)
    xs = torch.cat([_local_unfold(img, d) for d in dilations], dim=2)  # (1,3,8D,H,W)
    diff = (xs - img.unsqueeze(2)).abs()
    std = xs.std(dim=2, keepdim=True)
    aff = -(diff / (1e-8 + 0.1 * std)).mean(dim=1, keepdim=True)        # (1,1,8D,H,W)
    aff = F.softmax(aff, dim=2)

    for _ in range(iters):
        nb = torch.cat([_local_unfold(probs, d) for d in dilations], dim=2)  # (1,2,8D,H,W)
        probs = (nb * aff).sum(dim=2)
    refined = probs[0, 1] > probs[0, 0]
    if band_patches <= 0:
        return refined
    # Only let PAMR decide inside a band of +-band_patches feature cells around
    # the coarse boundary; keep the coarse decision elsewhere (avoids holes in
    # textured interiors).
    coarse = prob[0, 0] > 0.5
    r = max(1, int(round(band_patches * size / mask.shape[-1])))
    k = torch.ones(1, 1, 2 * r + 1, 2 * r + 1, device=coarse.device)
    cnt = F.conv2d(coarse[None, None].float(), k, padding=r)[0, 0]
    inside, outside = cnt >= k.numel(), cnt == 0
    out = refined.clone()
    out[inside] = True
    out[outside] = False
    return out
