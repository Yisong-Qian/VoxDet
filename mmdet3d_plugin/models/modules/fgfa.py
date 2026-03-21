import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2_normalize(x, eps=1e-6):
    norm = torch.sqrt(torch.sum(x * x, dim=1, keepdim=True) + eps)
    return x / norm


def flow_warp(feat, flow):
    """Warp features using optical flow from prev->current.

    Args:
        feat (Tensor): [B, C, H, W]
        flow (Tensor): [B, 2, H, W]
    """
    feat = feat.contiguous()
    flow = flow.contiguous()
    B, C, H, W = feat.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(0, H, device=feat.device),
        torch.arange(0, W, device=feat.device)
    )
    grid = torch.stack((grid_x, grid_y), dim=2).float()  # H x W x 2
    grid = grid.unsqueeze(0).repeat(B, 1, 1, 1)
    flow = flow.permute(0, 2, 3, 1)
    coords = grid - flow
    coords_x = 2.0 * coords[..., 0] / max(W - 1, 1) - 1.0
    coords_y = 2.0 * coords[..., 1] / max(H - 1, 1) - 1.0
    grid_norm = torch.stack((coords_x, coords_y), dim=3)
    warped = F.grid_sample(feat, grid_norm, align_corners=True)
    return warped


def warp_features(hist_feats, flow):
    """Warp a sequence of history features with optical flow (hist -> cur).

    Args:
        hist_feats (Tensor): [B, T, N, C, H, W] or [B, T, C, H, W]
        flow (Tensor): [B, T, 2, H, W]

    Returns:
        Tensor: warped history features [B, T, N, C, H, W]
    """
    if hist_feats is None or flow is None:
        return None

    hist_feats = hist_feats.contiguous()
    flow = flow.contiguous()

    if hist_feats.dim() == 5:
        hist_feats = hist_feats.unsqueeze(2)  # assume single camera -> N=1

    B, T, N, C, H, W = hist_feats.shape
    flow = flow.unsqueeze(2) if flow.dim() == 4 else flow
    assert flow is not None and flow.shape[:2] == (B, T)

    flow = flow.unsqueeze(2).expand(-1, -1, N, -1, -1, -1)
    warped = flow_warp(
        hist_feats.reshape(B * T * N, C, H, W),
        flow.reshape(B * T * N, 2, H, W),
    )
    return warped.view(B, T, N, C, H, W)


class FGFAEmbedding(nn.Module):
    """Embedding network used for adaptive FGFA weighting."""

    def __init__(self, in_channels, embed_channels=None):
        super().__init__()
        embed_channels = embed_channels or in_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, embed_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_channels, embed_channels, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_channels, embed_channels, kernel_size=1, bias=True),
        )

    def forward(self, x):
        return self.net(x)


class AdaptiveFGFAAggregator(nn.Module):
    """Adaptive FGFA fusion following Eq.(4) with cosine similarity weighting.

    NOTE: This module assumes history features have been warped already.
    Warping should be done outside via `warp_features` to avoid double warping.
    """

    def __init__(self, channels, embed_channels=None, temperature=1.0, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.temperature = temperature
        self.embedding = FGFAEmbedding(channels, embed_channels or channels)

    def forward(self, ref_feats, warped_feats):
        """
        Args:
            ref_feats (Tensor): [B, N, C, H, W] or [B, C, H, W]
            warped_feats (Tensor): [B, T, N, C, H, W] or [B, T, C, H, W]
        Returns:
            Tensor: fused feature [B, N, C, H, W]
        """
        if ref_feats is None:
            return ref_feats

        if ref_feats.dim() == 4:
            ref_feats = ref_feats.unsqueeze(1)  # B x 1 x C x H x W
        if warped_feats is None:
            # no history available or fgfa disabled
            return ref_feats
        if warped_feats.dim() == 5:
            warped_feats = warped_feats.unsqueeze(2)  # B x T x 1 x C x H x W
        elif warped_feats.dim() == 4:
            warped_feats = warped_feats.unsqueeze(0).unsqueeze(2)

        B, N, C, H, W = ref_feats.shape
        Bw, T, Nw, Cw, Hw, Ww = warped_feats.shape
        # align shapes if camera counts differ; fallback to minimum camera count
        Nc = min(N, Nw)
        if Hw != H or Ww != W:
            warped_feats = F.interpolate(
                warped_feats.view(Bw * T * Nw, Cw, Hw, Ww),
                size=(H, W),
                mode="bilinear",
                align_corners=True,
            ).view(Bw, T, Nw, Cw, H, W)
        warped_feats = warped_feats[:, :, :Nc, :C, :, :]
        ref_feats = ref_feats[:, :Nc, :, :, :]

        # candidate list = [current] + history
        candidates = torch.cat([ref_feats.unsqueeze(1), warped_feats], dim=1)  # B x (T+1) x Nc x C x H x W

        ref_embed = _l2_normalize(
            self.embedding(ref_feats.reshape(B * Nc, C, H, W)),
            eps=self.eps,
        ).view(B, 1, Nc, -1, H, W)

        cand_embed = _l2_normalize(
            self.embedding(candidates.reshape(B * (T + 1) * Nc, C, H, W)),
            eps=self.eps,
        ).view(B, T + 1, Nc, -1, H, W)

        sim = (cand_embed * ref_embed).sum(dim=3) / self.temperature  # B x (T+1) x Nc x H x W
        weights = torch.softmax(sim, dim=1)

        fused = (weights.unsqueeze(3) * candidates).sum(dim=1)  # B x Nc x C x H x W
        return fused
