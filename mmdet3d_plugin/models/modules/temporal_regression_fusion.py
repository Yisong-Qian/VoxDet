import torch
import torch.nn as nn


def _flatten_feat(feat):
    squeeze_cam = False
    if feat.dim() == 4:
        feat = feat.unsqueeze(1)
        squeeze_cam = True
    if feat.dim() != 5:
        raise ValueError(f"Expected a 4D/5D tensor, but got shape={tuple(feat.shape)}")
    bsz, num_cam, channels, height, width = feat.shape
    return feat.reshape(bsz * num_cam, channels, height, width), (bsz, num_cam, height, width, squeeze_cam)


def _restore_feat(feat, meta):
    bsz, num_cam, height, width, squeeze_cam = meta
    feat = feat.view(bsz, num_cam, feat.shape[1], height, width)
    if squeeze_cam:
        feat = feat[:, 0]
    return feat


class Temporal2DConvFusion(nn.Module):
    """Lightweight learnable 2D temporal fusion for regression-only features."""

    def __init__(self, in_channels, out_channels, hidden_channels=None):
        super().__init__()
        hidden_channels = hidden_channels or max(out_channels, in_channels // 2)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, cur_feat, aligned_hist_feat):
        cur_feat_flat, meta = _flatten_feat(cur_feat)
        hist_feat_flat, _ = _flatten_feat(aligned_hist_feat)
        fused = self.net(torch.cat([cur_feat_flat, hist_feat_flat], dim=1))
        return _restore_feat(fused, meta)


class ConfidenceMapEstimator(nn.Module):
    """Fuse depth/motion masks into a single sigmoid confidence map."""

    def __init__(self, hidden_channels=16, use_depth_mask=True, use_motion_mask=True):
        super().__init__()
        self.use_depth_mask = bool(use_depth_mask)
        self.use_motion_mask = bool(use_motion_mask)
        in_channels = int(self.use_depth_mask) + int(self.use_motion_mask)
        if in_channels <= 0:
            self.net = None
            return
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

    def forward(self, depth_mask=None, motion_mask=None):
        if self.net is None:
            raise RuntimeError("ConfidenceMapEstimator has no active mask inputs.")

        inputs = []
        meta = None
        if self.use_depth_mask:
            if depth_mask is None:
                raise ValueError("depth_mask is required when use_depth_mask=True")
            depth_mask_flat, meta = _flatten_feat(depth_mask)
            inputs.append(depth_mask_flat)
        if self.use_motion_mask:
            if motion_mask is None:
                raise ValueError("motion_mask is required when use_motion_mask=True")
            motion_mask_flat, motion_meta = _flatten_feat(motion_mask)
            if meta is None:
                meta = motion_meta
            inputs.append(motion_mask_flat)

        conf = torch.sigmoid(self.net(torch.cat(inputs, dim=1)))
        return _restore_feat(conf, meta)


class Voxel3DResidualFusion(nn.Module):
    """Learnable 3D fusion for gated temporal voxel features."""

    def __init__(self, in_channels, out_channels=None, hidden_channels=None):
        super().__init__()
        out_channels = out_channels or in_channels
        hidden_channels = hidden_channels or out_channels
        self.net = nn.Sequential(
            nn.Conv3d(in_channels * 2, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, v_curr, v_aux):
        return self.net(torch.cat([v_curr, v_aux], dim=1))
