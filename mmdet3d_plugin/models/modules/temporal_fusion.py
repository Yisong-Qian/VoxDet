"""Shared temporal fusion primitives for causal multi-frame VoxDet.

The functions in this file deliberately have no MMDetection dependency.  This
makes the geometry and masking rules independently testable and keeps all old
VoxDet temporal experiments available as compatibility baselines.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def camera_to_lidar_from_img_inputs(img_inputs):
    """Build camera-to-LiDAR matrices from the stable rotation/translation fields.

    The current-frame pipeline inserts a BDA matrix before the original
    ``sensor2sensors`` field, while raw history inputs retain the seven-field
    image-loader layout.  Consequently, the camera transform is not at a
    stable tuple index.  Rotation and translation are always fields 1 and 2,
    so construct the homogeneous transform from those fields instead.
    """
    if img_inputs is None or len(img_inputs) < 3:
        raise ValueError("img_inputs must contain rotation and translation fields")
    rotation = img_inputs[1]
    translation = img_inputs[2]
    if not torch.is_tensor(rotation) or not torch.is_tensor(translation):
        raise TypeError("camera rotation and translation must be tensors")
    if rotation.shape[-2:] != (3, 3):
        raise ValueError(
            "camera rotation must end in [3,3], got {}".format(
                tuple(rotation.shape)
            )
        )
    if translation.shape != rotation.shape[:-2] + (3,):
        raise ValueError(
            "camera translation shape {} does not match rotation shape {}".format(
                tuple(translation.shape), tuple(rotation.shape)
            )
        )

    transform = torch.zeros(
        rotation.shape[:-2] + (4, 4),
        device=rotation.device,
        dtype=rotation.dtype,
    )
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = translation.to(
        device=rotation.device, dtype=rotation.dtype
    )
    transform[..., 3, 3] = 1
    return transform


def normalize_history_frame_inputs(history_frame_inputs, current_img_inputs):
    """Convert a raw history frame to the model's annotated image layout.

    Raw histories contain seven fields and end in ``camera_to_lidar``.  The
    annotation pipeline adds the clip-shared BDA transform at index 6 for the
    current frame, moving ``camera_to_lidar`` to index 7.  History lifting must
    receive that same BDA transform, not accidentally reinterpret its camera
    matrix as BDA.
    """
    if history_frame_inputs is None:
        return None
    normalized = list(history_frame_inputs)
    if len(normalized) == 7:
        if current_img_inputs is None or len(current_img_inputs) < 7:
            raise ValueError("current_img_inputs does not contain a BDA transform")
        camera_to_lidar = normalized[6]
        normalized = normalized[:6] + [current_img_inputs[6], camera_to_lidar]
    return normalized


def resize_flow(flow, size):
    """Resize a flow field and preserve its displacement units."""
    if flow is None:
        return None
    src_h, src_w = flow.shape[-2:]
    dst_h, dst_w = size
    if (src_h, src_w) == (dst_h, dst_w):
        return flow
    leading = flow.shape[:-3]
    resized = F.interpolate(
        flow.reshape(-1, 2, src_h, src_w),
        size=(dst_h, dst_w),
        mode="bilinear",
        align_corners=True,
    )
    resized[:, 0] *= float(dst_w) / float(max(src_w, 1))
    resized[:, 1] *= float(dst_h) / float(max(src_h, 1))
    return resized.reshape(*leading, 2, dst_h, dst_w)


def flow_warp_with_validity(feature, flow):
    """Backward-warp ``feature`` with a history-to-current flow field.

    This follows the convention already used by :mod:`fgfa`: at a current
    pixel ``p`` the history feature is sampled at ``p - flow(p)``.

    Args:
        feature: ``[B, C, H, W]`` tensor in the historical frame.
        flow: ``[B, 2, H, W]`` history-to-current displacement.

    Returns:
        A pair ``(warped, valid)`` where valid is ``[B, 1, H, W]`` and excludes
        out-of-image samples.
    """
    if feature.ndim != 4 or flow.ndim != 4:
        raise ValueError("feature and flow must both be four-dimensional")
    if feature.shape[0] != flow.shape[0] or feature.shape[-2:] != flow.shape[-2:]:
        raise ValueError("feature and flow batch/spatial shapes must match")

    batch, _, height, width = feature.shape
    dtype = flow.dtype
    ys, xs = torch.meshgrid(
        torch.arange(height, device=flow.device, dtype=dtype),
        torch.arange(width, device=flow.device, dtype=dtype),
    )
    base = torch.stack((xs, ys), dim=-1).unsqueeze(0)
    coords = base - flow.permute(0, 2, 3, 1)
    valid = (
        (coords[..., 0] >= 0)
        & (coords[..., 0] <= max(width - 1, 0))
        & (coords[..., 1] >= 0)
        & (coords[..., 1] <= max(height - 1, 0))
    ).unsqueeze(1)
    coords_x = 2.0 * coords[..., 0] / max(width - 1, 1) - 1.0
    coords_y = 2.0 * coords[..., 1] / max(height - 1, 1) - 1.0
    grid = torch.stack((coords_x, coords_y), dim=-1).to(dtype=feature.dtype)
    warped = F.grid_sample(
        feature,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )
    return warped, valid.to(dtype=feature.dtype)


def forward_backward_consistency_mask(
    flow_history_to_current,
    flow_current_to_history,
    alpha=0.01,
    beta=0.5,
):
    """Build an in-bounds forward/backward flow consistency mask.

    Inputs may be ``[B, 2, H, W]`` or ``[B, T, 2, H, W]``.  The output keeps
    the optional time dimension and has one channel.  The returned mask is in
    the same current-frame sampling domain used by :func:`flow_warp_with_validity`.
    """
    squeeze_time = flow_history_to_current.ndim == 4
    if squeeze_time:
        flow_history_to_current = flow_history_to_current.unsqueeze(1)
        flow_current_to_history = flow_current_to_history.unsqueeze(1)
    if flow_history_to_current.ndim != 5 or flow_current_to_history.ndim != 5:
        raise ValueError("flows must have shape [B,2,H,W] or [B,T,2,H,W]")
    if flow_history_to_current.shape != flow_current_to_history.shape:
        raise ValueError("forward and backward flow shapes must match")

    batch, time, _, height, width = flow_history_to_current.shape
    forward = flow_history_to_current.reshape(batch * time, 2, height, width)
    backward = flow_current_to_history.reshape(batch * time, 2, height, width)
    # Check f_hc(p) + f_ch(p + f_hc(p)) in the history domain.
    backward_at_destination, forward_valid = flow_warp_with_validity(
        backward, -forward
    )
    residual_sq = (forward + backward_at_destination).pow(2).sum(
        dim=1, keepdim=True
    )
    magnitude_sq = forward.pow(2).sum(dim=1, keepdim=True)
    magnitude_sq = magnitude_sq + backward_at_destination.pow(2).sum(
        dim=1, keepdim=True
    )
    consistent = residual_sq <= alpha * magnitude_sq + beta
    source_mask = forward_valid * consistent.to(forward_valid.dtype)
    # A current pixel samples its corresponding history location at p + f_ch.
    mask, backward_valid = flow_warp_with_validity(source_mask, -backward)
    mask = mask * backward_valid
    mask = mask.reshape(batch, time, 1, height, width)
    return mask[:, 0] if squeeze_time else mask


def rigid_flow_from_depth(
    history_depth,
    history_intrinsics,
    history_cam2lidar,
    history_post_rot,
    history_post_tran,
    current_intrinsics,
    current_cam2lidar,
    current_post_rot,
    current_post_tran,
    history_pose,
    current_pose,
):
    """Project historical depth into the current image and return rigid flow.

    All matrices are batched and operate on one camera.  Poses map LiDAR to
    world; ``cam2lidar`` maps camera coordinates to LiDAR.  The returned flow is
    defined on historical augmented pixels and is therefore directly
    comparable with a conventional history-to-current optical flow estimate.
    """
    if history_depth.ndim == 3:
        history_depth = history_depth.unsqueeze(1)
    batch, _, height, width = history_depth.shape
    device, dtype = history_depth.device, history_depth.dtype

    def matrix(value):
        value = torch.as_tensor(value, device=device, dtype=dtype)
        return value.unsqueeze(0) if value.ndim == 2 else value

    history_intrinsics = matrix(history_intrinsics)
    history_cam2lidar = matrix(history_cam2lidar)
    history_post_rot = matrix(history_post_rot)
    history_post_tran = torch.as_tensor(
        history_post_tran, device=device, dtype=dtype
    )
    current_intrinsics = matrix(current_intrinsics)
    current_cam2lidar = matrix(current_cam2lidar)
    current_post_rot = matrix(current_post_rot)
    current_post_tran = torch.as_tensor(
        current_post_tran, device=device, dtype=dtype
    )
    history_pose = matrix(history_pose)
    current_pose = matrix(current_pose)

    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
    )
    pixels_aug = torch.stack((xs, ys, torch.ones_like(xs)), dim=0)
    pixels_aug = pixels_aug.reshape(1, 3, -1).expand(batch, -1, -1)

    history_pixels = torch.linalg.solve(
        history_post_rot[:, :3, :3],
        pixels_aug - history_post_tran[:, :3].unsqueeze(-1),
    )
    history_rays = torch.linalg.solve(
        history_intrinsics[:, :3, :3], history_pixels
    )
    depth = history_depth.reshape(batch, 1, -1)
    history_camera_xyz = history_rays * depth
    ones = torch.ones(batch, 1, history_camera_xyz.shape[-1], device=device, dtype=dtype)
    history_camera_xyz1 = torch.cat((history_camera_xyz, ones), dim=1)
    history_lidar_xyz1 = torch.bmm(history_cam2lidar, history_camera_xyz1)
    world_xyz1 = torch.bmm(history_pose, history_lidar_xyz1)
    current_lidar_xyz1 = torch.linalg.solve(current_pose, world_xyz1)
    current_camera_xyz1 = torch.linalg.solve(current_cam2lidar, current_lidar_xyz1)
    current_camera_xyz = current_camera_xyz1[:, :3]
    projected = torch.bmm(
        current_intrinsics[:, :3, :3], current_camera_xyz
    )
    z = projected[:, 2:3]
    current_pixels = projected / z.clamp_min(1e-6)
    current_pixels_aug = torch.bmm(
        current_post_rot[:, :3, :3], current_pixels
    ) + current_post_tran[:, :3].unsqueeze(-1)

    flow = (current_pixels_aug[:, :2] - pixels_aug[:, :2]).reshape(
        batch, 2, height, width
    )
    u = current_pixels_aug[:, 0].reshape(batch, height, width)
    v = current_pixels_aug[:, 1].reshape(batch, height, width)
    valid = (
        (depth.reshape(batch, height, width) > 1e-3)
        & (z.reshape(batch, height, width) > 1e-3)
        & torch.isfinite(flow).all(dim=1)
        & (u >= 0)
        & (u <= max(width - 1, 0))
        & (v >= 0)
        & (v <= max(height - 1, 0))
    )
    flow = torch.nan_to_num(flow)
    return flow, valid.unsqueeze(1).to(dtype)


class TemporalFeatureFusion2D(nn.Module):
    """Per-pixel temporal fusion of aligned 2D features.

    ``masked_attention`` uses the current feature as query and performs
    attention only across time at the same pixel.  ``mean`` and ``cosine`` are
    inexpensive controls.  ``concat`` is the intentionally unaligned S1
    control.  A scalar zero-initialized residual gate makes the new path
    exactly equal to the single-frame path at initialization.
    """

    def __init__(
        self,
        channels,
        mode="masked_attention",
        num_history=3,
        embed_channels=None,
        temperature=1.0,
        temporal_decay=0.0,
        residual_init=0.0,
    ):
        super().__init__()
        if mode not in ("masked_attention", "mean", "cosine", "concat"):
            raise ValueError("unsupported 2D temporal fusion: {}".format(mode))
        self.channels = int(channels)
        self.mode = mode
        self.num_history = int(num_history)
        self.temperature = float(temperature)
        self.temporal_decay = float(temporal_decay)
        embed_channels = int(embed_channels or max(32, channels // 4))

        if mode in ("masked_attention", "cosine"):
            self.query = nn.Conv2d(channels, embed_channels, 1, bias=False)
            self.key = nn.Conv2d(channels, embed_channels, 1, bias=False)
            self.value = nn.Conv2d(channels, channels, 1, bias=False)
            self.out = nn.Conv2d(channels, channels, 1, bias=False)
        else:
            self.query = self.key = self.value = self.out = None
        if mode == "concat":
            self.concat_projection = nn.Conv2d(
                channels * (self.num_history + 1), channels, 1, bias=True
            )
        else:
            self.concat_projection = None
        self.residual_gate = nn.Parameter(torch.tensor(float(residual_init)))

    @staticmethod
    def _normalize_inputs(current, histories, valid):
        if current.ndim == 4:
            current = current.unsqueeze(1)
        if histories is None:
            return current, None, None
        if histories.ndim == 5:
            histories = histories.unsqueeze(2)
        if current.ndim != 5 or histories.ndim != 6:
            raise ValueError("expected current [B,N,C,H,W] and history [B,T,N,C,H,W]")
        if valid is None:
            valid = histories.new_ones(
                histories.shape[0], histories.shape[1], histories.shape[2], 1,
                histories.shape[-2], histories.shape[-1]
            )
        elif valid.ndim == 5:
            valid = valid.unsqueeze(2)
        if valid.shape[2] == 1 and histories.shape[2] > 1:
            valid = valid.expand(-1, -1, histories.shape[2], -1, -1, -1)
        return current, histories, valid.to(dtype=current.dtype)

    def forward(self, current, histories=None, valid=None):
        current, histories, valid = self._normalize_inputs(current, histories, valid)
        if histories is None or histories.shape[1] == 0:
            return current, None
        batch, time, cams, channels, height, width = histories.shape
        if channels != self.channels:
            raise ValueError("configured channels do not match input")
        time = min(time, self.num_history)
        histories = histories[:, :time]
        valid = valid[:, :time]

        if self.mode == "concat":
            padded = list((histories * valid).unbind(dim=1))
            while len(padded) < self.num_history:
                padded.append(torch.zeros_like(current))
            candidates = torch.cat([current] + padded, dim=2)
            aggregate = self.concat_projection(
                candidates.reshape(batch * cams, -1, height, width)
            ).reshape(batch, cams, channels, height, width)
            weights = None
        else:
            candidates = torch.cat([current.unsqueeze(1), histories], dim=1)
            candidate_valid = torch.cat(
                [current.new_ones(batch, 1, cams, 1, height, width), valid], dim=1
            )
            if self.temporal_decay > 0:
                ages = torch.arange(
                    time + 1, device=current.device, dtype=current.dtype
                ).view(1, time + 1, 1, 1, 1, 1)
                decay = torch.exp(-self.temporal_decay * ages)
            else:
                decay = 1.0

            if self.mode == "mean":
                weights = candidate_valid * decay
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
                aggregate = (weights * candidates).sum(dim=1)
            else:
                flat_current = current.reshape(batch * cams, channels, height, width)
                flat_candidates = candidates.permute(0, 2, 1, 3, 4, 5).reshape(
                    batch * cams * (time + 1), channels, height, width
                )
                query = F.normalize(self.query(flat_current), dim=1).reshape(
                    batch, cams, 1, -1, height, width
                ).permute(0, 2, 1, 3, 4, 5)
                key = F.normalize(self.key(flat_candidates), dim=1).reshape(
                    batch, cams, time + 1, -1, height, width
                ).permute(0, 2, 1, 3, 4, 5)
                logits = (query * key).sum(dim=3, keepdim=True)
                logits = logits / max(self.temperature, 1e-6)
                if self.mode == "masked_attention":
                    logits = logits / math.sqrt(max(key.shape[3], 1))
                if self.temporal_decay > 0:
                    logits = logits - self.temporal_decay * torch.arange(
                        time + 1, device=logits.device, dtype=logits.dtype
                    ).view(1, time + 1, 1, 1, 1, 1)
                logits = logits.masked_fill(candidate_valid <= 0, -1e4)
                weights = torch.softmax(logits, dim=1) * candidate_valid
                weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
                values = self.value(flat_candidates).reshape(
                    batch, cams, time + 1, channels, height, width
                ).permute(0, 2, 1, 3, 4, 5)
                aggregate = (weights * values).sum(dim=1)
                aggregate = self.out(
                    aggregate.reshape(batch * cams, channels, height, width)
                ).reshape(batch, cams, channels, height, width)

        has_valid_history = valid.sum(dim=1) > 0
        aggregate = torch.where(has_valid_history, aggregate, current)

        fused = current + self.residual_gate * (aggregate - current)
        return fused, weights


def warp_volume_to_current(
    history_volume,
    current_pose,
    history_pose,
    point_cloud_range,
):
    """Pose-warp a history volume into the current LiDAR coordinate frame.

    Volumes use VoxDet's ``[B,C,X,Y,Z]`` layout and poses map each LiDAR frame
    to world coordinates.  Only trilinear sampling at the same aligned voxel is
    performed; there is no global 3D attention.
    """
    if history_volume.ndim != 5:
        raise ValueError("history_volume must have shape [B,C,X,Y,Z]")
    batch, _, size_x, size_y, size_z = history_volume.shape
    device, volume_dtype = history_volume.device, history_volume.dtype
    # Pose inversion in fp16 is unsupported and numerically fragile.  Geometry
    # stays fp32 even under AMP; only the final sampling grid follows the volume.
    dtype = torch.float32
    current_pose = torch.as_tensor(current_pose, device=device, dtype=dtype)
    history_pose = torch.as_tensor(history_pose, device=device, dtype=dtype)
    if current_pose.ndim == 2:
        current_pose = current_pose.unsqueeze(0)
    if history_pose.ndim == 2:
        history_pose = history_pose.unsqueeze(0)
    if current_pose.shape[0] == 1 and batch > 1:
        current_pose = current_pose.expand(batch, -1, -1)
    if history_pose.shape[0] == 1 and batch > 1:
        history_pose = history_pose.expand(batch, -1, -1)

    x0, y0, z0, x1, y1, z1 = [float(value) for value in point_cloud_range]
    xs = x0 + (torch.arange(size_x, device=device, dtype=dtype) + 0.5) * (x1 - x0) / size_x
    ys = y0 + (torch.arange(size_y, device=device, dtype=dtype) + 0.5) * (y1 - y0) / size_y
    zs = z0 + (torch.arange(size_z, device=device, dtype=dtype) + 0.5) * (z1 - z0) / size_z
    xx, yy, zz = torch.meshgrid(xs, ys, zs)
    xyz1 = torch.stack((xx, yy, zz, torch.ones_like(xx)), dim=-1).reshape(1, -1, 4)
    xyz1 = xyz1.expand(batch, -1, -1)
    current_to_history = torch.linalg.inv(history_pose) @ current_pose
    history_xyz = torch.bmm(xyz1, current_to_history.transpose(1, 2))[..., :3]

    gx = 2.0 * (history_xyz[..., 0] - x0) / max(x1 - x0, 1e-6) - 1.0
    gy = 2.0 * (history_xyz[..., 1] - y0) / max(y1 - y0, 1e-6) - 1.0
    gz = 2.0 * (history_xyz[..., 2] - z0) / max(z1 - z0, 1e-6) - 1.0
    valid = ((gx >= -1) & (gx <= 1) & (gy >= -1) & (gy <= 1) & (gz >= -1) & (gz <= 1))

    # grid_sample's coordinates address W, H, D.  For [X,Y,Z] that is [Z,Y,X].
    grid = torch.stack((gz, gy, gx), dim=-1).reshape(
        batch, size_x, size_y, size_z, 3
    ).to(dtype=volume_dtype)
    warped = F.grid_sample(
        history_volume,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return warped, valid.reshape(batch, 1, size_x, size_y, size_z).to(dtype=volume_dtype)


class TemporalVolumeFusion(nn.Module):
    """Same-voxel temporal mean or masked attention for aligned 3D volumes."""

    def __init__(
        self,
        channels,
        mode="mean",
        embed_channels=None,
        temperature=1.0,
        temporal_decay=0.0,
        residual_init=0.0,
    ):
        super().__init__()
        if mode not in ("mean", "masked_attention"):
            raise ValueError("unsupported 3D temporal fusion: {}".format(mode))
        self.channels = int(channels)
        self.mode = mode
        self.temperature = float(temperature)
        self.temporal_decay = float(temporal_decay)
        embed_channels = int(embed_channels or max(16, channels // 4))
        if mode == "masked_attention":
            self.query = nn.Conv3d(channels, embed_channels, 1, bias=False)
            self.key = nn.Conv3d(channels, embed_channels, 1, bias=False)
            self.value = nn.Conv3d(channels, channels, 1, bias=False)
            self.out = nn.Conv3d(channels, channels, 1, bias=False)
        else:
            self.query = self.key = self.value = self.out = None
        self.residual_gate = nn.Parameter(torch.tensor(float(residual_init)))

    def forward(self, current, histories=None, valid=None):
        if histories is None or histories.numel() == 0:
            return current, None
        if current.ndim != 5 or histories.ndim != 6:
            raise ValueError("expected current [B,C,X,Y,Z] and histories [B,T,C,X,Y,Z]")
        batch, time, channels, sx, sy, sz = histories.shape
        if valid is None:
            valid = histories.new_ones(batch, time, 1, sx, sy, sz)
        current_valid = current.new_ones(batch, 1, 1, sx, sy, sz)
        candidate_valid = torch.cat((current_valid, valid.to(current.dtype)), dim=1)
        candidates = torch.cat((current.unsqueeze(1), histories), dim=1)

        ages = torch.arange(time + 1, device=current.device, dtype=current.dtype)
        if self.mode == "mean":
            weights = candidate_valid
            if self.temporal_decay > 0:
                weights = weights * torch.exp(-self.temporal_decay * ages).view(
                    1, time + 1, 1, 1, 1, 1
                )
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            aggregate = (weights * candidates).sum(dim=1)
        else:
            query = F.normalize(self.query(current), dim=1).unsqueeze(1)
            flat_candidates = candidates.reshape(batch * (time + 1), channels, sx, sy, sz)
            key = F.normalize(self.key(flat_candidates), dim=1).reshape(
                batch, time + 1, -1, sx, sy, sz
            )
            logits = (query * key).sum(dim=2, keepdim=True)
            logits = logits / max(self.temperature, 1e-6)
            if self.temporal_decay > 0:
                logits = logits - self.temporal_decay * ages.view(1, time + 1, 1, 1, 1, 1)
            logits = logits.masked_fill(candidate_valid <= 0, -1e4)
            weights = torch.softmax(logits, dim=1) * candidate_valid
            weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
            values = self.value(flat_candidates).reshape(
                batch, time + 1, channels, sx, sy, sz
            )
            aggregate = (weights * values).sum(dim=1)
            aggregate = self.out(aggregate)

        has_valid_history = valid.sum(dim=1) > 0
        aggregate = torch.where(has_valid_history, aggregate, current)

        fused = current + self.residual_gate * (aggregate - current)
        return fused, weights
