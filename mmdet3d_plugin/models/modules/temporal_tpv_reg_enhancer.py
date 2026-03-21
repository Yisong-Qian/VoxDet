import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import DeformConv2d

from mmdet3d_plugin.models.necks.spatial_deocupled_fpn_dense import DensePooling
#DensePooling：项目内 TPV pooling 实现（通常是带权重的 dense projection）

class TemporalTPVRegEnhancer(nn.Module):
    def __init__(
        self,
        enable=False,
        use_flow=True,  # Use current frame's flow TPV features
        use_history=True,   # Use previous frame's TPV features
        alpha=1.0,
        alpha_init=None,
        use_alpha_sigmoid=False,
        debug_shapes=False,
        use_adaptive_pooling=True,
        align_corners=True,
        gate_bias_init=2.0,
        debug_interval=200,
    ):
        super().__init__()
        self.enable = enable
        self.use_flow = use_flow
        self.use_history = use_history
        if alpha_init is None:
            alpha_init = alpha
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init))) # 融合权重参数
        self.use_alpha_sigmoid = bool(use_alpha_sigmoid)
        print(f"[TPVReg] use_alpha_sigmoid={self.use_alpha_sigmoid} alpha_init={self.alpha.item():.6f}")
        self.debug_shapes = debug_shapes
        self.use_adaptive_pooling = use_adaptive_pooling
        self.align_corners = align_corners
        self.gate_bias_init = gate_bias_init
        # Debugging控制
        self.debug_interval = int(debug_interval) if debug_interval is not None else 0
        self._debug_step = 0
        self._last_gate_stats = {}
        self._alpha_log_step = 0
        self._alpha_log_interval = 500

        # Reuse existing TPV pooling logic. 服用现有的TPV投影逻辑
        self.pool_xy = DensePooling(dim="xy")
        self.pool_yz = DensePooling(dim="yz")
        self.pool_zx = DensePooling(dim="zx")

        self.weights_conv = None
        self.flow_proj = None
        self._tpv_in_channels = None
        self._gate_in_channels = None
        self._gate_convs = nn.ModuleDict()
        self._plane_in_channels = None
        self._plane_mid_channels = None
        self.conv1x1_xy = None
        self.conv1x1_yz = None
        self.conv1x1_zx = None
        self.offset_xy = None
        self.offset_yz = None
        self.offset_zx = None
        self.defconv_xy = None
        self.defconv_yz = None
        self.defconv_zx = None
        self.gn_xy = None
        self.gn_yz = None
        self.gn_zx = None
        self.fuse_conv = None
        self.fuse_gn = None
        self.fuse_act = nn.ReLU(inplace=True)
        self.plane_act = nn.ReLU(inplace=True)

    # Initialize TPV layers
    def _ensure_tpv_layers(self, channels, device, dtype):  
        """
        根据当前 volume 的通道数 channels=C，确保相关层已经创建并在正确 device/dtype。
        这是“延迟初始化/动态构建”模式：第一次 forward 才知道 C。
        """
        # ----------- (1) TPV pooling 的权重预测层 -----------
        if self.use_adaptive_pooling: # 使用自适应池化时，初始化权重卷积
            if self.weights_conv is None or self._tpv_in_channels != channels:
                self.weights_conv = nn.Conv3d(channels, 3, kernel_size=1, bias=True)
                self.weights_conv = self.weights_conv.to(device=device, dtype=dtype)
                self._tpv_in_channels = channels
        # ----------- (2) 三路融合 gate：每个 plane 一个 Conv2d(3C -> 3) -----------
        if self._gate_in_channels is None or self._gate_in_channels != channels: # 初始化门控卷积
            self._gate_convs = nn.ModuleDict(
                {
                    "xy": nn.Conv2d(channels * 3, 3, kernel_size=1, bias=True),
                    "yz": nn.Conv2d(channels * 3, 3, kernel_size=1, bias=True),
                    "zx": nn.Conv2d(channels * 3, 3, kernel_size=1, bias=True),
                }
            )
            # 将 gate conv 移动到 device/dtype，并初始化 bias 使其默认偏向当前帧(t)
            for conv in self._gate_convs.values(): # 初始化门控卷积的权重和偏置
                conv = conv.to(device=device, dtype=dtype)
                if conv.bias is not None:
                    bias = conv.bias.data
                    bias.zero_()
                    bias[0] = self.gate_bias_init
                    bias[1] = -self.gate_bias_init
                    bias[2] = -self.gate_bias_init
            self._gate_in_channels = channels
        # ----------- (3) plane 内增强层（DeformConv2d + GN）与 3D fuse 层 -----------
        if self._plane_in_channels is None or self._plane_in_channels != channels:
            mid_channels = channels
            # 选择 GroupNorm 的组数
            def _pick_gn_groups(num_channels, max_groups=32):
                groups = min(max_groups, num_channels)
                while groups > 1 and num_channels % groups != 0:
                    groups -= 1
                return groups

            gn_groups = _pick_gn_groups(mid_channels)
            # 1x1 conv：plane 上通道混合，输出仍是 mid_channels=C
            self.conv1x1_xy = nn.Conv2d(channels, mid_channels, kernel_size=1)
            self.conv1x1_yz = nn.Conv2d(channels, mid_channels, kernel_size=1)
            self.conv1x1_zx = nn.Conv2d(channels, mid_channels, kernel_size=1)
            # DeformConv2d offset 通道：2*kH*kW = 2*3*3 = 18
            offset_ch = 2 * 3 * 3
            self.offset_xy = nn.Conv2d(mid_channels, offset_ch, 3, padding=3 // 2)
            self.offset_yz = nn.Conv2d(mid_channels, offset_ch, 3, padding=3 // 2)
            self.offset_zx = nn.Conv2d(mid_channels, offset_ch, 3, padding=3 // 2)
            # DeformConv2d：输入 [B,C,H,W] + offset [B,18,H,W] -> 输出 [B,C,H,W]
            self.defconv_xy = DeformConv2d(mid_channels, mid_channels, 3, padding=3 // 2, bias=False)
            self.defconv_yz = DeformConv2d(mid_channels, mid_channels, 3, padding=3 // 2, bias=False)
            self.defconv_zx = DeformConv2d(mid_channels, mid_channels, 3, padding=3 // 2, bias=False)
            # GroupNorm：对 plane 归一化
            self.gn_xy = nn.GroupNorm(gn_groups, mid_channels)
            self.gn_yz = nn.GroupNorm(gn_groups, mid_channels)
            self.gn_zx = nn.GroupNorm(gn_groups, mid_channels)
            # 3D fuse：对回投影 fused volume 做 1x1x1 通道混合
            self.fuse_conv = nn.Conv3d(mid_channels, channels, kernel_size=1, bias=False)
            self.fuse_gn = nn.GroupNorm(gn_groups, channels)
            # 把新建模块迁移到 device/dtype
            for module in [
                self.conv1x1_xy, self.conv1x1_yz, self.conv1x1_zx,
                self.offset_xy, self.offset_yz, self.offset_zx,
                self.defconv_xy, self.defconv_yz, self.defconv_zx,
                self.gn_xy, self.gn_yz, self.gn_zx,
                self.fuse_conv, self.fuse_gn,
            ]:
                module = module.to(device=device, dtype=dtype)

            self._plane_in_channels = channels
            self._plane_mid_channels = mid_channels

    def _maybe_project_flow(self, flow_volume, target_channels, target_shape): #flow尺寸与通道对齐
        """
        将 flow_volume 尺寸对齐到 target_shape=(X,Y,Z) 且通道对齐到 target_channels=C。
        flow_volume 期望形状 [B,Cf,Xf,Yf,Zf]
        """
        if flow_volume is None:
            return None
        if flow_volume.dim() != 5:
            return None
        # (1) 空间尺寸对齐：trilinear 插值到 (X,Y,Z)
        if flow_volume.shape[-3:] != target_shape:
            flow_volume = F.interpolate(
                flow_volume, size=target_shape, mode="trilinear", align_corners=self.align_corners
            )
        # (2) 通道对齐：1x1x1 卷积投影到 target_channels
        if flow_volume.shape[1] != target_channels:
            if self.flow_proj is None or self.flow_proj.in_channels != flow_volume.shape[1] or self.flow_proj.out_channels != target_channels:
                self.flow_proj = nn.Conv3d(flow_volume.shape[1], target_channels, kernel_size=1, bias=False)
                self.flow_proj = self.flow_proj.to(device=flow_volume.device, dtype=flow_volume.dtype)
            flow_volume = self.flow_proj(flow_volume)
        return flow_volume

    def _tpv_project(self, volume): # TPV投影
        """
        将 3D volume [B,C,X,Y,Z] 投影到三平面：
          XY: [B,C,X,Y]
          YZ: [B,C,Y,Z]
          ZX: [B,C,X,Z]
        然后对每个 plane 做 deform conv 增强。
        """
        # volume: [B, C, X, Y, Z]
        if self.use_adaptive_pooling:
            # weights: [B,3,X,Y,Z]
            weights = self.weights_conv(volume)  # [B, 3, X, Y, Z]
            # DensePooling 产生三平面特征（具体细节由你的 DensePooling 实现决定）
            feat_xy = self.pool_xy(volume, weights)  # [B, C, X, Y]
            feat_yz = self.pool_yz(volume, weights)  # [B, C, Y, Z]
            feat_zx = self.pool_zx(volume, weights)  # [B, C, X, Z]
        else:
            feat_xy = volume.mean(dim=4)
            feat_zx = volume.mean(dim=3)
            feat_yz = volume.mean(dim=2)
        # 对每个 plane 做 deform conv + GN + ReLU 增强
        feat_xy = self._enhance_plane(feat_xy, self.conv1x1_xy, self.offset_xy, self.defconv_xy, self.gn_xy) # 平面特征增强（DeformConv2d + GN + ReLU）
        feat_yz = self._enhance_plane(feat_yz, self.conv1x1_yz, self.offset_yz, self.defconv_yz, self.gn_yz)
        feat_zx = self._enhance_plane(feat_zx, self.conv1x1_zx, self.offset_zx, self.defconv_zx, self.gn_zx)
        return feat_xy, feat_yz, feat_zx

    def _enhance_plane(self, feat, conv1x1, off_conv, defconv, gn): 
        """
        plane 内增强：
          feat: [B,C,H,W]
          conv1x1: C->C
          off_conv: C->18 (offset)
          defconv: deform conv
          gn: group norm
        """
        f = self.plane_act(conv1x1(feat))
        off = off_conv(f)
        f_def = defconv(f, off)
        f_def = gn(f_def)
        return self.plane_act(f_def)

    def _tpv_unproject(self, feat_xy, feat_yz, feat_zx, target_shape): # TPV反投影融合/fuse_conv + fuse_gn + ReLU
        """
        将三平面特征回投影/广播到 3D volume，并做一次 3D fuse。
        target_shape=(X,Y,Z)
        """
        X, Y, Z = target_shape
        # 若 plane 分辨率与目标不一致，先插值对齐
        if feat_xy.shape[-2:] != (X, Y):
            feat_xy = F.interpolate(feat_xy, size=(X, Y), mode="bilinear", align_corners=False)
        if feat_yz.shape[-2:] != (Y, Z):
            feat_yz = F.interpolate(feat_yz, size=(Y, Z), mode="bilinear", align_corners=False)
        if feat_zx.shape[-2:] != (X, Z):
            feat_zx = F.interpolate(feat_zx, size=(X, Z), mode="bilinear", align_corners=False)
        # 广播回 3D：把缺失维度扩展（不拷贝数据的 expand）
        feat_xy_3d = feat_xy.unsqueeze(-1).expand(-1, -1, X, Y, Z)
        feat_yz_3d = feat_yz.unsqueeze(2).expand(-1, -1, X, Y, Z)
        feat_zx_3d = feat_zx.unsqueeze(3).expand(-1, -1, X, Y, Z)
        fused = feat_xy_3d + feat_yz_3d + feat_zx_3d # 简单相加融合 [B,C,X,Y,Z]
        # 1x1x1 conv + GN + ReLU：对 fused volume 做通道混合与归一化
        fused = self.fuse_conv(fused)
        fused = self.fuse_gn(fused)
        fused = self.fuse_act(fused)
        return fused

    def _gate_fuse(self, plane_t, plane_h, plane_f, gate_conv, name=None): 
        """
        在某一个 plane 上融合三个来源：(t 当前帧, h 历史对齐帧, f flow)
        输入 plane_* 形状均为 [B,C,H,W] 或 None
        gate_conv: Conv2d(3C -> 3)，输出 logits [B,3,H,W]
        """
        # 当前帧不存在就没法融合
        if plane_t is None:
            return None
        feats = [plane_t, plane_h, plane_f]
        # mask 标记哪些分支可用
        mask = torch.tensor([f is not None for f in feats], device=plane_t.device)
        if mask.sum().item() <= 1:
            return plane_t
        # 将缺失分支填 0，确保能 concat
        filled = []
        for feat in feats:
            if feat is None:
                filled.append(torch.zeros_like(plane_t))
            else:
                filled.append(feat)
        # 拼接得到 [B,3C,H,W]
        cat = torch.cat(filled, dim=1)  # [B, 3*C, H, W]
        # 产生融合 logits：[B,3,H,W]，三个通道对应 (t,h,f)
        weights = gate_conv(cat)  # [B, 3, H, W]
        # 若某些分支缺失，用大负数把其 softmax 权重压到 0
        if mask.sum().item() < 3:
            mask_view = mask.view(1, 3, 1, 1).to(dtype=weights.dtype)
            weights = weights + (mask_view - 1.0) * 1e4
        # softmax 得到权重（沿分支维度）
        weights = F.softmax(weights, dim=1)
        # debug：记录门控均值（每个分支在该 plane 上的平均权重）
        if self.debug_shapes and name is not None:
            with torch.no_grad():
                self._last_gate_stats[name] = weights.mean(dim=(0, 2, 3)).detach().cpu()
        fused = weights[:, 0:1] * filled[0] + weights[:, 1:2] * filled[1] + weights[:, 2:3] * filled[2]
        return fused

    def _build_grid_meta(self, reg_volume_t, grid_meta): 
        """
        构造 warp 所需元数据：
          point_cloud_range: [6] (x_min,y_min,z_min,x_max,y_max,z_max)
          voxel_size: [3] (vx,vy,vz)
        """
        if grid_meta is None:
            return None
        pc_range = grid_meta.get("point_cloud_range", None)
        voxel_size = grid_meta.get("voxel_size", None)
        if pc_range is None:
            return None
        pc_range = torch.as_tensor(pc_range, dtype=reg_volume_t.dtype, device=reg_volume_t.device)
        X, Y, Z = reg_volume_t.shape[-3:]
        if voxel_size is None:
            voxel_size = (pc_range[3:] - pc_range[:3]) / reg_volume_t.new_tensor([X, Y, Z])
        else:
            voxel_size = torch.as_tensor(voxel_size, dtype=reg_volume_t.dtype, device=reg_volume_t.device)
        return dict(point_cloud_range=pc_range, voxel_size=voxel_size)

    def _warp_volume(self, volume, T_w_t, T_w_tm1, grid_meta): 
        """
        将上一帧 volume (tm1) warp 到当前帧 (t) 的体素坐标系。
        volume: [B,C,X,Y,Z]
        T_w_t/T_w_tm1: [B,4,4] 或 [4,4]，表示各自坐标系到 world 的变换
        """
        if volume is None or T_w_t is None or T_w_tm1 is None:
            return None
        if grid_meta is None or "point_cloud_range" not in grid_meta:
            return None

        if T_w_t.dim() == 2:
            T_w_t = T_w_t.unsqueeze(0)
        if T_w_tm1.dim() == 2:
            T_w_tm1 = T_w_tm1.unsqueeze(0)

        pc_range = grid_meta["point_cloud_range"]
        voxel_size = grid_meta["voxel_size"]
        B, _, X, Y, Z = volume.shape

        xs = pc_range[0] + (torch.arange(X, device=volume.device, dtype=volume.dtype) + 0.5) * voxel_size[0]
        ys = pc_range[1] + (torch.arange(Y, device=volume.device, dtype=volume.dtype) + 0.5) * voxel_size[1]
        zs = pc_range[2] + (torch.arange(Z, device=volume.device, dtype=volume.dtype) + 0.5) * voxel_size[2]
        grid_x, grid_y, grid_z = torch.meshgrid(xs, ys, zs, indexing="ij")
        ones = torch.ones_like(grid_x)
        grid_h = torch.stack([grid_x, grid_y, grid_z, ones], dim=-1).view(1, -1, 4)  # [1, X*Y*Z, 4]
        grid_h = grid_h.repeat(B, 1, 1)

        T_tm1_t = torch.inverse(T_w_tm1) @ T_w_t
        pts_tm1 = grid_h @ T_tm1_t.transpose(1, 2)
        coords = pts_tm1[..., :3]

        ix = (coords[..., 0] - pc_range[0]) / voxel_size[0] - 0.5
        iy = (coords[..., 1] - pc_range[1]) / voxel_size[1] - 0.5
        iz = (coords[..., 2] - pc_range[2]) / voxel_size[2] - 0.5

        denom_x = float(max(X - 1, 1))
        denom_y = float(max(Y - 1, 1))
        denom_z = float(max(Z - 1, 1))
        ix_norm = 2.0 * ix / denom_x - 1.0
        iy_norm = 2.0 * iy / denom_y - 1.0
        iz_norm = 2.0 * iz / denom_z - 1.0

        grid_norm = torch.stack([iz_norm, iy_norm, ix_norm], dim=-1).view(B, X, Y, Z, 3)  # [B, X, Y, Z, 3]
        warped = F.grid_sample(
            volume,
            grid_norm,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=self.align_corners,
        )
        return warped

    def forward(
        self,
        reg_volume_t, # 当前帧回归体素体积 [B,C,X,Y,Z]
        reg_volume_tm1=None, # 上一帧回归体素体积 [B,C,X,Y,Z]
        flow_volume_t=None, # 当前帧 flow 体素体积 [B,C,X,Y,Z]
        T_w_t=None, # 当前帧到 world 的变换矩阵 [B,4,4] 或 [4,4]
        T_w_tm1=None,   # 上一帧到 world 的变换矩阵 [B,4,4] 或 [4,4]
        grid_meta=None, # 体素网格元数据（点云范围、体素大小等）
        tpv_t=None, # 可选的当前帧 TPV 特征，避免重复计算
    ):
        # reg_volume_t: [B, C, X, Y, Z]
        if reg_volume_t is None:       
            return None
        if reg_volume_t.dim() != 5:
            return reg_volume_t
        if not self.enable:
            return reg_volume_t

        if self.debug_shapes:
            assert reg_volume_t.dim() == 5
            assert reg_volume_t.shape[2] > 0 and reg_volume_t.shape[3] > 0 and reg_volume_t.shape[4] > 0
        # 判断是否使用历史帧和 flow 帧
        use_history = self.use_history and reg_volume_tm1 is not None and T_w_t is not None and T_w_tm1 is not None
        use_flow = self.use_flow and flow_volume_t is not None
        if not use_history and not use_flow:
            return reg_volume_t

        B, C, X, Y, Z = reg_volume_t.shape
        self._ensure_tpv_layers(C, reg_volume_t.device, reg_volume_t.dtype)

        grid_meta = self._build_grid_meta(reg_volume_t, grid_meta)
        # 对齐历史帧体素体积
        reg_volume_tm1_aligned = None
        if use_history:
            reg_volume_tm1_aligned = self._warp_volume(reg_volume_tm1, T_w_t, T_w_tm1, grid_meta) # 体素体积对齐
        # 对齐 flow 体素体积
        flow_volume_t = self._maybe_project_flow(flow_volume_t, C, (X, Y, Z)) # flow尺寸与通道对齐
        # 当前帧 TPV：若外部未提供则自己算
        if tpv_t is None: 
            tpv_t = self._tpv_project(reg_volume_t)
        # 历史 TPV：若历史 aligned 存在则算，否则全部 None
        tpv_h = self._tpv_project(reg_volume_tm1_aligned) if reg_volume_tm1_aligned is not None else (None, None, None)
        # flow TPV：若 flow volume 存在则算，否则 None
        tpv_f = self._tpv_project(flow_volume_t) if flow_volume_t is not None else (None, None, None)

        # 在三个平面门控融合TPV特征
        fused_xy = self._gate_fuse(tpv_t[0], tpv_h[0], tpv_f[0], self._gate_convs["xy"], name="xy") 
        fused_yz = self._gate_fuse(tpv_t[1], tpv_h[1], tpv_f[1], self._gate_convs["yz"], name="yz")
        fused_zx = self._gate_fuse(tpv_t[2], tpv_h[2], tpv_f[2], self._gate_convs["zx"], name="zx")
        # 三平面反投影融合回 3D volume
        fused_volume = self._tpv_unproject(fused_xy, fused_yz, fused_zx, (X, Y, Z)) # TPV反投影融合
        alpha = torch.sigmoid(self.alpha) if self.use_alpha_sigmoid else self.alpha # 融合权重
        reg_volume_enhanced = reg_volume_t + alpha * (fused_volume - reg_volume_t) # 融合增强

        if self._alpha_log_interval and self._alpha_log_interval > 0:
            self._alpha_log_step += 1
            if self._alpha_log_step % self._alpha_log_interval == 0:
                if self.use_alpha_sigmoid:
                    print(f"[TPVReg] alpha={alpha.item():.6f} (raw={self.alpha.item():.6f})")
                else:
                    print(f"[TPVReg] alpha={self.alpha.item():.6f}")

        if self.debug_shapes:
            assert reg_volume_enhanced.shape == reg_volume_t.shape
            if torch.isnan(reg_volume_enhanced).any():
                raise ValueError("TemporalTPVRegEnhancer produced NaNs.")
            if self.debug_interval > 0:
                self._debug_step += 1
                if self._debug_step % self.debug_interval == 0:
                    delta = (reg_volume_enhanced - reg_volume_t).abs().mean().item()
                    xy_shape = tuple(fused_xy.shape) if fused_xy is not None else None
                    yz_shape = tuple(fused_yz.shape) if fused_yz is not None else None
                    zx_shape = tuple(fused_zx.shape) if fused_zx is not None else None
                    w_xy = self._last_gate_stats.get("xy", None)
                    w_yz = self._last_gate_stats.get("yz", None)
                    w_zx = self._last_gate_stats.get("zx", None)
                    print(
                        f"[TPVReg] step={self._debug_step} delta={delta:.6f} "
                        f"xy={xy_shape} yz={yz_shape} zx={zx_shape} "
                        f"use_h={reg_volume_tm1_aligned is not None} use_f={flow_volume_t is not None}"
                    )
                    if w_xy is not None and w_yz is not None and w_zx is not None:
                        print(
                            "[TPVReg] gate_mean "
                            f"xy={w_xy.tolist()} yz={w_yz.tolist()} zx={w_zx.tolist()}"
                        )

        return reg_volume_enhanced
