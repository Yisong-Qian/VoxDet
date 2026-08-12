import torch
import torch.nn as nn
import numpy as np
import time
from mmcv.runner import BaseModule
from mmdet.models import DETECTORS
from mmdet3d.models import builder
import torch.nn.functional as F
from optical_flow.gmflow.gmflow.gmflow import GMFlow
from optical_flow.gmflow.utils.utils import InputPadder #把输入pad到适合GMFlow的尺寸
from mmdet3d_plugin.models.modules.fgfa import ( #FGFA时序特征融合模块
    AdaptiveFGFAAggregator,
    flow_warp,
    warp_features,
)
from mmdet3d_plugin.models.modules.flow_bev_fusion import FlowBEVFusion     #融合原始coarse_queries和光流生成的flow_bev
from mmdet3d_plugin.models.modules.temporal_tpv_reg_enhancer import TemporalTPVRegEnhancer  #实现回归分支的时序增强
from mmdet3d_plugin.models.modules.temporal_regression_fusion import (
    ConfidenceMapEstimator,
    Temporal2DConvFusion,
)
from mmdet3d_plugin.models.modules.temporal_fusion import (
    TemporalFeatureFusion2D,
    TemporalVolumeFusion,
    camera_to_lidar_from_img_inputs,
    flow_warp_with_validity,
    forward_backward_consistency_mask,
    normalize_history_frame_inputs,
    rigid_flow_from_depth,
    resize_flow,
    warp_volume_to_current,
)

#沿某个维度dim，从当前位置向“正方向”统计有多少个连续相同值，用作与gt_offset
def run_length_positive(t, dim):
    shape = t.shape
    L = shape[dim]
    out = torch.empty_like(t, dtype=torch.int32)
    
    idx_last = [slice(None)] * len(shape)
    idx_last[dim] = -1
    out[tuple(idx_last)] = torch.tensor(1, dtype=torch.int32, device=t.device)
    
    for i in range(L - 2, -1, -1):
        idx = [slice(None)] * len(shape)
        idx[dim] = i
        idx_next = [slice(None)] * len(shape)
        idx_next[dim] = i + 1
        
        current = t[tuple(idx)]
        nxt = t[tuple(idx_next)]
        
        cond = (current == nxt)
        out_next = out[tuple(idx_next)]
        
        val = torch.where(cond, out_next + 1, torch.tensor(1, dtype=torch.int32, device=t.device))
        out[tuple(idx)] = val
        
    return out

#分别计算正方向和负方向的连续长度，用于同一计算offset的六个方向的offset
def run_length_along_dim(t, dim, direction):
    if direction == 'positive':
        return run_length_positive(t, dim)
    else:
        t_flip = torch.flip(t, dims=(dim,))
        out_flip = run_length_positive(t_flip, dim)
        return torch.flip(out_flip, dims=(dim,))

#输入为occupancy GT，对于每个voxel分别计算它在6个方向上的连续长度,输出6通道张量，即这个voxel所在的同类区域，在6个方向上还能延伸多远，有助于回归head学习物体结构
def compute_all_direction_distances(gt_occ):
    B, X, Y, Z = gt_occ.shape

    dist_x_pos = run_length_along_dim(gt_occ, 1, 'positive')
    dist_x_neg = run_length_along_dim(gt_occ, 1, 'negative')
    dist_y_pos = run_length_along_dim(gt_occ, 2, 'positive')
    dist_y_neg = run_length_along_dim(gt_occ, 2, 'negative')
    dist_z_pos = run_length_along_dim(gt_occ, 3, 'positive')
    dist_z_neg = run_length_along_dim(gt_occ, 3, 'negative')
    
    distances = torch.stack([dist_x_pos, dist_x_neg, dist_y_pos, dist_y_neg, dist_z_pos, dist_z_neg], dim=1)
    return distances

@DETECTORS.register_module()    #注册detector，可以被MMDetection注册器识别
class VoxDet(BaseModule):
    def __init__(   #模块初始化，进行函数定义
        self,
        img_backbone,
        img_neck,
        depth_net,
        img_view_transformer,
        proposal_layer,
        VoxFormer_head,
        occ_encoder_backbone=None,
        occ_encoder_neck=None,
        pts_bbox_head=None,
        pts_bbox_head_aux=None,
        depth_loss=False,
        train_cfg=None,
        test_cfg=None,
        use_gt_refine=False,
        car_scale_filter_max=None,
        car_scale_filter_min=None,
        global_scale_filter_min=None,
        gmflow_cfg=None,
        use_fgfa=False,
        use_decoupled_fgfa=False,
        use_fgfa_position='backbone',
        fgfa_num_history=None,
        use_flow_lss=False,
        flow_lss_fuse=False,
        flow_lss_reg_only=False,
        flow_bev_injection=False,
        temporal_reg_2d_fusion=None,
        temporal_reg_enhance=None,
        temporal_fusion=None,
        use_history_offset_loss=False,
        history_offset_loss_weight=0.0,
    ):
        super().__init__()  #调用父类初始化

        self.img_backbone = builder.build_backbone(img_backbone)    #构建图象backbone
        self.img_neck = builder.build_neck(img_neck)    #构建图象neck
        self.global_scale_filter_min = global_scale_filter_min  #保存GT refine参数
        self.depth_net = builder.build_neck(depth_net)  #构建depth_net，根据图象特征和相机参数生成context：语义特征 & depth:深度分布
        if img_view_transformer is not None:    
            self.img_view_transformer = builder.build_neck(img_view_transformer)    #构建img_view_transformer,把context+depth从图象空间lifting到BEV/voxel空间
        self.proposal_layer = builder.build_head(proposal_layer)    #构建proposal_layer，生成proposal/query，引导VoxFormer_head
        self.VoxFormer_head = builder.build_head(VoxFormer_head)    #构建VoxFormer_head，把图象上下文特征context，proposal，相机参数，coarse BEV/voxel query，depth分布最终融合成3D voxel feature
        #保存GT refine控制参数
        self.use_gt_refine = use_gt_refine
        self.car_scale_filter_max = car_scale_filter_max
        self.car_scale_filter_min = car_scale_filter_min
        #构建occupancy encoder，VoxFormer_head得到初始voxel feature后，再通过这里做一个更深的3D特征编码
        if occ_encoder_backbone is not None:
            self.occ_encoder_backbone = builder.build_backbone(occ_encoder_backbone)
        if occ_encoder_neck is not None:
            self.occ_encoder_neck = builder.build_neck(occ_encoder_neck)
        #构建最终head，pts_bbox_head:主预测头，输出output_voxels和output_bbox， pts_bbox_head_aux：辅助头，给训练增加辅助监督
        self.pts_bbox_head = builder.build_head(pts_bbox_head)
        if pts_bbox_head_aux is not None:
            self.pts_bbox_head_aux = builder.build_head(pts_bbox_head_aux)
        #保存depth loss开关   
        self.depth_loss = depth_loss

        # Unified causal temporal path.  Legacy FGFA / Flow-LSS / TPV switches
        # remain available for controlled S1/S2 comparisons, but new work
        # should be configured through this single dictionary.
        self.temporal_fusion_cfg = temporal_fusion or {}
        self.temporal_fusion_enabled = bool(
            self.temporal_fusion_cfg.get('enabled', False)
        )
        self.temporal_mode = self.temporal_fusion_cfg.get('mode', 'hybrid')
        if self.temporal_mode not in ('2d', '3d', 'hybrid'):
            raise ValueError("temporal_fusion.mode must be '2d', '3d', or 'hybrid'")
        self.temporal_num_history = max(
            0, int(self.temporal_fusion_cfg.get('num_history', 3))
        )
        self.temporal_frame_stride = max(
            1, int(self.temporal_fusion_cfg.get('frame_stride', 1))
        )
        self.temporal_alignment = self.temporal_fusion_cfg.get('alignment', 'flow')
        self.temporal_bidirectional_flow = bool(
            self.temporal_fusion_cfg.get('bidirectional_flow', True)
        )
        self.temporal_decouple_depth = bool(
            self.temporal_fusion_cfg.get('decouple_depth', True)
        )
        self.temporal_dynamic_mask = bool(
            self.temporal_fusion_cfg.get('dynamic_mask', True)
        )
        self.temporal_strict = bool(self.temporal_fusion_cfg.get('strict', True))
        self.temporal_injection = self.temporal_fusion_cfg.get('injection', 'both')
        if self.temporal_injection not in ('classification', 'regression', 'both'):
            raise ValueError(
                "temporal_fusion.injection must be classification, regression, or both"
            )
        self.temporal_pc_range = self.temporal_fusion_cfg.get(
            'point_cloud_range', None
        )
        self.temporal_visible_history_weight = float(
            self.temporal_fusion_cfg.get('visible_history_weight', 0.25)
        )
        self.temporal_hidden_ce_weight = float(
            self.temporal_fusion_cfg.get('hidden_ce_weight', 0.0)
        )
        self.temporal_kl_weight = float(
            self.temporal_fusion_cfg.get('kl_weight', 0.0)
        )
        self.temporal_profile_efficiency = bool(
            self.temporal_fusion_cfg.get('profile_efficiency', False)
        )
        self.temporal_fuser_2d = None
        self.temporal_fuser_3d = None
        self._temporal_history_neck = None
        self._temporal_flow_valid_feature = None
        self._temporal_hidden_volume = None
        self._temporal_current_volume = None
        self._temporal_aligned_volumes = None
        self._temporal_aligned_validity = None
        self._temporal_current_frustum = None
        self._temporal_current_visibility = None
        self._temporal_diagnostics = {}

        if self.temporal_fusion_enabled:
            channels_2d = int(getattr(self.depth_net, 'numC_input', 512))
            channels_3d = int(getattr(self.depth_net, 'numC_Trans', 128))
            if self.temporal_mode in ('2d', 'hybrid'):
                self.temporal_fuser_2d = TemporalFeatureFusion2D(
                    channels=channels_2d,
                    mode=self.temporal_fusion_cfg.get(
                        'fusion_2d', 'masked_attention'
                    ),
                    num_history=self.temporal_num_history,
                    embed_channels=self.temporal_fusion_cfg.get(
                        'attention_channels_2d', None
                    ),
                    temperature=self.temporal_fusion_cfg.get(
                        'attention_temperature', 1.0
                    ),
                    temporal_decay=self.temporal_fusion_cfg.get(
                        'temporal_decay', 0.1
                    ),
                    residual_init=self.temporal_fusion_cfg.get(
                        'residual_init_2d', 0.0
                    ),
                )
            if self.temporal_mode in ('3d', 'hybrid'):
                self.temporal_fuser_3d = TemporalVolumeFusion(
                    channels=channels_3d,
                    mode=self.temporal_fusion_cfg.get('fusion_3d', 'mean'),
                    embed_channels=self.temporal_fusion_cfg.get(
                        'attention_channels_3d', None
                    ),
                    temperature=self.temporal_fusion_cfg.get(
                        'attention_temperature', 1.0
                    ),
                    temporal_decay=self.temporal_fusion_cfg.get(
                        'temporal_decay', 0.1
                    ),
                    residual_init=self.temporal_fusion_cfg.get(
                        'residual_init_3d', 0.0
                    ),
                )

        #初始化GMFlow模块，是否使用在线光流
        self.gmflow_cfg = gmflow_cfg
        if gmflow_cfg is not None:
            self.gmflow_model = GMFlow(
                num_scales=gmflow_cfg.get('num_scales', 2),
                upsample_factor=gmflow_cfg.get('upsample_factor', 4),
                feature_channels=gmflow_cfg.get('feature_channels', 128),
                attention_type=gmflow_cfg.get('attention_type', 'swin'),
                num_transformer_layers=gmflow_cfg.get('num_transformer_layers', 6),
                ffn_dim_expansion=gmflow_cfg.get('ffn_dim_expansion', 4),
                num_head=gmflow_cfg.get('num_head', 1),
            )
            ckpt_path = gmflow_cfg.get('ckpt_path', None)
            if ckpt_path is not None:
                state = torch.load(ckpt_path, map_location='cpu')
                self.gmflow_model.load_state_dict(state['model'] if 'model' in state else state, strict=True)
            self.gmflow_model.eval()
            for p in self.gmflow_model.parameters():
                p.requires_grad = False
            self.gmflow_padding = gmflow_cfg.get('padding_factor', 32)
            self.gmflow_attn_splits = gmflow_cfg.get('attn_splits_list', [2, 8])
            self.gmflow_corr_radius = gmflow_cfg.get('corr_radius_list', [-1, 4])
            self.gmflow_prop_radius = gmflow_cfg.get('prop_radius_list', [-1, 1])
        else:
            self.gmflow_model = None
            self.gmflow_prop_radius = None

        #初始化Flow-LSS模块
        self.use_fgfa = use_fgfa    
        self.use_flow_lss = use_flow_lss    #是否使用光流构造一份flow-based BEV
        self.flow_lss_fuse = flow_lss_fuse  #是否把flow_bev融入coarse BEV
        self.flow_lss_reg_only = flow_lss_reg_only  #flow_bev是否只影响回归分支
        self.flow_bev_injection = flow_bev_injection    #融合flow_bev是否开启motion injection机制
        self._temporal_flow_bev = None  #缓存当前flow BEV，为后续temporal reg enhancer使用

        self.flow_feat_encoder = None
        self.flow_feat_channels = None
        self.flow_bev_fuser = None
        #若启用Flow-LSS，则构造光流特征编码器
        if self.use_flow_lss:
            self.flow_feat_channels = getattr(self.depth_net, 'numC_Trans', None)
            if self.flow_feat_channels is None:
                self.flow_feat_channels = getattr(self.depth_net, 'numC_input', None)
            #构建flow_feat_encoder，确保光流能像图象特征一样送入img_view_transformer
            if self.flow_feat_channels is not None:
                self.flow_feat_encoder = nn.Sequential(
                    nn.Conv2d(2, self.flow_feat_channels, kernel_size=3, stride=1, padding=1, bias=False),
                    nn.BatchNorm2d(self.flow_feat_channels),
                    nn.ReLU(inplace=True),
                )
                #构建FlowBEVFusion，融合原始coarse_queries和flow_bev
                self.flow_bev_fuser = FlowBEVFusion(
                    self.flow_feat_channels,
                    use_motion_injection=self.flow_bev_injection,
                )

        #初始化FGFA模块
        #控制最多使用多少历史帧
        if fgfa_num_history is None:
            self.fgfa_num_history = None  # use all provided history frames
        else:
            self.fgfa_num_history = max(0, int(fgfa_num_history))
        #选择FGFA的融合位置
        fgfa_position = use_fgfa_position if use_fgfa_position in ['backbone', 'neck'] else 'backbone'
        if fgfa_position == 'neck' and self.img_neck is None:
            fgfa_position = 'backbone'
        self.use_fgfa_position = fgfa_position
        #内部辅助函数，用于推断neck输出通道数
        def infer_neck_out_channels(neck):
            if neck is None:
                return None
            out_channels = getattr(neck, 'out_channels', None)
            if isinstance(out_channels, (list, tuple)):
                neck_name = neck.__class__.__name__
                if neck_name.startswith("SECONDFPN") or hasattr(neck, "deblocks"):
                    return int(sum(out_channels))
                return int(out_channels[0]) if out_channels else None
            if isinstance(out_channels, int):
                return int(out_channels)
            return None
        #设定FGFA输入通道，如果在neck上融合，就尝试用neck输出通道数，否则默认使用depth_net输入通道数
        if self.use_fgfa_position == 'neck':
            self.fgfa_channels = infer_neck_out_channels(self.img_neck)
        else:
            self.fgfa_channels = getattr(self.depth_net, 'numC_input', None)

        if self.fgfa_channels is None:
            self.fgfa_channels = getattr(self.depth_net, 'numC_input', None)
        #构建FGFA聚合器
        self.fgfa_adaptive_aggregator = None
        if self.use_fgfa and self.fgfa_channels is not None:
            self.fgfa_adaptive_aggregator = AdaptiveFGFAAggregator(self.fgfa_channels)
        self.use_decoupled_fgfa = use_decoupled_fgfa    #FGFA之后，是否容context分支和depth分支使用不同特征
        #打印日志频率
        self._fgfa_position_logged = False
        self._fgfa_channels_logged = False
        self._fgfa_history_logged = False
        self._fgfa_flow_step = 0
        self._fgfa_flow_log_interval = 500
        self._fgfa_fusion_step = 0
        self._fgfa_fusion_log_interval = 500
        self._flow_lss_logged = False
        print(f"[FGFA] enabled = {self.use_fgfa}, mode = adaptive_only, decoupled = {self.use_decoupled_fgfa}, "
              f"position = {self.use_fgfa_position}")

        # regression-only 2D temporal fusion + confidence-guided lifting
        self.temporal_reg_2d_cfg = temporal_reg_2d_fusion or {}
        self.enable_temporal_reg_2d_fusion = bool(self.temporal_reg_2d_cfg.get("enable", False))
        self.temporal_reg_2d_keep_flow_lss_fuse = bool(
            self.temporal_reg_2d_cfg.get("keep_flow_lss_fuse", False)
        )
        self.temporal_reg_2d_strict = bool(self.temporal_reg_2d_cfg.get("strict", False))
        self.temporal_reg_2d_debug = bool(self.temporal_reg_2d_cfg.get("debug", False))
        self.temporal_reg_2d_debug_interval = int(self.temporal_reg_2d_cfg.get("debug_interval", 200))
        self.temporal_reg_2d_history_index = int(self.temporal_reg_2d_cfg.get("history_index", 0))
        self.temporal_reg_2d_use_depth_mask = bool(self.temporal_reg_2d_cfg.get("use_depth_mask", True))
        self.temporal_reg_2d_use_motion_mask = bool(self.temporal_reg_2d_cfg.get("use_motion_mask", True))
        self.temporal_reg_2d_depth_temp = float(self.temporal_reg_2d_cfg.get("depth_mask_temperature", 0.5))
        self.temporal_reg_2d_motion_temp = float(self.temporal_reg_2d_cfg.get("motion_mask_temperature", 1.0))
        self.temporal_reg_2d_conf_volume_mode = self.temporal_reg_2d_cfg.get("confidence_volume_mode", "exp")
        self.temporal_reg_2d_conf_volume_temp = float(
            self.temporal_reg_2d_cfg.get("confidence_volume_temperature", 1.0)
        )
        self.temporal_reg_2d_fuser = None
        self.temporal_reg_conf_net = None
        self.temporal_reg_2d_in_channels = None
        self.temporal_reg_2d_conf_inputs = None
        self._temporal_reg_2d_step = 0

        #初始化temporal reg enhancer
        self.temporal_reg_enhance_cfg = temporal_reg_enhance or {}
        self.temporal_reg_enhancer = None
        self.temporal_reg_point_cloud_range = self.temporal_reg_enhance_cfg.get("point_cloud_range", None)
        self.temporal_reg_occ_size = self.temporal_reg_enhance_cfg.get("occ_size", None)
        #若开启则构建增强器
        if self.temporal_reg_enhance_cfg.get("enable", False):
            self.temporal_reg_enhancer = TemporalTPVRegEnhancer(
                enable=True,
                use_flow=self.temporal_reg_enhance_cfg.get("use_flow", True),
                use_history=self.temporal_reg_enhance_cfg.get("use_history", True),
                alpha=self.temporal_reg_enhance_cfg.get("alpha", 1.0),
                alpha_init=self.temporal_reg_enhance_cfg.get("alpha_init", None),
                use_alpha_sigmoid=self.temporal_reg_enhance_cfg.get("use_alpha_sigmoid", False),
                debug_shapes=self.temporal_reg_enhance_cfg.get("debug_shapes", False),
                debug_interval=self.temporal_reg_enhance_cfg.get("debug_interval", 200),
            )
        #是否启用历史offset loss
        self.use_history_offset_loss = bool(use_history_offset_loss)
        self.history_offset_loss_weight = float(history_offset_loss_weight)
        self._voxel_grid_cache = {} #缓存voxel center坐标网络

    #基础图象编码函数
    def image_encoder(self, img):
        imgs = img
        B, N, C, imH, imW = imgs.shape   
        imgs = imgs.view(B * N, C, imH, imW)    #把多相机维度摊平

        x = self.img_backbone(imgs)

        if self.img_neck is not None:
            x = self.img_neck(x)
            if type(x) in [list, tuple]:    #若neck返回的是list/tuple，只取第一层
                x = x[0]
        
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W) #reshape回多相机格式
        
        return x

    def _ensure_temporal_reg_2d_modules(self, in_channels, device):
        if not self.enable_temporal_reg_2d_fusion:
            return

        out_channels = getattr(self.depth_net, 'numC_Trans', None)
        if out_channels is None:
            return

        conf_inputs = int(self.temporal_reg_2d_use_depth_mask) + int(self.temporal_reg_2d_use_motion_mask)
        if (
            self.temporal_reg_2d_fuser is None
            or self.temporal_reg_2d_in_channels != in_channels
            or self.temporal_reg_2d_conf_inputs != conf_inputs
        ):
            fusion_hidden = self.temporal_reg_2d_cfg.get("fusion_hidden_channels", None)
            conf_hidden = self.temporal_reg_2d_cfg.get("conf_hidden_channels", 16)
            self.temporal_reg_2d_fuser = Temporal2DConvFusion(
                in_channels=in_channels,
                out_channels=out_channels,
                hidden_channels=fusion_hidden,
            )
            if conf_inputs > 0:
                self.temporal_reg_conf_net = ConfidenceMapEstimator(
                    hidden_channels=conf_hidden,
                    use_depth_mask=self.temporal_reg_2d_use_depth_mask,
                    use_motion_mask=self.temporal_reg_2d_use_motion_mask,
                )
            else:
                self.temporal_reg_conf_net = None
            self.temporal_reg_2d_in_channels = in_channels
            self.temporal_reg_2d_conf_inputs = conf_inputs

        self.temporal_reg_2d_fuser = self.temporal_reg_2d_fuser.to(device=device)
        if self.temporal_reg_conf_net is not None:
            self.temporal_reg_conf_net = self.temporal_reg_conf_net.to(device=device)

    def _resize_temporal_flow(self, flow_tensor, target_hw, flow_meta=None):
        if flow_tensor is None:
            return None

        flow = flow_tensor
        if flow.dim() == 4:
            flow = flow.unsqueeze(1)
        elif flow.dim() == 6:
            flow = flow[:, :, 0]
        elif flow.dim() != 5:
            return None

        if flow.shape[1] <= 0:
            return None

        flow = flow[:, :1].contiguous()
        src_h = flow_meta.get('Himg', flow.shape[-2]) if flow_meta else flow.shape[-2]
        src_w = flow_meta.get('Wimg', flow.shape[-1]) if flow_meta else flow.shape[-1]
        dst_h, dst_w = target_hw

        if (src_h, src_w) == (dst_h, dst_w):
            return flow

        flow = flow.view(flow.shape[0], 2, src_h, src_w)
        flow = F.interpolate(flow, size=(dst_h, dst_w), mode='bilinear', align_corners=True)
        flow[:, 0] *= float(dst_w) / float(src_w)
        flow[:, 1] *= float(dst_h) / float(src_h)
        return flow.unsqueeze(1)

    def _depth_prob_to_map(self, depth_prob, num_cams):
        if depth_prob is None:
            return None

        if depth_prob.dim() == 4:
            b_times_n, num_bins, height, width = depth_prob.shape
            if num_cams <= 0 or b_times_n % num_cams != 0:
                return None
            batch_size = b_times_n // num_cams
            depth_prob = depth_prob.view(batch_size, num_cams, num_bins, height, width)
        elif depth_prob.dim() != 5:
            return None

        dbound = None
        if getattr(self.depth_net, 'grid_config', None) is not None:
            dbound = self.depth_net.grid_config.get('dbound', None)
        if dbound is None and hasattr(self, 'img_view_transformer'):
            dbound = self.img_view_transformer.grid_config.get('dbound', None)
        if dbound is None:
            return None

        depth_bins = torch.arange(
            dbound[0],
            dbound[1],
            dbound[2],
            device=depth_prob.device,
            dtype=depth_prob.dtype,
        )
        depth_bins = depth_bins[:depth_prob.shape[2]].view(1, 1, -1, 1, 1)
        depth_map = (depth_prob * depth_bins).sum(dim=2, keepdim=True)
        return depth_map

    def _build_temporal_confidence_masks(self, depth_prob, flow_single, num_cams):
        if not self.temporal_reg_2d_use_depth_mask and not self.temporal_reg_2d_use_motion_mask:
            return None, None

        depth_map = self._depth_prob_to_map(depth_prob, num_cams)
        if depth_map is None:
            return None, None

        depth_mask = None
        motion_mask = None
        if flow_single is None:
            if self.temporal_reg_2d_use_depth_mask:
                depth_mask = depth_map.new_ones(depth_map.shape)
            if self.temporal_reg_2d_use_motion_mask:
                motion_mask = depth_map.new_ones(depth_map.shape)
            return depth_mask, motion_mask

        flow_cam = flow_single.expand(-1, num_cams, -1, -1, -1).contiguous()
        bsz, _, _, height, width = flow_cam.shape

        if self.temporal_reg_2d_use_depth_mask:
            # The current pipeline does not expose history depth, so the first version
            # uses flow-warped current depth as a conservative geometry-consistency proxy.
            warped_depth_proxy = flow_warp(
                depth_map.view(bsz * num_cams, 1, height, width),
                flow_cam.view(bsz * num_cams, 2, height, width),
            ).view(bsz, num_cams, 1, height, width)

            depth_rel = (depth_map - warped_depth_proxy).abs() / depth_map.clamp_min(1e-3)
            depth_mask = torch.exp(-depth_rel / max(self.temporal_reg_2d_depth_temp, 1e-3)).clamp(0.0, 1.0)

        if self.temporal_reg_2d_use_motion_mask:
            flow_mag = torch.sqrt((flow_cam ** 2).sum(dim=2, keepdim=True) + 1e-6)
            flow_mag = flow_mag / (flow_mag.detach().mean(dim=(-2, -1), keepdim=True) + 1e-6)
            motion_mask = torch.exp(-flow_mag / max(self.temporal_reg_2d_motion_temp, 1e-3)).clamp(0.0, 1.0)
        return depth_mask, motion_mask

    def lift_auxiliary_feature_with_current_geometry(self, feat_2d, depth, cam_params):
        if feat_2d is None or depth is None or not hasattr(self, 'img_view_transformer'):
            return None
        return self.img_view_transformer(feat_2d.contiguous(), depth, cam_params)

    def _normalize_confidence_volume(self, conf_volume):
        if conf_volume is None:
            return None

        conf_volume = conf_volume.clamp_min(0.0)
        temp = max(self.temporal_reg_2d_conf_volume_temp, 1e-3)

        # LSS lifting sums per-ray contributions inside a voxel. Compress it back to
        # a bounded reliability weight so V_con behaves like a gate rather than a feature.
        if self.temporal_reg_2d_conf_volume_mode == "ratio":
            return conf_volume / (conf_volume + temp)
        if self.temporal_reg_2d_conf_volume_mode == "clamp":
            return conf_volume.clamp(0.0, 1.0)
        return 1.0 - torch.exp(-conf_volume / temp)

    def _maybe_log_temporal_reg_2d(
        self,
        cur_feat,
        aligned_hist_feat,
        fused_feat,
        conf_2d,
        v_curr,
        v_fu,
        v_con,
        v_reg,
    ):
        if not self.temporal_reg_2d_debug:
            return
        if self.temporal_reg_2d_debug_interval <= 0:
            return

        self._temporal_reg_2d_step += 1
        if self._temporal_reg_2d_step % self.temporal_reg_2d_debug_interval != 0:
            return

        conf_detached = conf_2d.detach()
        v_con_detached = v_con.detach()
        delta = (v_reg - v_curr).detach()
        print(
            "[TemporalReg2D] "
            f"F_t={tuple(cur_feat.shape)} F_tm1_aligned={tuple(aligned_hist_feat.shape)} "
            f"F_fu={tuple(fused_feat.shape)} C_2D={tuple(conf_2d.shape)} "
            f"C_2D_range=({conf_detached.min().item():.4f}, {conf_detached.max().item():.4f})"
        )
        print(
            "[TemporalReg2D] "
            f"V_curr={tuple(v_curr.shape)} V_fu={tuple(v_fu.shape)} V_con={tuple(v_con.shape)} "
            f"V_reg={tuple(v_reg.shape)} V_con[min/max/mean]="
            f"({v_con_detached.min().item():.4f}, {v_con_detached.max().item():.4f}, {v_con_detached.mean().item():.4f}) "
            f"delta_mean_abs={delta.abs().mean().item():.4f}"
        )

    def _build_temporal_regression_volume(
        self,
        cur_2d_feat,
        depth,
        v_curr,
        img_inputs,
        history_img_inputs,
        flow_tensor=None,
        flow_meta=None,
    ):
        if not self.enable_temporal_reg_2d_fusion:
            return None
        if cur_2d_feat is None or depth is None or v_curr is None:
            return None
        if history_img_inputs is None:
            return None

        hist_inputs = self._select_history_inputs(
            history_img_inputs,
            img_inputs,
            index=self.temporal_reg_2d_history_index,
        )
        if hist_inputs is None or not torch.is_tensor(hist_inputs[0]):
            return None

        flow_hist = self._resize_temporal_flow(
            flow_tensor,
            target_hw=cur_2d_feat.shape[-2:],
            flow_meta=flow_meta,
        )
        if flow_hist is None:
            return None

        self._ensure_temporal_reg_2d_modules(cur_2d_feat.shape[2], cur_2d_feat.device)
        if self.temporal_reg_2d_fuser is None:
            return None

        hist_2d_feat = self.image_encoder(hist_inputs[0]).to(
            device=cur_2d_feat.device,
            dtype=cur_2d_feat.dtype,
        )
        aligned_hist_feat = warp_features(hist_2d_feat.unsqueeze(1), flow_hist).squeeze(1)
        fused_2d_feat = self.temporal_reg_2d_fuser(cur_2d_feat, aligned_hist_feat)

        depth_mask, motion_mask = self._build_temporal_confidence_masks(
            depth_prob=depth,
            flow_single=flow_hist[:, 0:1],
            num_cams=cur_2d_feat.shape[1],
        )
        if self.temporal_reg_2d_use_depth_mask and depth_mask is None:
            return None
        if self.temporal_reg_2d_use_motion_mask and motion_mask is None:
            return None

        if self.temporal_reg_conf_net is None:
            conf_2d = cur_2d_feat.new_ones(
                cur_2d_feat.shape[0], cur_2d_feat.shape[1], 1, cur_2d_feat.shape[-2], cur_2d_feat.shape[-1]
            )
        else:
            conf_2d = self.temporal_reg_conf_net(depth_mask=depth_mask, motion_mask=motion_mask)
        v_fu = self.lift_auxiliary_feature_with_current_geometry(
            fused_2d_feat,
            depth,
            img_inputs[1:7],
        )
        v_con = self.lift_auxiliary_feature_with_current_geometry(
            conf_2d,
            depth,
            img_inputs[1:7],
        )
        if v_fu is None or v_con is None:
            return None
        v_con = self._normalize_confidence_volume(v_con)

        v_reg = v_curr + v_con * v_fu
        self._maybe_log_temporal_reg_2d(
            cur_feat=cur_2d_feat,
            aligned_hist_feat=aligned_hist_feat,
            fused_feat=fused_2d_feat,
            conf_2d=conf_2d,
            v_curr=v_curr,
            v_fu=v_fu,
            v_con=v_con,
            v_reg=v_reg,
        )
        return v_reg
    
    #对VoxFormer_head的同一封装
    def _run_voxformer_head(self, context, depth, proposal, img_inputs, img_metas, lss_volume):
        B = context.shape[0]
        if B > 1:
            x_list = []
            camera_paras = img_inputs[1:7]
            for i in range(B):
                camera_paras_batch = [camera_paras[j][i:i + 1] for j in range(6)]
                lss_volume_batch = lss_volume[i:i + 1] if lss_volume is not None else None
                x = self.VoxFormer_head(
                    [context[i:i + 1]],
                    proposal[i:i + 1],
                    cam_params=camera_paras_batch,
                    lss_volume=lss_volume_batch,
                    img_metas=img_metas,
                    mlvl_dpt_dists=[depth[i:i + 1].unsqueeze(1)]
                )
                x_list.append(x)
            return torch.cat(x_list, dim=0)

        return self.VoxFormer_head(
            [context],
            proposal,
            cam_params=img_inputs[1:7],
            lss_volume=lss_volume,
            img_metas=img_metas,
            mlvl_dpt_dists=[depth.unsqueeze(1)]
        )

    #若没有外部提供光源，则在线通过GMFlow计算历史帧->当前帧的光流
    @torch.no_grad()
    def compute_flow_online(self, hist_imgs, cur_imgs):
        """Compute optical flow (history -> current) using GMFlow if available.
        hist_imgs: [B, T, C, H, W] or [B, T, N, C, H, W] normalized to ImageNet
        cur_imgs:  [B, C, H, W] normalized to ImageNet
        Returns: flow tensor [B, T, 2, H, W] or None
        """
        if self.gmflow_model is None:
            return None
        if hist_imgs is None or hist_imgs.numel() == 0:
            return None
        self.gmflow_model.eval()
        profile_start = None
        if self.temporal_profile_efficiency:
            if torch.cuda.is_available() and hist_imgs.is_cuda:
                torch.cuda.synchronize(hist_imgs.device)
            profile_start = time.perf_counter()

        # support both B x T x C x H x W and B x T x N x C x H x W
        hist_limit = self.fgfa_num_history if self.fgfa_num_history is not None else hist_imgs.shape[1]
        if hist_imgs.dim() == 6 and hist_imgs.shape[2] > 1 and (hist_limit is None or hist_limit > 0):
            # ensure time dimension is axis=1, camera axis=2
            # if accidentally transposed (B x N x T x C x H x W), swap
            if hist_imgs.shape[1] != hist_limit and hist_imgs.shape[1] == hist_imgs.shape[2]:
                hist_imgs = hist_imgs.transpose(1, 2)
        if hist_imgs.dim() == 6:
            B, T, N, C, H, W = hist_imgs.shape
            hist_imgs = hist_imgs[:, :, 0]  # default to cam0
        else:
            B, T, C, H, W = hist_imgs.shape

        if cur_imgs.dim() == 5:
            cur_imgs = cur_imgs[:, 0]  # use first camera by default

        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=hist_imgs.device).view(1, 1, C, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32, device=hist_imgs.device).view(1, 1, C, 1, 1)

        hist_raw = ((hist_imgs * std + mean) * 255.0).to(dtype=torch.float32).contiguous()
        cur_raw = ((cur_imgs.unsqueeze(1) * std + mean) * 255.0).to(dtype=torch.float32).contiguous()  # [B,1,C,H,W]

        hist_flat = hist_raw.view(B * T, C, H, W)
        cur_flat = cur_raw.expand(-1, T, -1, -1, -1).contiguous().view(B * T, C, H, W)

        padder = InputPadder(cur_flat.shape, padding_factor=self.gmflow_padding)
        cur_pad, hist_pad = padder.pad(cur_flat, hist_flat)
        cur_pad = cur_pad.contiguous()
        hist_pad = hist_pad.contiguous()

        outputs = self.gmflow_model(
            hist_pad,
            cur_pad,
            attn_splits_list=self.gmflow_attn_splits,
            corr_radius_list=self.gmflow_corr_radius,
            prop_radius_list=self.gmflow_prop_radius,
            pred_bidir_flow=False,
        )
        flow = outputs['flow_preds'][-1]  # [B*T,2,H,W]
        flow = padder.unpad(flow)
        flow = flow.view(B, T, 2, H, W)
        if profile_start is not None:
            if torch.cuda.is_available() and flow.is_cuda:
                torch.cuda.synchronize(flow.device)
            self._temporal_diagnostics['gmflow_seconds'] = (
                self._temporal_diagnostics.get('gmflow_seconds', 0.0)
                + time.perf_counter() - profile_start
            )
        return flow

    @torch.no_grad()
    def _compute_reverse_flow_online(self, hist_imgs, cur_imgs):
        """Compute current-to-history flow for every causal history frame."""
        if self.gmflow_model is None or hist_imgs is None or hist_imgs.numel() == 0:
            return None
        profile_start = None
        if self.temporal_profile_efficiency:
            if torch.cuda.is_available() and hist_imgs.is_cuda:
                torch.cuda.synchronize(hist_imgs.device)
            profile_start = time.perf_counter()
        if hist_imgs.dim() == 6:
            hist_imgs = hist_imgs[:, :, 0]
        if cur_imgs.dim() == 5:
            cur_imgs = cur_imgs[:, 0]
        batch, time, channels, height, width = hist_imgs.shape
        mean = torch.tensor(
            [0.485, 0.456, 0.406], device=hist_imgs.device, dtype=torch.float32
        ).view(1, 1, channels, 1, 1)
        std = torch.tensor(
            [0.229, 0.224, 0.225], device=hist_imgs.device, dtype=torch.float32
        ).view(1, 1, channels, 1, 1)
        history_raw = ((hist_imgs * std + mean) * 255.0).float()
        current_raw = ((cur_imgs.unsqueeze(1) * std + mean) * 255.0).float()
        source = current_raw.expand(-1, time, -1, -1, -1).reshape(
            batch * time, channels, height, width
        )
        target = history_raw.reshape(batch * time, channels, height, width)
        padder = InputPadder(source.shape, padding_factor=self.gmflow_padding)
        source_pad, target_pad = padder.pad(source.contiguous(), target.contiguous())
        self.gmflow_model.eval()
        outputs = self.gmflow_model(
            source_pad,
            target_pad,
            attn_splits_list=self.gmflow_attn_splits,
            corr_radius_list=self.gmflow_corr_radius,
            prop_radius_list=self.gmflow_prop_radius,
            pred_bidir_flow=False,
        )
        flow = padder.unpad(outputs['flow_preds'][-1])
        flow = flow.reshape(batch, time, 2, height, width)
        if profile_start is not None:
            if torch.cuda.is_available() and flow.is_cuda:
                torch.cuda.synchronize(flow.device)
            self._temporal_diagnostics['gmflow_seconds'] = (
                self._temporal_diagnostics.get('gmflow_seconds', 0.0)
                + time.perf_counter() - profile_start
            )
        return flow

    def _normalize_unified_history(self, history_img_inputs, current_imgs):
        if history_img_inputs is None or not history_img_inputs:
            return None, None
        history_imgs = history_img_inputs[0]
        if not torch.is_tensor(history_imgs):
            return None, None
        if history_imgs.dim() == 5:
            history_imgs = history_imgs.unsqueeze(2)
        if history_imgs.dim() != 6:
            return None, None
        if (
            history_imgs.shape[1] == current_imgs.shape[1]
            and history_imgs.shape[2] != current_imgs.shape[1]
        ):
            history_img_inputs = [
                value.transpose(1, 2)
                if torch.is_tensor(value) and value.dim() >= 3
                else value
                for value in history_img_inputs
            ]
            history_imgs = history_img_inputs[0]
        time = min(history_imgs.shape[1], self.temporal_num_history)
        if time <= 0:
            return None, None
        return history_imgs[:, :time], history_img_inputs

    def _encode_unified_history_neck(self, history_imgs):
        batch, time, cams, channels, height, width = history_imgs.shape
        encoded = self.image_encoder(
            history_imgs.reshape(batch * time, cams, channels, height, width)
        )
        return encoded.reshape(
            batch, time, cams, encoded.shape[2], encoded.shape[3], encoded.shape[4]
        )

    def _apply_unified_temporal_2d(
        self,
        current_context_feature,
        current_depth_feature,
        current_imgs,
        history_img_inputs,
        img_inputs=None,
        img_metas=None,
        history_stereo_depth=None,
        history_poses=None,
        img_flow=None,
        img_flow_backward=None,
        img_flow_valid=None,
        img_flow_backward_valid=None,
    ):
        if not self.temporal_fusion_enabled or self.temporal_mode not in ('2d', 'hybrid'):
            return current_context_feature, current_depth_feature
        history_imgs, normalized_inputs = self._normalize_unified_history(
            history_img_inputs, current_imgs
        )
        if history_imgs is None:
            return current_context_feature, current_depth_feature

        batch, time, cams, _, image_h, image_w = history_imgs.shape
        history_feature = self._encode_unified_history_neck(history_imgs).to(
            device=current_context_feature.device,
            dtype=current_context_feature.dtype,
        )
        self._temporal_history_neck = history_feature
        feature_h, feature_w = current_context_feature.shape[-2:]

        aligned = history_feature
        valid = current_context_feature.new_ones(
            batch, time, cams, 1, feature_h, feature_w
        )
        forward_flow = None
        backward_flow = None
        use_flow_alignment = self.temporal_alignment in ('flow', 'flow_pose', 'hybrid')
        if use_flow_alignment:
            forward_flow = img_flow
            if forward_flow is not None and forward_flow.dim() == 4:
                forward_flow = forward_flow.unsqueeze(1)
            if forward_flow is not None:
                forward_flow = forward_flow[:, :time]
            if forward_flow is None:
                forward_flow = self.compute_flow_online(history_imgs, current_imgs)

            backward_flow = img_flow_backward
            if backward_flow is not None and backward_flow.dim() == 4:
                backward_flow = backward_flow.unsqueeze(1)
            if backward_flow is not None:
                backward_flow = backward_flow[:, :time]
            need_backward = self.temporal_bidirectional_flow or self.temporal_dynamic_mask
            if need_backward and backward_flow is None:
                backward_flow = self._compute_reverse_flow_online(
                    history_imgs, current_imgs
                )

            if forward_flow is None:
                if self.temporal_strict:
                    raise RuntimeError(
                        '2D temporal fusion requires offline flow or an initialized GMFlow model'
                    )
                return current_context_feature, current_depth_feature
            forward_feature = resize_flow(
                forward_flow.to(current_context_feature.device),
                (feature_h, feature_w),
            )
            backward_feature = None
            if backward_flow is not None:
                backward_feature = resize_flow(
                    backward_flow.to(current_context_feature.device),
                    (feature_h, feature_w),
                )
            # Exact backward warping uses current-to-history flow.  The
            # forward-only fallback is retained solely for the S2-style
            # unidirectional control.
            sampling_feature = (
                -backward_feature if backward_feature is not None else forward_feature
            )
            flat_history = history_feature.reshape(
                batch * time * cams,
                history_feature.shape[3],
                feature_h,
                feature_w,
            )
            flat_flow = sampling_feature.unsqueeze(2).expand(
                -1, -1, cams, -1, -1, -1
            ).reshape(batch * time * cams, 2, feature_h, feature_w)
            warped, in_bounds = flow_warp_with_validity(flat_history, flat_flow)
            aligned = warped.reshape(
                batch, time, cams, history_feature.shape[3], feature_h, feature_w
            )
            valid = in_bounds.reshape(batch, time, cams, 1, feature_h, feature_w)

            if backward_flow is not None:
                consistency = forward_backward_consistency_mask(
                    forward_feature, backward_feature,
                    alpha=float(self.temporal_fusion_cfg.get('flow_consistency_alpha', 0.01)),
                    beta=float(self.temporal_fusion_cfg.get('flow_consistency_beta', 0.5)),
                )
                valid = valid * consistency.unsqueeze(2)
            elif self.temporal_bidirectional_flow and self.temporal_strict:
                raise RuntimeError(
                    'bidirectional_flow=True but current-to-history flow is unavailable'
                )

            if (
                self.temporal_dynamic_mask
                and history_stereo_depth is not None
                and history_poses is not None
                and img_inputs is not None
            ):
                current_pose = self._current_pose_from_metadata(img_metas)
                if current_pose is not None:
                    rigid_flows = []
                    rigid_validity = []
                    rigid_time = min(
                        time,
                        history_stereo_depth.shape[1],
                        history_poses.shape[1],
                    )
                    for index in range(rigid_time):
                        history_frame_inputs = self._select_history_inputs(
                            normalized_inputs, img_inputs, index=index
                        )
                        history_cam2lidar = camera_to_lidar_from_img_inputs(
                            history_frame_inputs
                        )
                        current_cam2lidar = camera_to_lidar_from_img_inputs(
                            img_inputs
                        )
                        rigid_flow, rigid_valid = rigid_flow_from_depth(
                            history_stereo_depth[:, index].to(
                                device=current_context_feature.device,
                                dtype=torch.float32,
                            ),
                            history_frame_inputs[3][:, 0],
                            history_cam2lidar[:, 0],
                            history_frame_inputs[4][:, 0],
                            history_frame_inputs[5][:, 0],
                            img_inputs[3][:, 0],
                            current_cam2lidar[:, 0],
                            img_inputs[4][:, 0],
                            img_inputs[5][:, 0],
                            history_poses[:, index],
                            current_pose,
                        )
                        rigid_flows.append(rigid_flow)
                        rigid_validity.append(rigid_valid)
                    if rigid_flows:
                        rigid_flow = torch.stack(rigid_flows, dim=1)
                        rigid_valid = torch.stack(rigid_validity, dim=1)
                        optical_flow = forward_flow[:, :rigid_time].to(
                            rigid_flow.device, rigid_flow.dtype
                        )
                        residual = (optical_flow - rigid_flow).pow(2).sum(
                            dim=2, keepdim=True
                        ).sqrt()
                        rigid_magnitude = rigid_flow.pow(2).sum(
                            dim=2, keepdim=True
                        ).sqrt()
                        dynamic = residual > (
                            float(self.temporal_fusion_cfg.get('dynamic_abs_threshold', 2.0))
                            + float(self.temporal_fusion_cfg.get('dynamic_rel_threshold', 0.1))
                            * rigid_magnitude
                        )
                        reliable_static = (~dynamic) | (rigid_valid <= 0)
                        reliable_static = F.interpolate(
                            reliable_static.reshape(
                                batch * rigid_time, 1, image_h, image_w
                            ).float(),
                            size=(feature_h, feature_w),
                            mode='nearest',
                        )
                        static_current, _ = flow_warp_with_validity(
                            reliable_static,
                            sampling_feature[:, :rigid_time].reshape(
                                batch * rigid_time, 2, feature_h, feature_w
                            ),
                        )
                        static_current = static_current.reshape(
                            batch, rigid_time, 1, 1, feature_h, feature_w
                        )
                        valid[:, :rigid_time] = (
                            valid[:, :rigid_time] * static_current
                        )
                        self._temporal_diagnostics['dynamic_ratio'] = (
                            dynamic.float() * rigid_valid
                        ).sum() / rigid_valid.sum().clamp_min(1.0)

            if img_flow_valid is not None:
                supplied_valid = img_flow_valid
                if supplied_valid.dim() == 4:
                    supplied_valid = supplied_valid.unsqueeze(1)
                supplied_valid = F.interpolate(
                    supplied_valid[:, :time].reshape(-1, 1, image_h, image_w).float(),
                    size=(feature_h, feature_w),
                    mode='nearest',
                )
                supplied_valid, _ = flow_warp_with_validity(
                    supplied_valid,
                    sampling_feature.reshape(
                        batch * time, 2, feature_h, feature_w
                    ),
                )
                supplied_valid = supplied_valid.reshape(
                    batch, time, 1, 1, feature_h, feature_w
                )
                valid = valid * supplied_valid.to(valid.dtype)
            if img_flow_backward_valid is not None and backward_flow is not None:
                supplied_valid = img_flow_backward_valid
                if supplied_valid.dim() == 4:
                    supplied_valid = supplied_valid.unsqueeze(1)
                supplied_valid = F.interpolate(
                    supplied_valid[:, :time].reshape(-1, 1, image_h, image_w).float(),
                    size=(feature_h, feature_w),
                    mode='nearest',
                ).reshape(batch, time, 1, 1, feature_h, feature_w)
                valid = valid * supplied_valid.to(valid.dtype)

        fused, attention = self.temporal_fuser_2d(
            current_context_feature, aligned, valid
        )
        self._temporal_flow_valid_feature = valid
        self._temporal_diagnostics['attention_2d'] = attention
        self._temporal_diagnostics['valid_2d'] = valid
        if self.temporal_decouple_depth:
            return fused, current_depth_feature
        return fused, fused

    @staticmethod
    def _metadata_with_stereo_depth(img_metas, stereo_depth):
        if not isinstance(img_metas, dict):
            raise TypeError('temporal stereo lifting expects img_metas to be a dictionary')
        history_meta = dict(img_metas)
        history_meta['stereo_depth'] = stereo_depth
        return history_meta

    def _temporal_point_cloud_range(self, img_metas):
        if self.temporal_pc_range is not None:
            return self.temporal_pc_range
        if isinstance(img_metas, dict) and 'pc_range' in img_metas:
            value = img_metas['pc_range']
            if torch.is_tensor(value):
                value = value[0] if value.ndim > 1 else value
                return value.detach().cpu().tolist()
            if isinstance(value, np.ndarray):
                value = value[0] if value.ndim > 1 else value
                return value.tolist()
            return value
        if hasattr(self, 'img_view_transformer'):
            grid = getattr(self.img_view_transformer, 'grid_config', None)
            if grid is not None:
                return [
                    grid['xbound'][0], grid['ybound'][0], grid['zbound'][0],
                    grid['xbound'][1], grid['ybound'][1], grid['zbound'][1],
                ]
        return None

    @staticmethod
    def _current_pose_from_metadata(img_metas):
        if not isinstance(img_metas, dict):
            return None
        for key in ('T_w_t', 'lidar2global', 'ego2global'):
            if key in img_metas:
                return img_metas[key]
        return None

    def _apply_unified_temporal_3d(
        self,
        current_volume,
        current_visibility,
        current_depth,
        img_inputs,
        img_metas,
        history_img_inputs,
        history_stereo_depth,
        history_poses,
    ):
        fuse_3d = self.temporal_fusion_enabled and self.temporal_mode in ('3d', 'hybrid')
        compute_regions = bool(
            self.temporal_fusion_cfg.get('compute_region_metrics', False)
        ) and not self.training
        if not fuse_3d and not compute_regions:
            return current_volume
        if current_volume is None:
            return current_volume
        history_imgs, normalized_inputs = self._normalize_unified_history(
            history_img_inputs, img_inputs[0]
        )
        if history_imgs is None:
            return current_volume
        if history_stereo_depth is None or history_poses is None:
            if self.temporal_strict:
                raise RuntimeError(
                    '3D temporal fusion requires history_stereo_depth and complete history_poses'
                )
            return current_volume
        batch, time = history_imgs.shape[:2]
        time = min(time, history_stereo_depth.shape[1], history_poses.shape[1])
        if time <= 0:
            return current_volume
        if self._temporal_history_neck is None:
            self._temporal_history_neck = self._encode_unified_history_neck(
                history_imgs[:, :time]
            )
        history_neck = self._temporal_history_neck[:, :time]
        current_pose = self._current_pose_from_metadata(img_metas)
        point_cloud_range = self._temporal_point_cloud_range(img_metas)
        if current_pose is None or point_cloud_range is None:
            if self.temporal_strict:
                raise RuntimeError('3D temporal fusion requires current pose and point-cloud range')
            return current_volume

        aligned_volumes = []
        aligned_validity = []
        if current_visibility is None:
            current_visible = current_volume.detach().abs().sum(
                dim=1, keepdim=True
            ) > 1e-6
        else:
            current_visible = current_visibility.detach() > 0
        self._temporal_current_frustum = self._build_current_frustum_mask(
            current_volume, img_inputs, point_cloud_range
        )
        self._temporal_current_visibility = current_visible
        hidden_history_visible = []
        for index in range(time):
            history_frame_inputs = self._select_history_inputs(
                normalized_inputs, img_inputs, index=index
            )
            history_feature = history_neck[:, index].to(
                device=current_volume.device, dtype=current_volume.dtype
            )
            history_meta = self._metadata_with_stereo_depth(
                img_metas,
                history_stereo_depth[:, index].to(current_volume.device),
            )
            history_mlp = self.depth_net.get_mlp_input(*history_frame_inputs[1:7])
            history_context, history_depth = self.depth_net(
                [history_feature] + history_frame_inputs[1:7] + [history_mlp],
                history_meta,
            )
            history_volume = self.img_view_transformer(
                history_context, history_depth, history_frame_inputs[1:7]
            )
            history_visibility = self.proposal_layer(
                history_frame_inputs[1:7], history_meta
            )
            aligned, pose_valid = warp_volume_to_current(
                history_volume,
                current_pose,
                history_poses[:, index],
                point_cloud_range,
            )
            aligned_visibility, visibility_valid = warp_volume_to_current(
                history_visibility,
                current_pose,
                history_poses[:, index],
                point_cloud_range,
            )
            observed = aligned_visibility.detach() > 0
            raw_valid = pose_valid * visibility_valid * observed.to(pose_valid.dtype)

            if self._temporal_flow_valid_feature is not None:
                confidence_2d = self._temporal_flow_valid_feature[:, index]
                confidence_volume = self.img_view_transformer(
                    confidence_2d,
                    current_depth,
                    img_inputs[1:7],
                )
                confidence_volume = confidence_volume / (
                    confidence_volume + 1.0
                )
                raw_valid = raw_valid * confidence_volume.clamp(0.0, 1.0)

            hidden_history_visible.append(
                (raw_valid > 0) & (~current_visible)
            )
            visible_preference = torch.where(
                current_visible,
                raw_valid.new_full((), self.temporal_visible_history_weight),
                raw_valid.new_ones(()),
            )
            aligned_volumes.append(aligned)
            aligned_validity.append(raw_valid * visible_preference)

        histories = torch.stack(aligned_volumes, dim=1)
        validity = torch.stack(aligned_validity, dim=1)
        if fuse_3d:
            fused, attention = self.temporal_fuser_3d(
                current_volume, histories, validity
            )
        else:
            fused, attention = current_volume, None
        self._temporal_hidden_volume = torch.stack(
            hidden_history_visible, dim=1
        ).any(dim=1)
        self._temporal_current_volume = current_volume
        self._temporal_aligned_volumes = histories
        self._temporal_aligned_validity = validity
        self._temporal_diagnostics['attention_3d'] = attention
        self._temporal_diagnostics['valid_3d'] = validity
        return fused

    @staticmethod
    def _build_current_frustum_mask(volume, img_inputs, point_cloud_range):
        batch, _, size_x, size_y, size_z = volume.shape
        device = volume.device
        dtype = torch.float32
        x0, y0, z0, x1, y1, z1 = [float(v) for v in point_cloud_range]
        xs = x0 + (torch.arange(size_x, device=device, dtype=dtype) + 0.5) * (x1 - x0) / size_x
        ys = y0 + (torch.arange(size_y, device=device, dtype=dtype) + 0.5) * (y1 - y0) / size_y
        zs = z0 + (torch.arange(size_z, device=device, dtype=dtype) + 0.5) * (z1 - z0) / size_z
        xx, yy, zz = torch.meshgrid(xs, ys, zs)
        points = torch.stack((xx, yy, zz, torch.ones_like(xx)), dim=0).reshape(1, 4, -1)
        points = points.expand(batch, -1, -1)

        intrinsics = img_inputs[3].to(device=device, dtype=dtype)
        post_rots = img_inputs[4].to(device=device, dtype=dtype)
        post_trans = img_inputs[5].to(device=device, dtype=dtype)
        cam2lidars = camera_to_lidar_from_img_inputs(img_inputs).to(
            device=device, dtype=dtype
        )
        image_h, image_w = img_inputs[0].shape[-2:]
        visible = torch.zeros(batch, points.shape[-1], device=device, dtype=torch.bool)
        for camera in range(intrinsics.shape[1]):
            camera_points = torch.linalg.solve(cam2lidars[:, camera], points)
            xyz = camera_points[:, :3]
            pixels = torch.bmm(intrinsics[:, camera, :3, :3], xyz)
            depth = pixels[:, 2]
            pixels = pixels / depth.unsqueeze(1).clamp_min(1e-6)
            pixels = torch.bmm(post_rots[:, camera, :3, :3], pixels)
            pixels = pixels + post_trans[:, camera, :3].unsqueeze(-1)
            visible = visible | (
                (depth > 1e-3)
                & (pixels[:, 0] >= 0)
                & (pixels[:, 0] <= image_w - 1)
                & (pixels[:, 1] >= 0)
                & (pixels[:, 1] <= image_h - 1)
            )
        return visible.reshape(batch, 1, size_x, size_y, size_z)
    
    #主特征提取函数，从当前图象、历史图象、光流等输入中，构建当前帧的voxel feature
    def extract_img_feat(
        self,
        img_inputs,
        img_metas,
        img_flow=None,
        img_flow_backward=None,
        img_flow_valid=None,
        img_flow_backward_valid=None,
        history_img_inputs=None,
        history_stereo_depth=None,
        history_poses=None,
    ):
        #取当前图象
        imgs = img_inputs[0]
        self._temporal_history_neck = None
        self._temporal_flow_valid_feature = None
        self._temporal_hidden_volume = None
        self._temporal_current_volume = None
        self._temporal_aligned_volumes = None
        self._temporal_aligned_validity = None
        self._temporal_current_frustum = None
        self._temporal_current_visibility = None
        self._temporal_diagnostics = {}
        B, N, C, imH, imW = imgs.size()
        self._temporal_flow_bev = None
        imgs_flat = imgs.view(B * N, C, imH, imW)
        #当前图象通过backbone
        cur_backbone_feats = list(self.img_backbone(imgs_flat)) #当前帧backbone特征
        cur_backbone_feats_depth = list(cur_backbone_feats)  # 原始特征用于 depth 路径
        mlp_input = self.depth_net.get_mlp_input(*img_inputs[1:7])
        
        #初始化Flow-LSS相关临时变量
        flow_for_lss = None
        flow_for_lss_meta = None
        #判断FGFA实际位置
        requested_fgfa_position = getattr(self, 'use_fgfa_position', 'backbone')
        fgfa_position = requested_fgfa_position
        if not self.use_fgfa:
            fgfa_position = 'disabled'
        else:
            if fgfa_position not in ['backbone', 'neck']:
                fgfa_position = 'backbone'
            if fgfa_position == 'neck' and self.img_neck is None:
                fgfa_position = 'backbone'
            if not self._fgfa_position_logged:
                if fgfa_position != requested_fgfa_position:
                    print(f"[FGFA] fusion position fallback: requested={requested_fgfa_position}, resolved={fgfa_position}")
                else:
                    print(f"[FGFA] fusion position resolved: {fgfa_position}")
                self._fgfa_position_logged = True
        #定义内部辅助函数，确保FGFA聚合器存在并且通道数匹配
        def ensure_fgfa_module(channels):
            if not self.use_fgfa:
                return
            if channels is None:
                return
            if self.fgfa_channels is None:
                self.fgfa_channels = channels
            if self.fgfa_adaptive_aggregator is None:
                self.fgfa_adaptive_aggregator = AdaptiveFGFAAggregator(self.fgfa_channels)
            if not self._fgfa_channels_logged:
                print(f"[FGFA] input channels = {self.fgfa_channels} (position={fgfa_position})")
                self._fgfa_channels_logged = True
        #定义日志辅助函数
        def maybe_log_flow_stats(flow_tensor, source):
            if self._fgfa_flow_log_interval is None or self._fgfa_flow_log_interval <= 0:
                return
            self._fgfa_flow_step += 1
            if self._fgfa_flow_step % self._fgfa_flow_log_interval != 0:
                return
            if flow_tensor is None:
                print(f"[FGFA] flow stats: source={source} flow=None")
                return
            if not torch.is_tensor(flow_tensor) or flow_tensor.numel() == 0 or flow_tensor.dim() < 3:
                print(f"[FGFA] flow stats: source={source} flow_shape={tuple(flow_tensor.shape)}")
                return
            flow = flow_tensor.detach()
            mean = flow.mean().item()
            abs_mean = flow.abs().mean().item()
            mag_mean = flow.pow(2).sum(dim=-3).sqrt().mean().item()
            print(f"[FGFA] flow stats: source={source} mean={mean:.4f} abs_mean={abs_mean:.4f} "
                  f"mag_mean={mag_mean:.4f} shape={tuple(flow.shape)}")

        def maybe_log_fusion_diff(ref_feats, fused_feats, position, source):
            if self._fgfa_fusion_log_interval is None or self._fgfa_fusion_log_interval <= 0:
                return
            self._fgfa_fusion_step += 1
            if self._fgfa_fusion_step % self._fgfa_fusion_log_interval != 0:
                return
            if ref_feats is None or fused_feats is None:
                print(f"[FGFA] fusion diff ({position}): source={source} ref=None or fused=None")
                return
            if not torch.is_tensor(ref_feats) or not torch.is_tensor(fused_feats):
                print(f"[FGFA] fusion diff ({position}): source={source} ref_type={type(ref_feats)} fused_type={type(fused_feats)}")
                return
            if ref_feats.shape != fused_feats.shape:
                print(f"[FGFA] fusion diff ({position}): source={source} ref_shape={tuple(ref_feats.shape)} fused_shape={tuple(fused_feats.shape)}")
                return
            ref = ref_feats.detach()
            fused = fused_feats.detach()
            diff = fused - ref
            mean_abs = diff.abs().mean().item()
            ref_abs = ref.abs().mean().item()
            rel = mean_abs / (ref_abs + 1e-6)
            if diff.dim() == 5:
                mag_mean = diff.pow(2).sum(dim=2).sqrt().mean().item()
            elif diff.dim() == 4:
                mag_mean = diff.pow(2).sum(dim=1).sqrt().mean().item()
            else:
                mag_mean = diff.abs().mean().item()
            print(f"[FGFA] fusion diff ({position}): source={source} mean_abs={mean_abs:.4f} "
                  f"rel={rel:.4f} mag_mean={mag_mean:.4f} shape={tuple(fused.shape)}")
        #给Flow-LSS准备光流
        def prepare_flow_for_lss():
            if history_img_inputs is None or self.fgfa_num_history == 0:
                return None, None
            hist_imgs = history_img_inputs[0]
            if hist_imgs.dim() == 5:
                hist_imgs = hist_imgs.unsqueeze(2)
            if hist_imgs.dim() == 6:
                if hist_imgs.shape[1] == imgs.shape[1] and hist_imgs.shape[2] != imgs.shape[1]:
                    hist_imgs = hist_imgs.transpose(1, 2)
            B_hist, T_all, Nh, Ch, Himg, Wimg = hist_imgs.shape
            if self.fgfa_num_history is None:
                T_use = T_all
            elif self.fgfa_num_history > 0:
                T_use = min(T_all, self.fgfa_num_history)
            else:
                T_use = 0
            if T_use <= 0:
                return None, None
            hist_imgs = hist_imgs[:, :T_use]

            flow_to_use = None
            flow_source = "none"
            if img_flow is not None:
                flow_to_use = img_flow
                if flow_to_use.dim() == 4:
                    flow_to_use = flow_to_use.unsqueeze(0)
                if flow_to_use.shape[1] != T_use:
                    flow_to_use = flow_to_use[:, :T_use]
                flow_source = "img_flow"
            if flow_to_use is None:
                flow_to_use = self.compute_flow_online(hist_imgs, imgs)
                flow_source = "gmflow" if flow_to_use is not None else "none"

            flow_meta = dict(Himg=Himg, Wimg=Wimg, Nh=Nh, T_use=T_use, source=flow_source)
            return flow_to_use, flow_meta
        #把光流变成可以送入img_view_transformer的feature
        def build_flow_feat(flow_tensor, flow_meta, target_hw, num_cams):
            if flow_tensor is None or self.flow_feat_encoder is None:
                return None
            target_h, target_w = target_hw
            flow = flow_tensor
            if flow.dim() == 4:
                flow = flow.unsqueeze(1)
            elif flow.dim() == 5:
                use_time = True
                if flow_meta is not None:
                    t_use = flow_meta.get('T_use', None)
                    n_use = flow_meta.get('Nh', None)
                    if n_use is not None and flow.shape[1] == n_use:
                        use_time = False
                    elif t_use is not None and flow.shape[1] != t_use:
                        use_time = False
                if use_time:
                    flow = flow[:, -1]
                    flow = flow.unsqueeze(1)
            elif flow.dim() == 6:
                flow = flow[:, -1]
            else:
                return None
            if flow.dim() != 5:
                return None

            Bf, Nf, _, Hf, Wf = flow.shape
            if num_cams is not None and Nf != num_cams:
                if Nf == 1 and num_cams > 1:
                    flow = flow.repeat(1, num_cams, 1, 1, 1)
                    Nf = num_cams
                else:
                    flow = flow[:, :num_cams]
                    Nf = flow.shape[1]
            flow = flow.reshape(Bf * Nf, 2, Hf, Wf)
            if Hf != target_h or Wf != target_w:
                flow = F.interpolate(flow, size=(target_h, target_w), mode='bilinear', align_corners=True)
                flow[:, 0] *= float(target_w) / float(Wf)
                flow[:, 1] *= float(target_h) / float(Hf)
            flow_feat = self.flow_feat_encoder(flow)
            flow_feat = flow_feat.view(Bf, Nf, -1, target_h, target_w)
            return flow_feat

        def maybe_log_flow_lss(flow_bev, source):
            if self._flow_lss_logged:
                return
            if flow_bev is None:
                print(f"[FlowLSS] flow_bev: source={source} flow_bev=None")
                self._flow_lss_logged = True
                return
            feat = flow_bev.detach()
            mean = feat.mean().item()
            abs_mean = feat.abs().mean().item()
            if feat.dim() >= 2:
                mag_mean = feat.pow(2).sum(dim=1).sqrt().mean().item()
            else:
                mag_mean = feat.abs().mean().item()
            print(f"[FlowLSS] flow_bev stats: source={source} mean={mean:.4f} abs_mean={abs_mean:.4f} "
                  f"mag_mean={mag_mean:.4f} shape={tuple(feat.shape)}")
            self._flow_lss_logged = True
        #FGFA融合分支
        if fgfa_position == 'backbone':
            fgfa_level = None
            for lvl, feat in enumerate(cur_backbone_feats):
                if self.fgfa_channels is not None and feat.shape[1] == self.fgfa_channels:
                    fgfa_level = lvl
                    break
            if fgfa_level is None:
                fgfa_level = len(cur_backbone_feats) - 1

            cur_feat_fused = cur_backbone_feats[fgfa_level]
            _, C_fgfa, H_fgfa, W_fgfa = cur_feat_fused.shape
            cur_feat_fused = cur_feat_fused.view(B, N, C_fgfa, H_fgfa, W_fgfa)
            cur_feat_depth = cur_backbone_feats_depth[fgfa_level].view(B, N, C_fgfa, H_fgfa, W_fgfa)
            ensure_fgfa_module(C_fgfa)

            hist_feat = None
            flow = None
            warped_feats = None
            flow_source = "none"

            if history_img_inputs is not None and self.fgfa_num_history != 0:
                hist_imgs = history_img_inputs[0]  # expected: B x T x N x C x H x W (time-first)
                if hist_imgs.dim() == 5:
                    hist_imgs = hist_imgs.unsqueeze(2)  # assume single camera
                if hist_imgs.dim() == 6:
                    # fallback for legacy layout B x N x T x C x H x W
                    if hist_imgs.shape[1] == imgs.shape[1] and hist_imgs.shape[2] != imgs.shape[1]:
                        hist_imgs = hist_imgs.transpose(1, 2)
                B_hist, T_all, Nh, Ch, Himg, Wimg = hist_imgs.shape
                if self.fgfa_num_history is None:
                    T_use = T_all
                elif self.fgfa_num_history > 0:
                    T_use = min(T_all, self.fgfa_num_history)
                else:
                    T_use = 0
                if not self._fgfa_history_logged:
                    limit_desc = self.fgfa_num_history if self.fgfa_num_history is not None else "all"
                    print(f"[FGFA] history frames used = {T_use} (available={T_all}, limit={limit_desc})")
                    self._fgfa_history_logged = True
                if T_use > 0:
                    hist_imgs = hist_imgs[:, :T_use]

                    flow_to_use = None
                    if img_flow is not None:
                        flow_to_use = img_flow
                        if flow_to_use.dim() == 4:
                            flow_to_use = flow_to_use.unsqueeze(0)
                        if flow_to_use.shape[1] != T_use:
                            flow_to_use = flow_to_use[:, :T_use]
                        flow_source = "img_flow"
                    if flow_to_use is None:
                        flow_to_use = self.compute_flow_online(
                            hist_imgs,  # B x T x N x C x H x W
                            imgs,       # B x N x C x H x W
                        )
                        flow_source = "gmflow" if flow_to_use is not None else "none"
                    maybe_log_flow_stats(flow_to_use, flow_source)
                    if self.use_flow_lss and flow_to_use is not None and flow_for_lss is None:
                        flow_for_lss = flow_to_use
                        flow_for_lss_meta = dict(Himg=Himg, Wimg=Wimg, Nh=Nh, T_use=T_use)

                    if flow_to_use is not None:
                        hist_imgs_flat = hist_imgs.view(B_hist * T_use * Nh, Ch, Himg, Wimg)
                        hist_backbone_feats = list(self.img_backbone(hist_imgs_flat))
                        hist_feat = hist_backbone_feats[fgfa_level]
                        _, _, Hf, Wf = hist_feat.shape
                        hist_feat = hist_feat.view(B_hist, T_use, Nh, C_fgfa, Hf, Wf)
                        hist_feat = hist_feat.contiguous()

                        flow = flow_to_use  # B x T x 2 x Himg x Wimg
                        flow = flow.view(B_hist * T_use, 2, Himg, Wimg)
                        flow = F.interpolate(flow, size=(Hf, Wf), mode='bilinear', align_corners=True)
                        flow[:, 0] *= float(Wf) / float(Wimg)
                        flow[:, 1] *= float(Hf) / float(Himg)
                        flow = flow.view(B_hist, T_use, 2, Hf, Wf)
                        warped_feats = warp_features(hist_feat, flow)

            self.fgfa_adaptive_aggregator = self.fgfa_adaptive_aggregator.to(cur_feat_fused.device)
            if warped_feats is None:
                warped_feats = cur_feat_fused.unsqueeze(1)
            ref_feat_fused = cur_feat_fused
            cur_feat_fused = self.fgfa_adaptive_aggregator(cur_feat_fused, warped_feats)
            cur_feat_fused = cur_feat_fused.contiguous()
            maybe_log_fusion_diff(ref_feat_fused, cur_feat_fused, fgfa_position, flow_source)
            if not self.use_decoupled_fgfa:
                cur_feat_depth = cur_feat_fused

            N_ctx = cur_feat_fused.shape[1]

            cur_backbone_feats[fgfa_level] = cur_feat_fused.view(B * N_ctx, C_fgfa, H_fgfa, W_fgfa)
            neck_input_ctx = tuple(cur_backbone_feats)
            if self.img_neck is not None:
                x_ctx = self.img_neck(neck_input_ctx)
                if type(x_ctx) in [list, tuple]:
                    x_ctx = x_ctx[0]
            else:
                x_ctx = cur_backbone_feats[fgfa_level]
            _, output_dim, ouput_H, ouput_W = x_ctx.shape
            img_enc_feats_ctx = x_ctx.view(B, N_ctx, output_dim, ouput_H, ouput_W)

            if self.use_decoupled_fgfa:
                cur_backbone_feats_depth[fgfa_level] = cur_feat_depth.view(B * N_ctx, C_fgfa, H_fgfa, W_fgfa)
                neck_input_depth = tuple(cur_backbone_feats_depth)
                if self.img_neck is not None:
                    x_depth = self.img_neck(neck_input_depth)
                    if type(x_depth) in [list, tuple]:
                        x_depth = x_depth[0]
                else:
                    x_depth = cur_backbone_feats_depth[fgfa_level]
                _, output_dim_d, ouput_H_d, output_W_d = x_depth.shape
                img_enc_feats_depth = x_depth.view(B, N_ctx, output_dim_d, ouput_H_d, output_W_d)
            else:
                img_enc_feats_depth = img_enc_feats_ctx

        elif fgfa_position == 'neck':
            neck_input = tuple(cur_backbone_feats)
            if self.img_neck is not None:
                x_base = self.img_neck(neck_input)
                if type(x_base) in [list, tuple]:
                    x_base = x_base[0]
            else:
                x_base = cur_backbone_feats[-1]
            _, C_neck, H_neck, W_neck = x_base.shape
            cur_neck_feats = x_base.view(B, N, C_neck, H_neck, W_neck)
            cur_neck_depth = cur_neck_feats
            ensure_fgfa_module(C_neck)
            cur_neck_fused = cur_neck_feats

            hist_neck = None
            flow = None
            warped_feats = None
            flow_source = "none"

            if history_img_inputs is not None and self.fgfa_num_history != 0:
                hist_imgs = history_img_inputs[0]  # expected: B x T x N x C x H x W
                if hist_imgs.dim() == 5:
                    hist_imgs = hist_imgs.unsqueeze(2)
                if hist_imgs.dim() == 6:
                    if hist_imgs.shape[1] == imgs.shape[1] and hist_imgs.shape[2] != imgs.shape[1]:
                        hist_imgs = hist_imgs.transpose(1, 2)
                B_hist, T_all, Nh, Ch, Himg, Wimg = hist_imgs.shape
                if self.fgfa_num_history is None:
                    T_use = T_all
                elif self.fgfa_num_history > 0:
                    T_use = min(T_all, self.fgfa_num_history)
                else:
                    T_use = 0
                if not self._fgfa_history_logged:
                    limit_desc = self.fgfa_num_history if self.fgfa_num_history is not None else "all"
                    print(f"[FGFA] history frames used = {T_use} (available={T_all}, limit={limit_desc})")
                    self._fgfa_history_logged = True
                if T_use > 0:
                    hist_imgs = hist_imgs[:, :T_use]

                    flow_to_use = None
                    if img_flow is not None:
                        flow_to_use = img_flow
                        if flow_to_use.dim() == 4:
                            flow_to_use = flow_to_use.unsqueeze(0)
                        if flow_to_use.shape[1] != T_use:
                            flow_to_use = flow_to_use[:, :T_use]
                        flow_source = "img_flow"
                    if flow_to_use is None:
                        flow_to_use = self.compute_flow_online(
                            hist_imgs,  # B x T x N x C x H x W
                            imgs,       # B x N x C x H x W
                        )
                        flow_source = "gmflow" if flow_to_use is not None else "none"
                    maybe_log_flow_stats(flow_to_use, flow_source)
                    if self.use_flow_lss and flow_to_use is not None and flow_for_lss is None:
                        flow_for_lss = flow_to_use
                        flow_for_lss_meta = dict(Himg=Himg, Wimg=Wimg, Nh=Nh, T_use=T_use)

                    if flow_to_use is not None:
                        hist_imgs_flat = hist_imgs.view(B_hist * T_use * Nh, Ch, Himg, Wimg)
                        hist_backbone_feats = list(self.img_backbone(hist_imgs_flat))
                        if self.img_neck is not None:
                            hist_neck = self.img_neck(tuple(hist_backbone_feats))
                            if type(hist_neck) in [list, tuple]:
                                hist_neck = hist_neck[0]
                        else:
                            hist_neck = hist_backbone_feats[-1]
                        _, C_hist_neck, Hf, Wf = hist_neck.shape
                        hist_neck = hist_neck.view(B_hist, T_use, Nh, C_hist_neck, Hf, Wf)

                        flow = flow_to_use.view(B_hist * T_use, 2, Himg, Wimg)
                        flow = F.interpolate(flow, size=(Hf, Wf), mode='bilinear', align_corners=True)
                        flow[:, 0] *= float(Wf) / float(Wimg)
                        flow[:, 1] *= float(Hf) / float(Himg)
                        flow = flow.view(B_hist, T_use, 2, Hf, Wf)
                        warped_feats = warp_features(hist_neck, flow)

            self.fgfa_adaptive_aggregator = self.fgfa_adaptive_aggregator.to(cur_neck_fused.device)
            if warped_feats is None:
                warped_feats = cur_neck_fused.unsqueeze(1)
            ref_neck_fused = cur_neck_fused
            cur_neck_fused = self.fgfa_adaptive_aggregator(cur_neck_fused, warped_feats)
            maybe_log_fusion_diff(ref_neck_fused, cur_neck_fused, fgfa_position, flow_source)
            if not self.use_decoupled_fgfa:
                cur_neck_depth = cur_neck_fused

            N_ctx = cur_neck_fused.shape[1]
            img_enc_feats_ctx = cur_neck_fused
            img_enc_feats_depth = cur_neck_depth if self.use_decoupled_fgfa else cur_neck_fused
        elif fgfa_position == 'disabled':
            neck_input = tuple(cur_backbone_feats)
            if self.img_neck is not None:
                x_base = self.img_neck(neck_input)
                if type(x_base) in [list, tuple]:
                    x_base = x_base[0]
            else:
                x_base = cur_backbone_feats[-1]
            _, C_base, H_base, W_base = x_base.shape
            img_enc_feats_ctx = x_base.view(B, N, C_base, H_base, W_base)
            img_enc_feats_depth = img_enc_feats_ctx
        else:
            raise ValueError(f"Unsupported FGFA position: {fgfa_position}")

        img_enc_feats_ctx, img_enc_feats_depth = self._apply_unified_temporal_2d(
            current_context_feature=img_enc_feats_ctx,
            current_depth_feature=img_enc_feats_depth,
            current_imgs=imgs,
            history_img_inputs=history_img_inputs,
            img_inputs=img_inputs,
            img_metas=img_metas,
            history_stereo_depth=history_stereo_depth,
            history_poses=history_poses,
            img_flow=img_flow,
            img_flow_backward=img_flow_backward,
            img_flow_valid=img_flow_valid,
            img_flow_backward_valid=img_flow_backward_valid,
        )

        #根据当前图象编码特征和相机参数，预测context和depth
        use_separate_depth_features = (
            (self.use_decoupled_fgfa and self.use_fgfa)
            or (
                self.temporal_fusion_enabled
                and self.temporal_mode in ('2d', 'hybrid')
                and self.temporal_decouple_depth
                and history_img_inputs is not None
            )
        )
        if use_separate_depth_features:
            context, _ = self.depth_net(
                [img_enc_feats_ctx] + img_inputs[1:7] + [mlp_input], img_metas
            )
            _, depth = self.depth_net(
                [img_enc_feats_depth] + img_inputs[1:7] + [mlp_input], img_metas
            )
        else:
            context, depth = self.depth_net(
                [img_enc_feats_ctx] + img_inputs[1:7] + [mlp_input], img_metas
            )
        #1, 1, 128, 48, 160 生成coarse_queries
        if hasattr(self, 'img_view_transformer'):
            coarse_queries = self.img_view_transformer(context, depth, img_inputs[1:7]) # V_QA  把context/depth/相机参数变成3D/BEV空间的coarse query
        else:
            coarse_queries = None
        #把cls/reg coarse query解耦
        cls_coarse_queries = coarse_queries
        reg_coarse_queries = coarse_queries
        reg_branch_has_fused_bev = False
        temporal_reg_volume = None

        if self.enable_temporal_reg_2d_fusion and coarse_queries is not None:
            if flow_for_lss is None:
                flow_for_lss, flow_for_lss_meta = prepare_flow_for_lss()
            temporal_reg_volume = self._build_temporal_regression_volume(
                cur_2d_feat=img_enc_feats_ctx,
                depth=depth,
                v_curr=coarse_queries,
                img_inputs=img_inputs,
                history_img_inputs=history_img_inputs,
                flow_tensor=flow_for_lss,
                flow_meta=flow_for_lss_meta,
            )
            if temporal_reg_volume is None and self.temporal_reg_2d_strict:
                raise RuntimeError(
                    "temporal_reg_2d_fusion strict mode requires the new V_reg path to succeed, "
                    "but V_reg could not be built. Check history_img_inputs and flow availability."
                )
            if temporal_reg_volume is not None:
                reg_coarse_queries = temporal_reg_volume
                reg_branch_has_fused_bev = True

        if self.use_flow_lss and hasattr(self, 'img_view_transformer'):
            if flow_for_lss is None:    #准备flow
                flow_for_lss, flow_for_lss_meta = prepare_flow_for_lss()
            flow_feat = build_flow_feat(flow_for_lss, flow_for_lss_meta, context.shape[-2:], context.shape[1])  #把flow编码成feature
            if flow_feat is not None:
                flow_bev = self.img_view_transformer(flow_feat, depth, img_inputs[1:7]) #把flow feature也投到BEV
                flow_source = flow_for_lss_meta.get('source') if flow_for_lss_meta else "unknown"
                maybe_log_flow_lss(flow_bev, flow_source)
                self._temporal_flow_bev = flow_bev  #保存flow_bev
                #若要fuse，就融合到regresseion分支中的coarse query
                if self.flow_lss_fuse and (
                    temporal_reg_volume is None or self.temporal_reg_2d_keep_flow_lss_fuse
                ):
                    if reg_coarse_queries is None:
                        reg_coarse_queries = flow_bev
                    else:
                        if self.flow_bev_fuser is None:
                            reg_coarse_queries = flow_bev
                        else:
                            reg_coarse_queries = self.flow_bev_fuser(reg_coarse_queries, flow_bev)  #在BEV层面上融合当前图象特征和光流特征
                    reg_branch_has_fused_bev = True

        if not self.flow_lss_reg_only and temporal_reg_volume is None:  # temporal regression keeps classification unchanged
            cls_coarse_queries = reg_coarse_queries

        proposal = self.proposal_layer(img_inputs[1:7], img_metas)  #生成proposal/query引导VoxFormer_head
        unified_temporal_volume = self._apply_unified_temporal_3d(
            current_volume=coarse_queries,
            current_visibility=proposal,
            current_depth=depth,
            img_inputs=img_inputs,
            img_metas=img_metas,
            history_img_inputs=history_img_inputs,
            history_stereo_depth=history_stereo_depth,
            history_poses=history_poses,
        )
        unified_reg_fused = False
        if unified_temporal_volume is not coarse_queries:
            if self.temporal_injection in ('classification', 'both'):
                cls_coarse_queries = unified_temporal_volume
            if self.temporal_injection in ('regression', 'both'):
                reg_coarse_queries = unified_temporal_volume
                unified_reg_fused = self.temporal_injection == 'regression'

        #运行分类分支的VoxFormer_head生成voxel feature
        x_cls = self._run_voxformer_head(
            context, depth, proposal, img_inputs, img_metas, cls_coarse_queries
        )

        x_reg = None
        if (
            unified_reg_fused
            or temporal_reg_volume is not None
            or (self.flow_lss_reg_only and reg_branch_has_fused_bev)
        ):
            x_reg = self._run_voxformer_head(
                context, depth, proposal, img_inputs, img_metas, reg_coarse_queries
            )

        return x_cls, depth, proposal, x_reg

    #把voxFormer_head输出的voxel feature进一步编码
    def occ_encoder(self, x):
        if hasattr(self, 'occ_encoder_backbone'):
            x = self.occ_encoder_backbone(x)
        
        if hasattr(self, 'occ_encoder_neck'):
            x = self.occ_encoder_neck(x)

        return x

    #同一voxel_feats的数据结构
    def _normalize_voxel_feats(self, feats):
        if isinstance(feats, tuple):
            feats = list(feats)
        if isinstance(feats, list):
            for i, item in enumerate(feats):
                if isinstance(item, tuple):
                    feats[i] = list(item)
        return feats

    #确保occ_encoder的输出是list
    def _format_occ_encoder_output(self, feats):
        feats = self._normalize_voxel_feats(feats)
        if not isinstance(feats, list):
            feats = [feats]
        return feats

    #用x_cls编码得到分类特征，若存在x_reg，则用x_reg编码得到回归特征，再把回归特征替换进最终voxel_feats_enc，最终送入pts_bbox_head来自两条路，回归特征和分类特征
    def _encode_occ_features(self, cls_img_voxel_feats, reg_img_voxel_feats=None):
        cls_feats_enc = self._format_occ_encoder_output(self.occ_encoder(cls_img_voxel_feats))
        if reg_img_voxel_feats is None:
            return cls_feats_enc

        reg_feats_enc = self._format_occ_encoder_output(self.occ_encoder(reg_img_voxel_feats))
        if len(reg_feats_enc) > 1:
            if len(cls_feats_enc) > 1:
                cls_feats_enc[1] = reg_feats_enc[1]
            else:
                cls_feats_enc.append(reg_feats_enc[1])
        return cls_feats_enc

    #从voxel_feats_enc中取出回归特征
    def _get_reg_feat(self, feats):
        if not isinstance(feats, (list, tuple)) or len(feats) < 2:
            return None
        reg = feats[1]
        if isinstance(reg, (list, tuple)) and len(reg) > 0:
            return reg[0]
        return None
    
    #从occ_encoder_backbone的内部模块中取缓存的TPV planes
    def _get_current_reg_tpv_planes(self):
        occ = getattr(self, 'occ_encoder_backbone', None)
        if occ is None:
            return None
        local_agg = getattr(occ, 'local_aggregator', None)
        if local_agg is None:
            return None
        neck = getattr(local_agg, 'local_encoder_neck', None)
        if neck is None:
            return None
        return getattr(neck, '_last_reg_tpv_planes', None)

    #从历史输入序列中选一帧出来，构造单帧输入格式
    def _select_history_inputs(self, history_img_inputs, img_inputs, index=0):
        if history_img_inputs is None or len(history_img_inputs) == 0:
            return None
        hist_imgs = history_img_inputs[0]
        if hist_imgs is None or not torch.is_tensor(hist_imgs):
            return None

        if hist_imgs.dim() == 5:
            history_inputs = [h.unsqueeze(2) if h.dim() >= 3 else h for h in history_img_inputs]
        elif hist_imgs.dim() == 6:
            history_inputs = history_img_inputs
            if hist_imgs.shape[1] == img_inputs[0].shape[1] and hist_imgs.shape[2] != img_inputs[0].shape[1]:
                history_inputs = [h.transpose(1, 2) if h.dim() >= 3 else h for h in history_img_inputs]
        else:
            return None

        if history_inputs[0].dim() < 2:
            return None
        T_all = history_inputs[0].shape[1]
        if T_all <= 0:
            return None
        if index < 0:
            t_idx = 0
        else:
            t_idx = min(index, T_all - 1)

        selected = []
        for h in history_inputs:
            if not torch.is_tensor(h) or h.dim() <= 1:
                selected.append(h)
            else:
                selected.append(h[:, t_idx])
        return normalize_history_frame_inputs(selected, img_inputs)

    #从data_dict或者img_metas中提取，当前位姿和历史位姿
    def _extract_temporal_pose(self, data_dict, img_metas):
        def _get_pose(source, keys):
            for key in keys:
                if isinstance(source, dict) and key in source:
                    return source[key]
            return None

        pose_keys_cur = ["T_w_t", "ego2global", "lidar2global"]
        pose_keys_prev = ["T_w_tm1", "ego2global_tm1", "lidar2global_tm1"]

        T_w_t = _get_pose(data_dict, pose_keys_cur)
        T_w_tm1 = _get_pose(data_dict, pose_keys_prev)

        if T_w_t is None:
            meta = img_metas[0] if isinstance(img_metas, (list, tuple)) and len(img_metas) > 0 else img_metas
            T_w_t = _get_pose(meta, pose_keys_cur)
        if T_w_tm1 is None:
            meta = img_metas[0] if isinstance(img_metas, (list, tuple)) and len(img_metas) > 0 else img_metas
            T_w_tm1 = _get_pose(meta, pose_keys_prev)

        history = data_dict.get("history", None) or data_dict.get("prev", None)
        if T_w_tm1 is None and isinstance(history, dict):
            T_w_tm1 = _get_pose(history, pose_keys_cur + pose_keys_prev)

        return T_w_t, T_w_tm1

    #把pose转成tensor，并放到目标device/dtype上
    def _to_pose_tensor(self, pose, device, dtype):
        if pose is None:
            return None
        pose_dtype = dtype if torch.empty((), dtype=dtype).is_floating_point() else torch.float32
        if not torch.is_tensor(pose):
            pose = torch.as_tensor(pose, dtype=pose_dtype, device=device)
        else:
            pose = pose.to(device=device, dtype=pose_dtype)
        return pose

    #收集体素网格相关信息
    def _build_temporal_grid_meta(self, img_metas):
        grid_meta = {}
        if self.temporal_reg_point_cloud_range is not None:
            grid_meta["point_cloud_range"] = self.temporal_reg_point_cloud_range
        if self.temporal_reg_occ_size is not None:
            grid_meta["occ_size"] = self.temporal_reg_occ_size

        if not grid_meta and img_metas is not None:
            meta = img_metas[0] if isinstance(img_metas, (list, tuple)) and len(img_metas) > 0 else img_metas
            if isinstance(meta, dict):
                if "pc_range" in meta:
                    grid_meta["point_cloud_range"] = meta["pc_range"]
                if "occ_size" in meta:
                    grid_meta["occ_size"] = meta["occ_size"]

        return grid_meta if grid_meta else None
    
    #生成每个voxel center的3D坐标
    def _get_voxel_grid(self, occ_size, pc_range, device, dtype):
        key = (tuple(occ_size), tuple(float(x) for x in pc_range), device.type)
        if key in self._voxel_grid_cache:
            grid = self._voxel_grid_cache[key]
            if grid.device == device and grid.dtype == dtype:
                return grid
        X, Y, Z = occ_size
        x_min, y_min, z_min, x_max, y_max, z_max = pc_range
        vx = (x_max - x_min) / X
        vy = (y_max - y_min) / Y
        vz = (z_max - z_min) / Z
        xs = x_min + (torch.arange(X, device=device, dtype=dtype) + 0.5) * vx
        ys = y_min + (torch.arange(Y, device=device, dtype=dtype) + 0.5) * vy
        zs = z_min + (torch.arange(Z, device=device, dtype=dtype) + 0.5) * vz
        xx, yy, zz = torch.meshgrid(xs, ys, zs, indexing='ij')
        coords = torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)
        self._voxel_grid_cache[key] = coords
        return coords

    #把历史帧的GT occupancy标签对齐到当前帧坐标系
    def _warp_history_gt_occ(self, hist_gt_occ, T_w_t, T_w_tm1, grid_meta):
        if hist_gt_occ is None or T_w_t is None or T_w_tm1 is None:
            return None
        if grid_meta is None:
            return None
        occ_size = grid_meta.get("occ_size", None)
        pc_range = grid_meta.get("point_cloud_range", None)
        if occ_size is None or pc_range is None:
            return None

        device = hist_gt_occ.device
        dtype = torch.float32
        T_w_t = T_w_t.to(device=device, dtype=dtype)
        T_w_tm1 = T_w_tm1.to(device=device, dtype=dtype)
        B, X, Y, Z = hist_gt_occ.shape
        coords = self._get_voxel_grid(occ_size, pc_range, device=device, dtype=dtype)
        ones = torch.ones((coords.shape[0], 1), device=device, dtype=dtype)
        coords_h = torch.cat([coords, ones], dim=1)

        x_min, y_min, z_min, x_max, y_max, z_max = [float(x) for x in pc_range]
        vx = (x_max - x_min) / X
        vy = (y_max - y_min) / Y
        vz = (z_max - z_min) / Z

        warped = torch.full((B, X, Y, Z), 255, dtype=hist_gt_occ.dtype, device=device)
        hist_flat = hist_gt_occ.reshape(B, -1)

        for b in range(B):
            T = torch.linalg.inv(T_w_tm1[b]) @ T_w_t[b]
            coords_hist = (coords_h @ T.t())[:, :3]
            ix = torch.round((coords_hist[:, 0] - x_min) / vx - 0.5).long()
            iy = torch.round((coords_hist[:, 1] - y_min) / vy - 0.5).long()
            iz = torch.round((coords_hist[:, 2] - z_min) / vz - 0.5).long()

            mask = (ix >= 0) & (ix < X) & (iy >= 0) & (iy < Y) & (iz >= 0) & (iz < Z)
            lin = ix * (Y * Z) + iy * Z + iz
            out = torch.full((coords.shape[0],), 255, dtype=hist_gt_occ.dtype, device=device)
            out[mask] = hist_flat[b, lin[mask]]
            warped[b] = out.view(X, Y, Z)

        return warped

    #从历史GT occupancy中选一帧
    def _select_history_gt_occ(self, history_gt_occ):
        if history_gt_occ is None:
            return None
        if torch.is_tensor(history_gt_occ):
            if history_gt_occ.dim() == 4:
                return history_gt_occ
            if history_gt_occ.dim() == 5:
                return history_gt_occ[:, 0]
        if isinstance(history_gt_occ, (list, tuple)) and len(history_gt_occ) > 0:
            return history_gt_occ[0]
        return None

    #融合当前回归特征、历史回归特征、当前flow BEV、位姿、网格信息和TPV planes，得到增强后的当前回归特征
    def _apply_temporal_reg_enhance(self, voxel_feats_enc, img_inputs, img_metas, history_img_inputs, data_dict):
        if self.temporal_reg_enhancer is None:
            return voxel_feats_enc

        voxel_feats_enc = self._normalize_voxel_feats(voxel_feats_enc)
        reg_feat_t = self._get_reg_feat(voxel_feats_enc)
        if reg_feat_t is None:
            return voxel_feats_enc

        tpv_t = self._get_current_reg_tpv_planes()

        reg_feat_tm1 = None
        if self.temporal_reg_enhance_cfg.get("use_history", True):
            hist_inputs = self._select_history_inputs(history_img_inputs, img_inputs)
            if hist_inputs is not None:
                flow_cache = self._temporal_flow_bev
                hist_voxel_feats, _, _, hist_reg_voxel_feats = self.extract_img_feat(
                    hist_inputs, img_metas, img_flow=None, history_img_inputs=None
                )
                self._temporal_flow_bev = flow_cache
                hist_feats_enc = self._encode_occ_features(hist_voxel_feats, hist_reg_voxel_feats)
                reg_feat_tm1 = self._get_reg_feat(hist_feats_enc)

        flow_volume_t = None
        if self.temporal_reg_enhance_cfg.get("use_flow", True):
            flow_volume_t = self._temporal_flow_bev

        grid_meta = self._build_temporal_grid_meta(img_metas)
        T_w_t, T_w_tm1 = self._extract_temporal_pose(data_dict, img_metas)
        T_w_t = self._to_pose_tensor(T_w_t, reg_feat_t.device, reg_feat_t.dtype)
        T_w_tm1 = self._to_pose_tensor(T_w_tm1, reg_feat_t.device, reg_feat_t.dtype)

        reg_feat_enh = self.temporal_reg_enhancer(
            reg_feat_t,
            reg_volume_tm1=reg_feat_tm1,
            flow_volume_t=flow_volume_t,
            T_w_t=T_w_t,
            T_w_tm1=T_w_tm1,
            grid_meta=grid_meta,
            tpv_t=tpv_t,
        )
        #把增强后的回归特征写回去
        if reg_feat_enh is not None and isinstance(voxel_feats_enc, list) and len(voxel_feats_enc) > 1:
            if isinstance(voxel_feats_enc[1], list) and len(voxel_feats_enc[1]) > 0:
                voxel_feats_enc[1][0] = reg_feat_enh

        return voxel_feats_enc

    def _build_unified_temporal_aux_losses(self, logits, gt_occ):
        losses = {}
        hidden = self._temporal_hidden_volume
        if self.temporal_hidden_ce_weight > 0 and hidden is not None:
            hidden_full = F.interpolate(
                hidden.float(), size=gt_occ.shape[1:], mode='nearest'
            ).squeeze(1).bool()
            hidden_full = hidden_full & (gt_occ != 255)
            if hidden_full.any():
                class_weights = getattr(self.pts_bbox_head, 'class_weights', None)
                if class_weights is not None:
                    class_weights = class_weights.to(
                        device=logits.device, dtype=logits.dtype
                    )
                per_voxel = F.cross_entropy(
                    logits,
                    gt_occ.long(),
                    weight=class_weights,
                    ignore_index=255,
                    reduction='none',
                )
                losses['loss_temporal_hidden_ce'] = (
                    self.temporal_hidden_ce_weight * per_voxel[hidden_full].mean()
                )

        if (
            self.temporal_kl_weight > 0
            and self._temporal_current_volume is not None
            and self._temporal_aligned_volumes is not None
            and self._temporal_aligned_validity is not None
        ):
            current = self._temporal_current_volume
            histories = self._temporal_aligned_volumes
            validity = self._temporal_aligned_validity
            weights = validity / validity.sum(dim=1, keepdim=True).clamp_min(1e-6)
            historical_target = (weights * histories).sum(dim=1)
            valid_static = validity.sum(dim=1).squeeze(1) > 0

            gt_coarse = F.interpolate(
                gt_occ.unsqueeze(1).float(), size=current.shape[-3:], mode='nearest'
            ).squeeze(1).long()
            dynamic_ids = self.temporal_fusion_cfg.get(
                'dynamic_class_ids', (1, 2, 3, 4, 5, 6, 7, 8)
            )
            static = gt_coarse != 255
            for class_id in dynamic_ids:
                static = static & (gt_coarse != int(class_id))
            mask = valid_static & static
            if mask.any():
                temperature = float(
                    self.temporal_fusion_cfg.get('kl_temperature', 1.0)
                )
                log_prob = F.log_softmax(current / temperature, dim=1)
                target_prob = F.softmax(
                    historical_target.detach() / temperature, dim=1
                )
                kl = F.kl_div(log_prob, target_prob, reduction='none').sum(dim=1)
                losses['loss_temporal_static_kl'] = (
                    self.temporal_kl_weight
                    * temperature * temperature
                    * kl[mask].mean()
                )
        return losses

    def _build_temporal_region_masks(self, target_size):
        if self._temporal_current_volume is None:
            return None
        visible = self._temporal_current_visibility
        if visible is None:
            visible = self._temporal_current_volume.detach().abs().sum(
                dim=1, keepdim=True
            ) > 1e-6
        hidden = self._temporal_hidden_volume
        if hidden is None:
            hidden = torch.zeros_like(visible)
        visible = F.interpolate(
            visible.float(), size=target_size, mode='nearest'
        ).squeeze(1).bool()
        hidden = F.interpolate(
            hidden.float(), size=target_size, mode='nearest'
        ).squeeze(1).bool()
        frustum = self._temporal_current_frustum
        if frustum is None:
            frustum = torch.ones_like(visible)
        else:
            frustum = F.interpolate(
                frustum.float(), size=target_size, mode='nearest'
            ).squeeze(1).bool()
        return {
            'current_visible': visible,
            'history_visible_current_hidden': hidden,
            'current_occluded_history_visible': hidden & frustum,
            'current_out_of_view_history_visible': hidden & (~frustum),
            'current_out_of_view': ~frustum,
            'current_unobserved': ~visible,
        }

    def _build_temporal_efficiency_output(self):
        if not self.temporal_profile_efficiency:
            return None
        cache_bytes = 0
        for value in (
            self._temporal_history_neck,
            self._temporal_aligned_volumes,
            self._temporal_aligned_validity,
        ):
            if torch.is_tensor(value):
                cache_bytes += value.numel() * value.element_size()
        output = {
            'gmflow_seconds': float(
                self._temporal_diagnostics.get('gmflow_seconds', 0.0)
            ),
            'history_cache_bytes': float(cache_bytes),
        }
        if torch.cuda.is_available():
            output['max_memory_bytes'] = float(torch.cuda.max_memory_allocated())
        return output

    def forward_train(self, data_dict):
        #获取输入
        img_inputs = data_dict['img_inputs']
        img_metas = data_dict['img_metas']
        gt_occ = data_dict['gt_occ']
        img_flow = data_dict.get('img_flow', None)
        history_img_inputs = data_dict.get('history_img_inputs', None)
        history_gt_occ = data_dict.get('history_gt_occ', None)
        #提取图象体素特征
        img_voxel_feats, depth, proposal, reg_img_voxel_feats = self.extract_img_feat(
            img_inputs,
            img_metas,
            img_flow=img_flow,
            img_flow_backward=data_dict.get('img_flow_backward'),
            img_flow_valid=data_dict.get('img_flow_valid'),
            img_flow_backward_valid=data_dict.get('img_flow_backward_valid'),
            history_img_inputs=history_img_inputs,
            history_stereo_depth=data_dict.get('history_stereo_depth'),
            history_poses=data_dict.get('history_poses'),
        )
        #编码cls/reg特征
        voxel_feats_enc = self._encode_occ_features(img_voxel_feats, reg_img_voxel_feats)
        #对回归特征做temporal enhancement
        voxel_feats_enc = self._apply_temporal_reg_enhance(
            voxel_feats_enc,
            img_inputs=img_inputs,
            img_metas=img_metas,
            history_img_inputs=history_img_inputs,
            data_dict=data_dict,
        )

        # Compute gt_offset 计算当前帧六个方向的offset
        with torch.no_grad():
            gt_occ_ = gt_occ.clone() 
            gt_offset = compute_all_direction_distances(gt_occ_)

        #GT refine逻辑
        if self.use_gt_refine:
            # Remove super long cars as mentioned in the Appendix
            len_x = gt_offset[:,0,:,:,:] + gt_offset[:,1,:,:,:] # X axis b x y z
            len_y = gt_offset[:,2,:,:,:] + gt_offset[:,3,:,:,:]
            len_z = gt_offset[:,4,:,:,:] + gt_offset[:,5,:,:,:]
            #过滤过长的car
            if self.car_scale_filter_max is not None:

                x_mask_max = len_x > self.car_scale_filter_max[0]
                y_mask_max = len_y > self.car_scale_filter_max[1]
                z_mask_max = len_z > self.car_scale_filter_max[2] 

                cls_mask = (gt_occ_ == 1) # for car
                car_mask_max =(x_mask_max | y_mask_max | z_mask_max).bool() & cls_mask
                gt_occ_[car_mask_max] = 255
                
            #过滤过小的car
            if self.car_scale_filter_min is not None:
                x_mask_min = len_x < self.car_scale_filter_min[0]
                y_mask_min = len_y < self.car_scale_filter_min[1]
                z_mask_min = len_z < self.car_scale_filter_min[2]
                
                car_mask_min = (x_mask_min & y_mask_min & z_mask_min).bool()  & cls_mask # all thre axes are one
                gt_occ_[car_mask_min] = 255

            #过滤全局过小的孤立点
            if self.global_scale_filter_min is not None:

                x_mask_min_g = len_x < self.global_scale_filter_min[0]
                y_mask_min_g  = len_y < self.global_scale_filter_min[1]
                z_mask_min_g  = len_z < self.global_scale_filter_min[2]

                mask_min_g = x_mask_min_g & y_mask_min_g & z_mask_min_g # isolated points
                gt_occ_[mask_min_g] = 255

                # gt_occ_[] = 255
                # gt_occ_[len_y < self.global_scale_filter_min[1]] = 255
                # gt_occ_[len_z < self.global_scale_filter_min[2]] = 255

            #替换GT
            gt_occ = gt_occ_

        #当前帧的回归输出，输出output_voxels和output_bbox
        output = self.pts_bbox_head(
            voxel_feats=voxel_feats_enc,
            img_metas=img_metas,
            img_feats=None,
            gt_occ=gt_occ, #class-aware occupancy
            gt_offset=gt_offset, # direction distances
        )

        losses = dict()
        if hasattr(self, 'pts_bbox_head_aux'):

            if type(img_voxel_feats) is not list:
                img_voxel_feats = [img_voxel_feats]
            output_aux = self.pts_bbox_head_aux(
                voxel_feats=img_voxel_feats,
                img_metas=img_metas,
                img_feats=None,
                gt_occ=gt_occ
            )
            if 'output_bbox' in output_aux.keys():
                losses_occupancy_aux = self.pts_bbox_head_aux.loss(
                    output_voxels=output_aux['output_voxels'],
                    target_voxels=gt_occ,
                    output_bbox=output_aux['output_bbox'],
                    )
            else:
                losses_occupancy_aux = self.pts_bbox_head_aux.loss(
                    output_voxels=output_aux['output_voxels'],
                    target_voxels=gt_occ,
                )
            
            loss_dict = {}
            for key in losses_occupancy_aux.keys():
                loss_dict[key.replace('loss', 'loss_aux')] = losses_occupancy_aux[key]
            losses.update(loss_dict)


        if self.depth_loss and depth is not None:
            losses['loss_depth'] = self.depth_net.get_depth_loss(data_dict['img_metas']['gt_depths'], depth)

        #主occupancy loss，包含分配loss和bbox/offset regression loss
        losses_occupancy = self.pts_bbox_head.loss(
            output_voxels=output['output_voxels'],
            target_voxels=gt_occ,
            output_bbox=output['output_bbox'],
            img_metas=img_metas,
            gt_offset=gt_offset,
        )

        #取出历史帧标签history_gt_occ
        losses.update(losses_occupancy) #加入总loss
        losses.update(
            self._build_unified_temporal_aux_losses(
                output['output_voxels'], gt_occ
            )
        )
        #history offset loss，当前帧预测的回归结果，不仅要你和当前GT，也要和历史对齐后的几何结构保持一致
        if self.use_history_offset_loss and self.history_offset_loss_weight > 0:
            hist_gt = self._select_history_gt_occ(history_gt_occ)
            if hist_gt is not None:
                grid_meta = self._build_temporal_grid_meta(img_metas)
                T_w_t, T_w_tm1 = self._extract_temporal_pose(data_dict, img_metas)
                T_w_t = self._to_pose_tensor(T_w_t, gt_occ.device, torch.float32)
                T_w_tm1 = self._to_pose_tensor(T_w_tm1, gt_occ.device, torch.float32)
                if T_w_t is not None and T_w_tm1 is not None:
                    hist_gt = hist_gt.to(device=gt_occ.device, dtype=gt_occ.dtype)
                    hist_gt_warp = self._warp_history_gt_occ(hist_gt, T_w_t, T_w_tm1, grid_meta) #语义内容来自上一帧对齐后的标签
                    if hist_gt_warp is not None:
                        with torch.no_grad():
                            hist_offset = compute_all_direction_distances(hist_gt_warp.clone())
                        if self.pts_bbox_head.re_calculate_offset:
                            reg_loss = self.pts_bbox_head.reg_loss_v2(
                                output['output_bbox'],
                                hist_gt_warp,
                                hist_offset,
                                ignore_index=255,
                            )
                        else:
                            reg_loss = self.pts_bbox_head.reg_loss(
                                output['output_bbox'],
                                hist_gt_warp,
                                hist_offset,
                                ignore_index=255,
                            )
                        losses['loss_voxel_ctr_hist'] = self.history_offset_loss_weight * reg_loss
        #得到预测类别
        pred = output['output_voxels']
        pred = torch.argmax(pred, dim=1)
        #构造训练输出
        train_output = {
            'losses': losses,
            'pred': pred,
            'gt_occ': gt_occ
        }
        region_masks = self._build_temporal_region_masks(gt_occ.shape[1:])
        if region_masks is not None:
            train_output['region_masks'] = region_masks

        return train_output
    #测试流程，不算loss
    def forward_test(self, data_dict):
        inference_start = None
        if self.temporal_profile_efficiency:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            inference_start = time.perf_counter()
        img_inputs = data_dict['img_inputs']
        img_metas = data_dict['img_metas']
        gt_occ = data_dict['gt_occ'] if 'gt_occ' in data_dict.keys() else None
        img_flow = data_dict.get('img_flow', None)
        history_img_inputs = data_dict.get('history_img_inputs', None)

        img_voxel_feats, depth, proposal, reg_img_voxel_feats = self.extract_img_feat(
            img_inputs,
            img_metas,
            img_flow=img_flow,
            img_flow_backward=data_dict.get('img_flow_backward'),
            img_flow_valid=data_dict.get('img_flow_valid'),
            img_flow_backward_valid=data_dict.get('img_flow_backward_valid'),
            history_img_inputs=history_img_inputs,
            history_stereo_depth=data_dict.get('history_stereo_depth'),
            history_poses=data_dict.get('history_poses'),
        )
        voxel_feats_enc = self._encode_occ_features(img_voxel_feats, reg_img_voxel_feats)

        voxel_feats_enc = self._apply_temporal_reg_enhance(
            voxel_feats_enc,
            img_inputs=img_inputs,
            img_metas=img_metas,
            history_img_inputs=history_img_inputs,
            data_dict=data_dict,
        )
                
        output = self.pts_bbox_head(
            voxel_feats=voxel_feats_enc,
            img_metas=img_metas,
            img_feats=None,
            gt_occ=gt_occ
        )
        pred = output['output_voxels']
        pred = torch.argmax(pred, dim=1)

        test_output = {
            'pred': pred,
            'gt_occ': gt_occ
        }
        if gt_occ is not None:
            region_masks = self._build_temporal_region_masks(gt_occ.shape[1:])
            if region_masks is not None:
                test_output['region_masks'] = region_masks
        efficiency = self._build_temporal_efficiency_output()
        if efficiency is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            efficiency['inference_seconds'] = time.perf_counter() - inference_start
            test_output['temporal_efficiency'] = efficiency

        return test_output

    def forward(self, data_dict):
        if self.training:
            return self.forward_train(data_dict)
        else:
            return self.forward_test(data_dict)
        
