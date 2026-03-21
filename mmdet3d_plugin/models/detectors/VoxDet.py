import torch
from mmcv.runner import BaseModule
from mmdet.models import DETECTORS
from mmdet3d.models import builder
import torch.nn.functional as F
from optical_flow.gmflow.gmflow.gmflow import GMFlow
from optical_flow.gmflow.utils.utils import InputPadder
from mmdet3d_plugin.models.modules.fgfa import (
    AdaptiveFGFAAggregator,
    FGFAAggregator,
    warp_features,
)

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

def run_length_along_dim(t, dim, direction):
    if direction == 'positive':
        return run_length_positive(t, dim)
    else:
        t_flip = torch.flip(t, dims=(dim,))
        out_flip = run_length_positive(t_flip, dim)
        return torch.flip(out_flip, dims=(dim,))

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

@DETECTORS.register_module()
class VoxDet(BaseModule):
    def __init__(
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
        use_adaptive_fgfa=True,
        use_decoupled_fgfa=False,
        use_fgfa_position='backbone',
        fgfa_num_history=None,
    ):
        super().__init__()

        self.img_backbone = builder.build_backbone(img_backbone)
        self.img_neck = builder.build_neck(img_neck)
        self.global_scale_filter_min = global_scale_filter_min
        self.depth_net = builder.build_neck(depth_net)
        if img_view_transformer is not None:
            self.img_view_transformer = builder.build_neck(img_view_transformer)
        self.proposal_layer = builder.build_head(proposal_layer)
        self.VoxFormer_head = builder.build_head(VoxFormer_head)
        self.use_gt_refine = use_gt_refine
        self.car_scale_filter_max = car_scale_filter_max
        self.car_scale_filter_min = car_scale_filter_min

        if occ_encoder_backbone is not None:
            self.occ_encoder_backbone = builder.build_backbone(occ_encoder_backbone)
        if occ_encoder_neck is not None:
            self.occ_encoder_neck = builder.build_neck(occ_encoder_neck)
        
        self.pts_bbox_head = builder.build_head(pts_bbox_head)
        if pts_bbox_head_aux is not None:
            self.pts_bbox_head_aux = builder.build_head(pts_bbox_head_aux)
            
        self.depth_loss = depth_loss

        # optional GMFlow for on-the-fly optical flow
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

        # build FGFA aggregator based on backbone feature channels (before neck)
        if fgfa_num_history is None:
            self.fgfa_num_history = None  # use all provided history frames
        else:
            self.fgfa_num_history = max(0, int(fgfa_num_history))
        self.use_adaptive_fgfa = use_adaptive_fgfa
        self.fgfa_channels = getattr(self.depth_net, 'numC_input', None)
        self.fgfa_aggregator = None
        self.fgfa_adaptive_aggregator = None
        self.use_fgfa_position = use_fgfa_position
        if self.fgfa_channels is not None:
            if self.use_adaptive_fgfa:
                self.fgfa_adaptive_aggregator = AdaptiveFGFAAggregator(self.fgfa_channels)
            else:
                self.fgfa_aggregator = FGFAAggregator(self.fgfa_channels)
        self.use_decoupled_fgfa = use_decoupled_fgfa
        print(f"[FGFA] adaptive = {self.use_adaptive_fgfa}, decoupled = {self.use_decoupled_fgfa}, position = {self.use_fgfa_position}")


    def image_encoder(self, img):
        imgs = img
        B, N, C, imH, imW = imgs.shape   
        imgs = imgs.view(B * N, C, imH, imW)

        x = self.img_backbone(imgs)

        if self.img_neck is not None:
            x = self.img_neck(x)
            if type(x) in [list, tuple]:
                x = x[0]
        
        _, output_dim, ouput_H, output_W = x.shape
        x = x.view(B, N, output_dim, ouput_H, output_W)
        
        return x

    @torch.no_grad()
    def compute_flow_online(self, hist_imgs, cur_imgs):
        """Compute optical flow (history -> current) using GMFlow if available.
        hist_imgs: [B, T, C, H, W] or [B, T, N, C, H, W] normalized to ImageNet
        cur_imgs:  [B, C, H, W] normalized to ImageNet
        Returns: flow tensor [B, T, 2, H, W] or None
        """
        if self.gmflow_model is None:
            return None

        # support both B x T x C x H x W and B x T x N x C x H x W
        if hist_imgs is None or hist_imgs.numel() == 0:
            return None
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

        mean = torch.tensor([0.485, 0.456, 0.406], device=hist_imgs.device).view(1, 1, C, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=hist_imgs.device).view(1, 1, C, 1, 1)

        hist_raw = (hist_imgs * std + mean) * 255.0
        cur_raw = (cur_imgs.unsqueeze(1) * std + mean) * 255.0  # [B,1,C,H,W]

        hist_flat = hist_raw.view(B * T, C, H, W)
        cur_flat = cur_raw.expand(-1, T, -1, -1, -1).contiguous().view(B * T, C, H, W)

        padder = InputPadder(cur_flat.shape, padding_factor=self.gmflow_padding)
        cur_pad, hist_pad = padder.pad(cur_flat, hist_flat)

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
        return flow
    
    def extract_img_feat(self, img_inputs, img_metas, img_flow=None, history_img_inputs=None):
        imgs = img_inputs[0]
        B, N, C, imH, imW = imgs.size()
        imgs_flat = imgs.view(B * N, C, imH, imW)
        cur_backbone_feats = list(self.img_backbone(imgs_flat))
        cur_backbone_feats_depth = list(cur_backbone_feats)  # 原始特征用于 depth 路径
        mlp_input = self.depth_net.get_mlp_input(*img_inputs[1:7])

        fgfa_position = getattr(self, 'use_fgfa_position', 'backbone')
        if fgfa_position not in ['backbone', 'neck']:
            fgfa_position = 'backbone'
        if fgfa_position == 'neck' and self.img_neck is None:
            fgfa_position = 'backbone'

        def ensure_fgfa_module(channels):
            if channels is None:
                return
            if self.fgfa_channels != channels:
                self.fgfa_channels = channels
                self.fgfa_aggregator = None
                self.fgfa_adaptive_aggregator = None
            if self.use_adaptive_fgfa and self.fgfa_adaptive_aggregator is None:
                self.fgfa_adaptive_aggregator = AdaptiveFGFAAggregator(self.fgfa_channels)
            if (not self.use_adaptive_fgfa) and self.fgfa_aggregator is None:
                self.fgfa_aggregator = FGFAAggregator(self.fgfa_channels)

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
                if T_use > 0:
                    hist_imgs = hist_imgs[:, :T_use]

                    flow_to_use = None
                    if img_flow is not None:
                        flow_to_use = img_flow
                        if flow_to_use.dim() == 4:
                            flow_to_use = flow_to_use.unsqueeze(0)
                        if flow_to_use.shape[1] != T_use:
                            flow_to_use = flow_to_use[:, :T_use]
                    if flow_to_use is None:
                        flow_to_use = self.compute_flow_online(
                            hist_imgs,  # B x T x N x C x H x W
                            imgs,       # B x N x C x H x W
                        )

                    if flow_to_use is not None:
                        hist_imgs_flat = hist_imgs.view(B_hist * T_use * Nh, Ch, Himg, Wimg)
                        hist_backbone_feats = list(self.img_backbone(hist_imgs_flat))
                        hist_feat = hist_backbone_feats[fgfa_level]
                        _, _, Hf, Wf = hist_feat.shape
                        hist_feat = hist_feat.view(B_hist, T_use, Nh, C_fgfa, Hf, Wf)

                        flow = flow_to_use  # B x T x 2 x Himg x Wimg
                        flow = flow.view(B_hist * T_use, 2, Himg, Wimg)
                        flow = F.interpolate(flow, size=(Hf, Wf), mode='bilinear', align_corners=True)
                        flow[:, 0] *= float(Wf) / float(Wimg)
                        flow[:, 1] *= float(Hf) / float(Himg)
                        flow = flow.view(B_hist, T_use, 2, Hf, Wf)

                        if self.use_adaptive_fgfa:
                            warped_feats = warp_features(hist_feat, flow)
                            self.fgfa_adaptive_aggregator = self.fgfa_adaptive_aggregator.to(cur_feat_fused.device)
                            cur_feat_fused = self.fgfa_adaptive_aggregator(cur_feat_fused, warped_feats)
                        else:
                            self.fgfa_aggregator = self.fgfa_aggregator.to(cur_feat_fused.device)
                            cur_feat_fused = self.fgfa_aggregator(cur_feat_fused, hist_feat, flow)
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
                if T_use > 0:
                    hist_imgs = hist_imgs[:, :T_use]

                    flow_to_use = None
                    if img_flow is not None:
                        flow_to_use = img_flow
                        if flow_to_use.dim() == 4:
                            flow_to_use = flow_to_use.unsqueeze(0)
                        if flow_to_use.shape[1] != T_use:
                            flow_to_use = flow_to_use[:, :T_use]
                    if flow_to_use is None:
                        flow_to_use = self.compute_flow_online(
                            hist_imgs,  # B x T x N x C x H x W
                            imgs,       # B x N x C x H x W
                        )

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

                        if self.use_adaptive_fgfa:
                            warped_feats = warp_features(hist_neck, flow)
                            self.fgfa_adaptive_aggregator = self.fgfa_adaptive_aggregator.to(cur_neck_fused.device)
                            cur_neck_fused = self.fgfa_adaptive_aggregator(cur_neck_fused, warped_feats)
                        else:
                            self.fgfa_aggregator = self.fgfa_aggregator.to(cur_neck_fused.device)
                            cur_neck_fused = self.fgfa_aggregator(cur_neck_fused, hist_neck, flow)
                        if not self.use_decoupled_fgfa:
                            cur_neck_depth = cur_neck_fused

            N_ctx = cur_neck_fused.shape[1]
            img_enc_feats_ctx = cur_neck_fused
            img_enc_feats_depth = cur_neck_depth if self.use_decoupled_fgfa else cur_neck_fused
        else:
            raise ValueError(f"Unsupported FGFA position: {fgfa_position}")

        if self.use_decoupled_fgfa:
            context, _ = self.depth_net([img_enc_feats_ctx] + img_inputs[1:7] + [mlp_input], img_metas)
            _, depth = self.depth_net([img_enc_feats_depth] + img_inputs[1:7] + [mlp_input], img_metas)
        else:
            context, depth = self.depth_net([img_enc_feats_ctx] + img_inputs[1:7] + [mlp_input], img_metas)
        #1, 1, 128, 48, 160
        if hasattr(self, 'img_view_transformer'):
            coarse_queries = self.img_view_transformer(context, depth, img_inputs[1:7]) # V_QA
        else:
            coarse_queries = None

        proposal = self.proposal_layer(img_inputs[1:7], img_metas)
        # torch.Size([1, 1, 128, 128, 16])
        # torch.Size([1, 1, 128, 48, 160])
        if B > 1:
            x_list = []
            for i in range(B):
                camera_paras = img_inputs[1:7]
                camera_paras_batch = []
                
                for j in range(6):
                    camera_paras_batch.append(camera_paras[j][i:i+1])

                x = self.VoxFormer_head(
                    [context[i:i+1]],
                    proposal[i:i+1],
                    cam_params=camera_paras_batch,
                    lss_volume=coarse_queries[i:i+1],
                    img_metas=img_metas,
                    mlvl_dpt_dists=[depth[i:i+1].unsqueeze(1)]
                )
                x_list.append(x)
            x = torch.cat(x_list, dim=0)
        else:
            x = self.VoxFormer_head(
                [context],
                proposal,
                cam_params=img_inputs[1:7],
                lss_volume=coarse_queries,
                img_metas=img_metas,
                mlvl_dpt_dists=[depth.unsqueeze(1)]
            )

        # ([1, 1, 128, 128, 16])
        # print(x.shape)
        # torch.Size([1, 128, 128, 128, 16])
        # torch.Size([1, 112, 48, 160])
        return x, depth, proposal
    
    def occ_encoder(self, x):
        if hasattr(self, 'occ_encoder_backbone'):
            x = self.occ_encoder_backbone(x)
        
        if hasattr(self, 'occ_encoder_neck'):
            x = self.occ_encoder_neck(x)

        return x

    def forward_train(self, data_dict):
        img_inputs = data_dict['img_inputs']
        img_metas = data_dict['img_metas']
        gt_occ = data_dict['gt_occ']
        img_flow = data_dict.get('img_flow', None)
        history_img_inputs = data_dict.get('history_img_inputs', None)

        img_voxel_feats, depth, proposal = self.extract_img_feat(img_inputs, img_metas, img_flow=img_flow, history_img_inputs=history_img_inputs)
        voxel_feats_enc = self.occ_encoder(img_voxel_feats)

        # if len(voxel_feats_enc) > 1:
        #     voxel_feats_enc = [voxel_feats_enc[0]]
        if type(voxel_feats_enc) is tuple:
            voxel_feats_enc = list(voxel_feats_enc)

        if type(voxel_feats_enc) is not list:
            voxel_feats_enc = [voxel_feats_enc]

        # Compute gt_offset
        with torch.no_grad():
            gt_occ_ = gt_occ.clone() 
            gt_offset = compute_all_direction_distances(gt_occ_)


        if self.use_gt_refine:
            # Remove super long cars as mentioned in the Appendix
            len_x = gt_offset[:,0,:,:,:] + gt_offset[:,1,:,:,:] # X axis b x y z
            len_y = gt_offset[:,2,:,:,:] + gt_offset[:,3,:,:,:]
            len_z = gt_offset[:,4,:,:,:] + gt_offset[:,5,:,:,:]
            if self.car_scale_filter_max is not None:

                x_mask_max = len_x > self.car_scale_filter_max[0]
                y_mask_max = len_y > self.car_scale_filter_max[1]
                z_mask_max = len_z > self.car_scale_filter_max[2] 

                cls_mask = (gt_occ_ == 1) # for car
                car_mask_max =(x_mask_max | y_mask_max | z_mask_max).bool() & cls_mask
                gt_occ_[car_mask_max] = 255
                

            if self.car_scale_filter_min is not None:
                x_mask_min = len_x < self.car_scale_filter_min[0]
                y_mask_min = len_y < self.car_scale_filter_min[1]
                z_mask_min = len_z < self.car_scale_filter_min[2]
                
                car_mask_min = (x_mask_min & y_mask_min & z_mask_min).bool()  & cls_mask # all thre axes are one
                gt_occ_[car_mask_min] = 255


            if self.global_scale_filter_min is not None:

                x_mask_min_g = len_x < self.global_scale_filter_min[0]
                y_mask_min_g  = len_x < self.global_scale_filter_min[1]
                z_mask_min_g  = len_x < self.global_scale_filter_min[2]

                mask_min_g = x_mask_min_g & y_mask_min_g & z_mask_min_g # isolated points
                gt_occ_[mask_min_g] = 255

                # gt_occ_[] = 255
                # gt_occ_[len_y < self.global_scale_filter_min[1]] = 255
                # gt_occ_[len_z < self.global_scale_filter_min[2]] = 255

            gt_occ = gt_occ_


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

        losses_occupancy = self.pts_bbox_head.loss(
            output_voxels=output['output_voxels'],
            target_voxels=gt_occ,
            output_bbox=output['output_bbox'],
            img_metas=img_metas,
            gt_offset=gt_offset,
        )

        losses.update(losses_occupancy)
        pred = output['output_voxels']
        pred = torch.argmax(pred, dim=1)

        train_output = {
            'losses': losses,
            'pred': pred,
            'gt_occ': gt_occ
        }

        return train_output
    
    def forward_test(self, data_dict):
        img_inputs = data_dict['img_inputs']
        img_metas = data_dict['img_metas']
        gt_occ = data_dict['gt_occ'] if 'gt_occ' in data_dict.keys() else None
        img_flow = data_dict.get('img_flow', None)
        history_img_inputs = data_dict.get('history_img_inputs', None)

        img_voxel_feats, depth, proposal = self.extract_img_feat(img_inputs, img_metas, img_flow=img_flow, history_img_inputs=history_img_inputs)
        voxel_feats_enc = self.occ_encoder(img_voxel_feats)

        if type(voxel_feats_enc) is tuple:
            voxel_feats_enc = list(voxel_feats_enc)

        if type(voxel_feats_enc) is not list:
            voxel_feats_enc = [voxel_feats_enc]
                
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

        return test_output

    def forward(self, data_dict):
        if self.training:
            return self.forward_train(data_dict)
        else:
            return self.forward_test(data_dict)
        
