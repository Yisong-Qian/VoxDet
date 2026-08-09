"""Unified online causal multi-frame VoxDet configuration.

All temporal ablations inherit the exact single-frame optimizer, schedule,
heads, and data split from ``voxdet-semantickitti-cam.py``.  Run every config
once with ``--seed 42``; ``tools/run_temporal_ablation.sh`` enforces that rule.
"""

_base_ = ['./voxdet-semantickitti-cam.py']

history_len = 3
history_stride = 1
experiment_seed = 42

model = dict(
    # Disable mutually exclusive legacy paths.  S1/S2 are represented through
    # the unified module so every row consumes the same clip/data interface.
    use_fgfa=False,
    use_flow_lss=False,
    flow_lss_fuse=False,
    temporal_reg_2d_fusion=dict(_delete_=True, enable=False),
    temporal_reg_enhance=dict(_delete_=True, enable=False),
    fgfa_num_history=history_len,
    gmflow_cfg=dict(
        ckpt_path='/dss/dssfs05/pn39qo/pn39qo-dss-0001/di97fer/VoxDet/optical_flow/gmflow/gmflow_ckpt/gmflow_with_refine_kitti-8d3b9786.pth',
        num_scales=2,
        upsample_factor=4,
        feature_channels=128,
        attention_type='swin',
        num_transformer_layers=6,
        ffn_dim_expansion=4,
        num_head=1,
        attn_splits_list=[2, 8],
        corr_radius_list=[-1, 4],
        prop_radius_list=[-1, 1],
        padding_factor=32,
    ),
    temporal_fusion=dict(
        enabled=True,
        mode='hybrid',
        num_history=history_len,
        frame_stride=history_stride,
        alignment='flow_pose',
        fusion_2d='masked_attention',
        fusion_3d='mean',
        bidirectional_flow=True,
        decouple_depth=True,
        dynamic_mask=True,
        injection='both',
        strict=True,
        temporal_decay=0.1,
        visible_history_weight=0.25,
        # Evaluation-only mask construction. Disable for pure latency runs.
        compute_region_metrics=True,
        point_cloud_range=[0, -25.6, -2, 51.2, 25.6, 4.4],
        residual_init_2d=0.0,
        residual_init_3d=0.0,
        hidden_ce_weight=0.0,
        kl_weight=0.0,
    ),
)

data = dict(
    train=dict(history=history_len, history_stride=history_stride, history_unit='frames'),
    val=dict(history=history_len, history_stride=history_stride, history_unit='frames'),
    test=dict(history=history_len, history_stride=history_stride, history_unit='frames'),
)
