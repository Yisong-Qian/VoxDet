_base_ = ['../voxdet-semantickitti-cam-temporal.py']

model = dict(gmflow_cfg=None, temporal_fusion=dict(
    mode='2d',
    alignment='none',
    fusion_2d='concat',
    bidirectional_flow=False,
    dynamic_mask=False,
    strict=False,
    residual_init_2d=1.0,
))
