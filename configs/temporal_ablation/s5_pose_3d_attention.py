_base_ = ['../voxdet-semantickitti-cam-temporal.py']

model = dict(gmflow_cfg=None, temporal_fusion=dict(
    mode='3d',
    alignment='pose',
    fusion_3d='masked_attention',
    bidirectional_flow=False,
    dynamic_mask=False,
))
