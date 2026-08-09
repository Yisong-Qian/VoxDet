_base_ = ['../voxdet-semantickitti-cam-temporal.py']

model = dict(temporal_fusion=dict(
    mode='2d',
    alignment='flow',
    fusion_2d='masked_attention',
    bidirectional_flow=True,
    dynamic_mask=True,
))
