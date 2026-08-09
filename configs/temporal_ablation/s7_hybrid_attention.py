_base_ = ['../voxdet-semantickitti-cam-temporal.py']

model = dict(temporal_fusion=dict(
    mode='hybrid',
    alignment='flow_pose',
    fusion_2d='masked_attention',
    fusion_3d='masked_attention',
))
