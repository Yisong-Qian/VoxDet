_base_ = ['../voxdet-semantickitti-cam-temporal.py']

model = dict(
    use_fgfa=True,
    use_decoupled_fgfa=True,
    use_fgfa_position='neck',
    fgfa_num_history=3,
    temporal_fusion=dict(enabled=False),
)
