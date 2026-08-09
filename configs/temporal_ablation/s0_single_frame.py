_base_ = ['../voxdet-semantickitti-cam-temporal.py']

# Exact VoxDet baseline.  One run only: seed 42.
experiment_seed = 42
model = dict(
    gmflow_cfg=None,
    temporal_fusion=dict(enabled=False),
)
