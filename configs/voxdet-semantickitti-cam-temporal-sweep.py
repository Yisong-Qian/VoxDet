"""Environment-driven follow-up ablations on the best S0--S7 candidate.

Example:
  TEMPORAL_HISTORY=2 TEMPORAL_FUSION_3D=masked_attention \
  python main.py --config_path configs/voxdet-semantickitti-cam-temporal-sweep.py \
    --log_folder temporal-h2-3dattn-seed42 --seed 42
"""

import os

_base_ = ['./voxdet-semantickitti-cam-temporal.py']


def env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.lower() in ('1', 'true', 'yes', 'on')


history_len = int(os.environ.get('TEMPORAL_HISTORY', 3))
history_stride = int(os.environ.get('TEMPORAL_STRIDE', 1))

model = dict(temporal_fusion=dict(
    enabled=True,
    mode=os.environ.get('TEMPORAL_MODE', 'hybrid'),
    num_history=history_len,
    frame_stride=history_stride,
    alignment=os.environ.get('TEMPORAL_ALIGNMENT', 'flow_pose'),
    fusion_2d=os.environ.get('TEMPORAL_FUSION_2D', 'masked_attention'),
    fusion_3d=os.environ.get('TEMPORAL_FUSION_3D', 'mean'),
    bidirectional_flow=env_bool('TEMPORAL_BIDIRECTIONAL', True),
    dynamic_mask=env_bool('TEMPORAL_DYNAMIC_MASK', True),
    decouple_depth=env_bool('TEMPORAL_DECOUPLE_DEPTH', True),
    injection=os.environ.get('TEMPORAL_INJECTION', 'both'),
    hidden_ce_weight=float(os.environ.get('TEMPORAL_HIDDEN_CE_WEIGHT', 0.0)),
    kl_weight=float(os.environ.get('TEMPORAL_KL_WEIGHT', 0.0)),
    profile_efficiency=env_bool('TEMPORAL_PROFILE_EFFICIENCY', False),
    compute_region_metrics=env_bool('TEMPORAL_COMPUTE_REGION_METRICS', True),
))

data = dict(
    train=dict(history=history_len, history_stride=history_stride, history_unit='frames'),
    val=dict(history=history_len, history_stride=history_stride, history_unit='frames'),
    test=dict(history=history_len, history_stride=history_stride, history_unit='frames'),
)
