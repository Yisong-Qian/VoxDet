import importlib.util
from pathlib import Path

import torch


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / 'mmdet3d_plugin/models/modules/temporal_fusion.py'
)
SPEC = importlib.util.spec_from_file_location('voxdet_temporal_fusion', MODULE_PATH)
temporal = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(temporal)

DATA_UTIL_PATH = (
    Path(__file__).resolve().parents[1]
    / 'mmdet3d_plugin/datasets/temporal_utils.py'
)
DATA_SPEC = importlib.util.spec_from_file_location('voxdet_temporal_data', DATA_UTIL_PATH)
temporal_data = importlib.util.module_from_spec(DATA_SPEC)
DATA_SPEC.loader.exec_module(temporal_data)


def test_camera_to_lidar_ignores_layout_dependent_trailing_fields():
    rotation = torch.eye(3).reshape(1, 1, 3, 3)
    translation = torch.tensor([[[1.0, 2.0, 3.0]]])
    common = [torch.empty(1), rotation, translation]
    history_inputs = common + [torch.empty(1) for _ in range(4)]
    current_inputs = common + [torch.empty(1) for _ in range(3)] + [
        torch.full((1, 4, 4), 99.0),
        torch.full((1, 1, 4, 4), -99.0),
    ]

    history_transform = temporal.camera_to_lidar_from_img_inputs(history_inputs)
    current_transform = temporal.camera_to_lidar_from_img_inputs(current_inputs)
    expected = torch.eye(4).reshape(1, 1, 4, 4)
    expected[..., :3, 3] = translation

    torch.testing.assert_close(history_transform, expected)
    torch.testing.assert_close(current_transform, expected)


def test_raw_history_inherits_clip_bda_without_losing_camera_transform():
    camera_to_lidar = torch.eye(4).reshape(1, 1, 4, 4)
    camera_to_lidar[..., 0, 3] = 2.0
    bda = torch.eye(4).reshape(1, 4, 4)
    bda[..., 1, 3] = 3.0
    raw_history = [torch.empty(1) for _ in range(6)] + [camera_to_lidar]
    current = [torch.empty(1) for _ in range(6)] + [bda, torch.empty(1)]

    normalized = temporal.normalize_history_frame_inputs(raw_history, current)

    assert len(normalized) == 8
    assert normalized[6] is bda
    assert normalized[7] is camera_to_lidar


def test_zero_flow_is_identity_and_in_bounds():
    feature = torch.randn(2, 4, 5, 7)
    flow = torch.zeros(2, 2, 5, 7)
    warped, valid = temporal.flow_warp_with_validity(feature, flow)
    torch.testing.assert_close(warped, feature)
    assert torch.all(valid == 1)


def test_flow_warp_marks_out_of_bounds():
    feature = torch.randn(1, 2, 4, 6)
    flow = torch.zeros(1, 2, 4, 6)
    flow[:, 0] = 2.0
    _, valid = temporal.flow_warp_with_validity(feature, flow)
    assert torch.all(valid[..., :2] == 0)
    assert torch.all(valid[..., 2:] == 1)


def test_forward_backward_consistency_mask():
    forward = torch.zeros(1, 2, 4, 6)
    backward = torch.zeros_like(forward)
    mask = temporal.forward_backward_consistency_mask(forward, backward)
    assert torch.all(mask == 1)

    backward[:, 0] = 4.0
    mask = temporal.forward_backward_consistency_mask(
        forward, backward, alpha=0.0, beta=0.1
    )
    assert torch.all(mask == 0)


def test_rigid_flow_is_zero_for_identical_camera_and_pose():
    depth = torch.full((1, 1, 4, 6), 5.0)
    intrinsic = torch.eye(4).unsqueeze(0)
    intrinsic[:, 0, 0] = 4.0
    intrinsic[:, 1, 1] = 4.0
    intrinsic[:, 0, 2] = 2.5
    intrinsic[:, 1, 2] = 1.5
    identity = torch.eye(4).unsqueeze(0)
    post_rot = torch.eye(3).unsqueeze(0)
    post_tran = torch.zeros(1, 3)
    flow, valid = temporal.rigid_flow_from_depth(
        depth,
        intrinsic,
        identity,
        post_rot,
        post_tran,
        intrinsic,
        identity,
        post_rot,
        post_tran,
        identity,
        identity,
    )
    torch.testing.assert_close(flow, torch.zeros_like(flow), atol=1e-5, rtol=0)
    assert torch.all(valid == 1)


def test_pose_volume_identity():
    volume = torch.randn(1, 3, 5, 4, 3)
    pose = torch.eye(4).unsqueeze(0)
    warped, valid = temporal.warp_volume_to_current(
        volume, pose, pose, [0, 0, 0, 5, 4, 3]
    )
    torch.testing.assert_close(warped, volume, atol=1e-5, rtol=1e-5)
    assert torch.all(valid == 1)


def test_known_pose_translation_moves_volume_one_voxel():
    volume = torch.zeros(1, 1, 5, 3, 3)
    volume[0, 0, 3, 1, 1] = 1.0
    history_pose = torch.eye(4).unsqueeze(0)
    current_pose = torch.eye(4).unsqueeze(0)
    current_pose[:, 0, 3] = 1.0
    warped, _ = temporal.warp_volume_to_current(
        volume, current_pose, history_pose, [0, 0, 0, 5, 3, 3]
    )
    peak = torch.nonzero(warped[0, 0] == warped.max(), as_tuple=False)[0]
    assert peak.tolist() == [2, 1, 1]


def test_no_history_and_zero_gate_match_single_frame_exactly():
    current_2d = torch.randn(2, 1, 8, 4, 5)
    fuser_2d = temporal.TemporalFeatureFusion2D(8, residual_init=0.0)
    output, _ = fuser_2d(current_2d, None, None)
    assert torch.equal(output, current_2d)

    history_2d = torch.randn(2, 3, 1, 8, 4, 5)
    valid_2d = torch.ones(2, 3, 1, 1, 4, 5)
    output, _ = fuser_2d(current_2d, history_2d, valid_2d)
    assert torch.equal(output, current_2d)

    current_3d = torch.randn(2, 8, 4, 3, 2)
    history_3d = torch.randn(2, 3, 8, 4, 3, 2)
    valid_3d = torch.ones(2, 3, 1, 4, 3, 2)
    fuser_3d = temporal.TemporalVolumeFusion(8, residual_init=0.0)
    output, _ = fuser_3d(current_3d, history_3d, valid_3d)
    assert torch.equal(output, current_3d)


def test_invalid_history_is_ignored_after_gate_opens():
    current = torch.randn(1, 1, 8, 3, 4)
    history = torch.randn(1, 2, 1, 8, 3, 4) * 100
    valid = torch.zeros(1, 2, 1, 1, 3, 4)
    fuser = temporal.TemporalFeatureFusion2D(8, residual_init=1.0)
    output, _ = fuser(current, history, valid)
    torch.testing.assert_close(output, current)


def test_fusion_has_finite_backward_and_gate_gradient():
    current = torch.randn(2, 1, 8, 3, 4, requires_grad=True)
    history = torch.randn(2, 2, 1, 8, 3, 4, requires_grad=True)
    valid = torch.ones(2, 2, 1, 1, 3, 4)
    fuser = temporal.TemporalFeatureFusion2D(8, residual_init=0.0)
    output, _ = fuser(current, history, valid)
    output.square().mean().backward()
    assert torch.isfinite(output).all()
    assert torch.isfinite(current.grad).all()
    assert fuser.residual_gate.grad is not None
    assert torch.isfinite(fuser.residual_gate.grad)


def test_causal_history_order_stride_and_boundary():
    frame_ids = ['000000', '000001', '000002', '000003', '000004']
    assert temporal_data.causal_history_positions(frame_ids, 4, 3, 1) == [3, 2, 1]
    assert temporal_data.causal_history_positions(frame_ids, 4, 2, 2) == [2, 0]
    assert temporal_data.causal_history_positions(frame_ids, 1, 3, 1) == []

    missing_frame_ids = ['000000', '000001', '000003', '000004']
    assert temporal_data.causal_history_positions(missing_frame_ids, 3, 2, 1) == []
