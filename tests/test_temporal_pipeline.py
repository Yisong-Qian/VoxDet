from pathlib import Path

import numpy as np
import torch
from PIL import Image

from mmdet3d_plugin.datasets.pipelines.loading_multiview_imgs import (
    LoadMultiViewImageFromFiles,
)


def test_clip_shares_image_augmentation_and_uses_own_depth(tmp_path):
    image_path = Path(tmp_path) / 'image.png'
    pixels = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    Image.fromarray(pixels).save(str(image_path))

    depth_paths = []
    for index, value in enumerate((1.0, 2.0, 3.0)):
        path = Path(tmp_path) / 'depth_{}.npy'.format(index)
        np.save(str(path), np.full((8, 12), value, dtype=np.float32))
        depth_paths.append(str(path))

    identity = np.eye(4, dtype=np.float32)
    results = {
        'img_filename': [str(image_path)],
        'history_img_filename': [[str(image_path)], [str(image_path)]],
        'cam_intrinsic': [identity],
        'lidar2cam': [identity],
        'focal_length': 10.0,
        'baseline': 0.54,
        'stereo_depth_path': depth_paths[0],
        'history_stereo_depth_paths': depth_paths[1:],
    }
    loader = LoadMultiViewImageFromFiles(
        data_config={
            'input_size': (8, 12),
            'resize': (0.0, 0.0),
            'crop_h': (0.0, 0.0),
            'flip': False,
            'rot': (0.0, 0.0),
        },
        is_train=True,
        load_stereo_depth=True,
        color_jitter=(0.4, 0.4, 0.4),
    )
    output = loader(results)

    current = output['img_inputs'][0][0]
    histories = output['history_img_inputs'][0][:, 0]
    assert torch.equal(histories[0], current)
    assert torch.equal(histories[1], current)
    torch.testing.assert_close(
        output['history_stereo_depth'][:, 0].mean(dim=(-2, -1)),
        torch.tensor([2.0, 3.0]),
    )
    torch.testing.assert_close(
        output['stereo_depth'].mean(), torch.tensor(1.0)
    )


def test_adding_history_does_not_change_current_augmentation_rng(tmp_path):
    image_path = Path(tmp_path) / 'image.png'
    Image.fromarray(
        np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
    ).save(str(image_path))
    depth_path = Path(tmp_path) / 'depth.npy'
    np.save(str(depth_path), np.ones((8, 12), dtype=np.float32))
    identity = np.eye(4, dtype=np.float32)

    def make_results(with_history):
        result = {
            'img_filename': [str(image_path)],
            'cam_intrinsic': [identity],
            'lidar2cam': [identity],
            'focal_length': 10.0,
            'baseline': 0.54,
            'stereo_depth_path': str(depth_path),
        }
        if with_history:
            result['history_img_filename'] = [[str(image_path)]]
            result['history_stereo_depth_paths'] = [str(depth_path)]
        return result

    loader = LoadMultiViewImageFromFiles(
        data_config={
            'input_size': (8, 12),
            'resize': (0.0, 0.0),
            'crop_h': (0.0, 0.0),
            'flip': False,
            'rot': (0.0, 0.0),
        },
        is_train=True,
        load_stereo_depth=True,
        color_jitter=(0.4, 0.4, 0.4),
    )

    torch.manual_seed(42)
    np.random.seed(42)
    single = loader(make_results(False))
    single_rng = torch.get_rng_state()
    torch.manual_seed(42)
    np.random.seed(42)
    temporal_output = loader(make_results(True))
    temporal_rng = torch.get_rng_state()

    assert torch.equal(single['img_inputs'][0], temporal_output['img_inputs'][0])
    assert torch.equal(single_rng, temporal_rng)
