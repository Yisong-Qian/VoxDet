import os
import mmcv
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from mmdet.datasets.builder import PIPELINES
from torchvision import transforms as TF
import torch.nn.functional as F
@PIPELINES.register_module()
class LoadMultiViewImageFromFiles(object):
    """Load multi channel images from a list of separate channel files.

    Expects results['img_filename'] to be a list of filenames.

    Args:
        to_float32 (bool): Whether to convert the img to float32.
            Defaults to False.
        color_type (str): Color type of the file. Defaults to 'unchanged'.
    """
    def __init__(self, 
            data_config,
            is_train=False,
            img_norm_cfg=None,
            load_stereo_depth=False,
            color_jitter=(0.4, 0.4, 0.4),
            load_flow=False
        ):
        super().__init__()

        self.is_train = is_train
        self.data_config = data_config
        self.img_norm_cfg = img_norm_cfg

        self.load_stereo_depth = load_stereo_depth
        self.load_flow = load_flow
        self.color_jitter = (
            transforms.ColorJitter(*color_jitter) if color_jitter else None
        )

        self.normalize_img = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.ToTensor = transforms.ToTensor()

    

    def get_rot(self,h):
        return torch.Tensor([
            [np.cos(h), np.sin(h)],
            [-np.sin(h), np.cos(h)],
        ])

    def sample_augmentation(self, H , W, flip=None, scale=None):
        fH, fW = self.data_config['input_size']
        
        if self.is_train:
            resize = float(fW)/float(W)
            resize += np.random.uniform(*self.data_config['resize'])
            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.random.uniform(*self.data_config['crop_h'])) * newH) - fH
            crop_w = int(np.random.uniform(0, max(0, newW - fW)))
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = self.data_config['flip'] and np.random.choice([0, 1])
            rotate = np.random.uniform(*self.data_config['rot'])

        else:
            resize = float(fW) / float(W)
            resize += self.data_config.get('resize_test', 0.0)
            if scale is not None:
                resize = scale

            resize_dims = (int(W * resize), int(H * resize))
            newW, newH = resize_dims
            crop_h = int((1 - np.mean(self.data_config['crop_h'])) * newH) - fH
            crop_w = int(max(0, newW - fW) / 2)
            crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            flip = False if flip is None else flip
            rotate = 0

        return resize, resize_dims, crop, flip, rotate

    def img_transform(self, img, post_rot, post_tran,
                      resize, resize_dims, crop,
                      flip, rotate):
        # adjust image
        img = self.img_transform_core(img, resize_dims, crop, flip, rotate)

        # post-homography transformation
        post_rot *= resize
        post_tran -= torch.Tensor(crop[:2])
        if flip:
            A = torch.Tensor([[-1, 0], [0, 1]])
            b = torch.Tensor([crop[2] - crop[0], 0])
            post_rot = A.matmul(post_rot)
            post_tran = A.matmul(post_tran) + b
        A = self.get_rot(rotate / 180 * np.pi)
        b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
        b = A.matmul(-b) + b
        post_rot = A.matmul(post_rot)
        post_tran = A.matmul(post_tran) + b

        return img, post_rot, post_tran

    def img_transform_core(self, img, resize_dims, crop, flip, rotate):
        # adjust image
        img = img.resize(resize_dims)
        img = img.crop(crop)
        if flip:
            img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        img = img.rotate(rotate)
        
        return img
    
    def flow_transform(self, flow, resize_dims, crop, flip, rotate, orig_size):
        """Apply the same spatial transforms on flow field."""
        scale_x = resize_dims[0] / orig_size[1]
        scale_y = resize_dims[1] / orig_size[0]
        flow = torch.from_numpy(flow).permute(2, 0, 1).unsqueeze(0).float()  # 1x2xHxW
        flow = F.interpolate(flow, size=resize_dims[::-1], mode='bilinear', align_corners=True)
        flow[:, 0] *= scale_x
        flow[:, 1] *= scale_y

        x0, y0, x1, y1 = crop
        flow = flow[:, :, y0:y1, x0:x1]

        if flip:
            flow = torch.flip(flow, dims=[3])
            flow[:, 0] = -flow[:, 0]

        if rotate != 0:
            theta = rotate / 180 * np.pi
            rot_mat = torch.tensor(
                [[np.cos(theta), -np.sin(theta)],
                 [np.sin(theta), np.cos(theta)]],
                dtype=flow.dtype,
                device=flow.device,
            )
            flow = transforms.functional.rotate(flow, angle=rotate, expand=False)
            vec = flow.permute(0, 2, 3, 1)
            vec = torch.matmul(vec, rot_mat.t())
            flow = vec.permute(0, 3, 1, 2)

        return flow.squeeze(0)

    def _transform_stereo_depth(self, stereo_depth_path, img_augs):
        if stereo_depth_path is None or not os.path.isfile(stereo_depth_path):
            raise FileNotFoundError(
                'stereo depth is required for every temporal frame: {}'.format(
                    stereo_depth_path
                )
            )
        stereo_depth = Image.fromarray(np.load(stereo_depth_path))
        _, resize_dims, crop, flip, rotate = img_augs
        stereo_depth = self.img_transform_core(
            stereo_depth,
            resize_dims=resize_dims,
            crop=crop,
            flip=flip,
            rotate=rotate,
        )
        return self.ToTensor(stereo_depth)

    def get_inputs(
        self,
        results,
        img_filenames,
        flip=None,
        scale=None,
        img_augs=None,
        color_jitter_states=None,
        record_results=True,
        load_stereo_depth=None,
    ):
        focal_length = results['focal_length']
        baseline = results['baseline']
        to_tensor = TF.ToTensor()
        data_lists = []
        raw_img_list = []
        sampled_jitter_states = []
        for i in range(len(img_filenames)):
            img_filename = img_filenames[i]
            img = Image.open(img_filename).convert('RGB')

            # perform image-view augmentation
            post_rot = torch.eye(2)
            post_trans = torch.zeros(2)

            if img_augs is None and i == 0:
                img_augs = self.sample_augmentation(H=img.height, W=img.width, flip=flip, scale=scale)
            resize, resize_dims, crop, flip, rotate = img_augs
            img, post_rot2, post_tran2 = self.img_transform(
                img, post_rot, post_trans, resize=resize, 
                resize_dims=resize_dims, crop=crop, flip=flip, rotate=rotate
            )

            # for convenience, make augmentation matrices 3x3
            post_tran = torch.zeros(3)
            post_rot = torch.eye(3)
            post_tran[:2] = post_tran2
            post_rot[:2, :2] = post_rot2

            # intrins
            intrin = torch.Tensor(results['cam_intrinsic'][i])

            # extrins
            lidar2cam = torch.Tensor(results['lidar2cam'][i])
            cam2lidar = lidar2cam.inverse()
            rot = cam2lidar[:3, :3]
            tran = cam2lidar[:3, 3]

            # output
            canvas = np.array(img)

            if self.color_jitter and self.is_train:
                # Current-frame jitter consumes the RNG exactly as the original
                # single-frame loader did.  Histories replay the captured
                # per-camera RNG state inside a fork, preserving both baseline
                # reproducibility and clip-consistent colour augmentation.
                if color_jitter_states is None:
                    sampled_jitter_states.append(torch.get_rng_state().clone())
                    img = self.color_jitter(img)
                else:
                    with torch.random.fork_rng(devices=[]):
                        torch.set_rng_state(color_jitter_states[i])
                        img = self.color_jitter(img)
            
            img_aux = to_tensor(img)
            img = self.normalize_img(img)

            result = [img, rot, tran, intrin, post_rot, post_tran, cam2lidar]
            result = [x[None] for x in result]

            data_lists.append(result)
            raw_img_list.append(canvas)
        
        should_load_depth = self.load_stereo_depth if load_stereo_depth is None else load_stereo_depth
        if should_load_depth:
            results['stereo_depth'] = self._transform_stereo_depth(
                results['stereo_depth_path'], img_augs
            )
        num = len(data_lists[0])
        result_list = []
        for i in range(num):
            result_list.append(torch.cat([x[i] for x in data_lists], dim=0))
        
        if record_results:
            results['focal_length'] = torch.as_tensor(focal_length, dtype=torch.float32)
            results['baseline'] = torch.as_tensor(baseline, dtype=torch.float32)
            results['raw_img'] = raw_img_list
            if sampled_jitter_states:
                results['_color_jitter_states'] = sampled_jitter_states

        return result_list, img_aux, img_augs

    def __call__(self, results):
        # current frame
        img_inputs, img_aux, img_augs = self.get_inputs(
            results,
            results['img_filename'],
        )
        results['img_inputs'], results['img_aux'] = img_inputs, img_aux
        # Private pipeline metadata used by auxiliary dense targets (for example
        # offline VGGT teacher predictions).  It is deliberately not collected
        # into a training batch.
        results['_img_augs'] = img_augs

        # history frames
        if 'history_img_filename' in results and len(results['history_img_filename']) > 0:
            history_inputs = []
            history_aux = []
            for hist_filenames in results['history_img_filename']:
                h_inputs, h_aux, _ = self.get_inputs(
                    results,
                    hist_filenames,
                    img_augs=img_augs,
                    color_jitter_states=results.get('_color_jitter_states'),
                    record_results=False,
                    load_stereo_depth=False,
                )
                history_inputs.append(h_inputs)
                history_aux.append(h_aux)
            # stack along history dimension
            history_inputs = [torch.stack([h[i] for h in history_inputs], dim=0) for i in range(len(history_inputs[0]))]
            history_aux = torch.stack(history_aux, dim=0)
            results['history_img_inputs'] = history_inputs
            results['history_img_aux'] = history_aux
            if self.load_stereo_depth:
                depth_paths = results.get('history_stereo_depth_paths', [])
                if len(depth_paths) != len(history_inputs[0]):
                    raise ValueError(
                        'history stereo depth count ({}) does not match history frame count ({})'.format(
                            len(depth_paths), len(history_inputs[0])
                        )
                    )
                results['history_stereo_depth'] = torch.stack(
                    [self._transform_stereo_depth(path, img_augs) for path in depth_paths],
                    dim=0,
                )

        # load precomputed flow (one per history step)
        if self.load_flow and 'flow_paths' in results:
            resize, resize_dims, crop, flip, rotate = img_augs
            out_h = crop[3] - crop[1]
            out_w = crop[2] - crop[0]

            def load_flow_sequence(paths):
                if not paths or not any(
                    path is not None and os.path.exists(path) for path in paths
                ):
                    return None, None
                flows = []
                valid = []
                for flow_path in paths:
                    if flow_path is None or not os.path.exists(flow_path):
                        flows.append(torch.zeros((2, out_h, out_w)))
                        valid.append(torch.zeros((1, out_h, out_w)))
                        continue
                    flow = np.load(flow_path)
                    finite = np.isfinite(flow).all(axis=-1)
                    flow = np.nan_to_num(flow, copy=False)
                    flow_t = self.flow_transform(
                        flow,
                        resize_dims,
                        crop,
                        flip,
                        rotate,
                        orig_size=flow.shape[:2],
                    )
                    valid_t = torch.from_numpy(finite).unsqueeze(0).unsqueeze(0).float()
                    valid_t = F.interpolate(
                        valid_t, size=resize_dims[::-1], mode='nearest'
                    )
                    x0, y0, x1, y1 = crop
                    valid_t = valid_t[:, :, y0:y1, x0:x1]
                    if flip:
                        valid_t = torch.flip(valid_t, dims=[3])
                    if rotate != 0:
                        valid_t = transforms.functional.rotate(
                            valid_t, angle=rotate, expand=False
                        )
                    valid_t = valid_t[0]
                    flows.append(flow_t)
                    valid.append((valid_t > 0.999).float())
                if not flows:
                    return None, None
                return torch.stack(flows, dim=0), torch.stack(valid, dim=0)

            img_flow, flow_valid = load_flow_sequence(results['flow_paths'])
            if img_flow is not None:
                results['img_flow'] = img_flow
                results['img_flow_valid'] = flow_valid
            backward_flow, backward_valid = load_flow_sequence(
                results.get('flow_backward_paths', [])
            )
            if backward_flow is not None:
                results['img_flow_backward'] = backward_flow
                results['img_flow_backward_valid'] = backward_valid

        return results
