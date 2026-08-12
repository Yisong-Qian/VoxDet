import os
import glob
import numpy as np
from mmdet.datasets import DATASETS
from torch.utils.data import Dataset
from mmdet.datasets.pipelines import Compose
from .temporal_utils import causal_history_positions

@DATASETS.register_module()
class SemanticKITTIDataset(Dataset):
    def __init__(
        self,
        data_root,
        stereo_depth_root,
        ann_file,
        pipeline,
        split,
        camera_used,
        occ_size,
        pc_range,
        test_mode=False,
        load_continuous=False,
        mini_split=False,
        history=0,
        history_stride=1,
        history_unit='samples',
        flow_root=None,
        flow_backward_root=None,
    ):
        super().__init__()

        self.load_continuous = load_continuous
        self.history = max(0, int(history))
        self.history_stride = max(1, int(history_stride))
        if history_unit not in ('samples', 'frames'):
            raise ValueError("history_unit must be 'samples' or 'frames'")
        self.history_unit = history_unit
        self.flow_root = flow_root
        self.flow_backward_root = flow_backward_root
        if mini_split: # for debug usage
            self.splits = {
                "train": ["00"],
                "val": ["08"],
                "test": ["08"],
                "test_submit": ["11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21"],
            }
        else:
            self.splits = {
                "train": ["00", "01", "02", "03", "04", "05", "06", "07", "09", "10"],
                "val": ["08"],
                "test": ["08"],
                "test_submit": ["11", "12", "13", "14", "15", "16", "17", "18", "19", "20", "21"],
            }            

        self.sequences = self.splits[split]

        self.data_root = data_root
        self.stereo_depth_root = stereo_depth_root
        self.ann_file = ann_file
        self.test_mode = test_mode
        self.data_infos = self.load_annotations(self.ann_file)

        self.occ_size = occ_size
        self.pc_range = pc_range
        self.camera_map = {'left': '2', 'right': '3'}
        self.camera_used = [self.camera_map[camera] for camera in camera_used]

        if pipeline is not None:
            self.pipeline = Compose(pipeline)
        self._set_group_flag()

    def __len__(self):
        return len(self.data_infos)
    
    def prepare_train_data(self, index):
        """
        Training data preparation.
        Args:
            index (int): Index for accessing the target data.
        Returns:
            dict: Training data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        if input_dict is None:
            print('found None in training data')
            return None
        
        example = self.pipeline(input_dict)
        return example
    
    def prepare_test_data(self, index):
        """
        Training data preparation.
        Args:
            index (int): Index for accessing the target data.
        Returns:
            dict: Training data dict of the corresponding index.
        """
        input_dict = self.get_data_info(index)
        if input_dict is None:
            print('found None in training data')
            return None
        
        example = self.pipeline(input_dict)
        return example
    
    def __getitem__(self, idx):
        if self.test_mode:
            return self.prepare_test_data(idx)
        while True:
            data = self.prepare_train_data(idx)
            if data is None:
                idx = self._rand_another(idx)
                continue

            return data
    
    def get_data_info(self, index):
        info = self.data_infos[index]
        '''
        sample info includes the following:
            "img_2_path": img_2_path,
            "img_3_path": img_3_path,
            "sequence": sequence,
            "P2": P2,
            "P3": P3,
            "T_velo_2_cam": T_velo_2_cam,
            "proj_matrix_2": proj_matrix_2,
            "proj_matrix_3": proj_matrix_3,
            "voxel_path": voxel_path,
        '''

        input_dict = dict(
            occ_size = np.array(self.occ_size),
            pc_range = np.array(self.pc_range),
            sequence = info['sequence'],
            frame_id = info['frame_id'],
        )
        pose = info.get('pose', None)
        if pose is not None:
            input_dict['T_w_t'] = pose
            input_dict['lidar2global'] = pose

        # load images, intrins, extrins, voxels
        image_paths = []
        lidar2cam_rts = []
        lidar2img_rts = []
        cam_intrinsics = []

        for cam_type in self.camera_used:
            image_paths.append(info['img_{}_path'.format(int(cam_type))])
            lidar2img_rts.append(info['proj_matrix_{}'.format(int(cam_type))])
            cam_intrinsics.append(info['P{}'.format(int(cam_type))])
            lidar2cam_rts.append(info['T_velo_2_cam'])
        
        focal_length = info['P2'][0, 0]
        baseline = self.dynamic_baseline(info)

        input_dict.update(
            dict(
                img_filename=image_paths,
                lidar2img=lidar2img_rts,
                cam_intrinsic=cam_intrinsics,
                lidar2cam=lidar2cam_rts,
                focal_length=focal_length,
                baseline=baseline
            ))
        input_dict['stereo_depth_path'] = info['stereo_depth_path']

        if self.history > 0:
            # history image paths (aligned with left/right cameras)
            history_imgs_left = info.get("history_img_paths_left", [])
            history_imgs_right = info.get("history_img_paths_right", [])
            history_voxel_paths = info.get("history_voxel_paths", [])
            history_filenames = []
            for left, right in zip(history_imgs_left, history_imgs_right):
                cams = []
                if '2' in self.camera_used:
                    cams.append(left)
                if '3' in self.camera_used:
                    cams.append(right)
                history_filenames.append(cams)
            input_dict['history_img_filename'] = history_filenames
            input_dict['flow_paths'] = info.get("flow_paths", [])
            input_dict['flow_backward_paths'] = info.get("flow_backward_paths", [])
            history_poses = info.get("history_poses", [])
            history_stereo_depth_paths = info.get("history_stereo_depth_paths", [])
            if history_poses and all(pose is not None for pose in history_poses):
                input_dict['history_poses'] = np.stack(history_poses).astype(np.float32)
            input_dict['history_stereo_depth_paths'] = history_stereo_depth_paths
            if len(history_poses) > 0 and history_poses[0] is not None:
                input_dict['T_w_tm1'] = history_poses[0]
                input_dict['lidar2global_tm1'] = history_poses[0]
            if history_voxel_paths and all(path is not None for path in history_voxel_paths):
                input_dict['history_gt_occ'] = self.get_history_ann_info(history_voxel_paths)

        # gt_occ is None for test-set
        input_dict['gt_occ'] = self.get_ann_info(index, key='voxel_path')

        return input_dict
    
    def load_annotations(self, ann_file=None):
        scans = []
        seq_to_indices = {}
        sequence_poses = {}
        for sequence in self.sequences:
            calib = self.read_calib(
                os.path.join(self.data_root, "sequences", sequence, "calib.txt")
            )
            P2 = calib["P2"]
            P3 = calib["P3"]
            T_velo_2_cam = calib["Tr"]
            proj_matrix_2 = P2 @ T_velo_2_cam
            proj_matrix_3 = P3 @ T_velo_2_cam
            pose_path = os.path.join(self.data_root, "sequences", sequence, "poses.txt")
            poses = self.read_poses(pose_path, T_velo_2_cam)
            sequence_poses[sequence] = poses

            voxel_base_path = os.path.join(self.ann_file, sequence)
            img_base_path = os.path.join(self.data_root, "sequences", sequence)
                        
            if self.load_continuous:
                id_base_path = os.path.join(self.data_root, "sequences", sequence, 'image_2', '*.png')
            else:
                id_base_path = os.path.join(self.data_root, "sequences", sequence, 'voxels', '*.bin')
            
            for id_path in sorted(glob.glob(id_base_path)):
                img_id = id_path.split("/")[-1].split(".")[0]
                img_2_path = os.path.join(img_base_path, 'image_2', img_id + '.png')
                img_3_path = os.path.join(img_base_path, 'image_3', img_id + '.png')
                voxel_path = os.path.join(voxel_base_path, img_id + '_1_1.npy')
                stereo_depth_path = os.path.join(self.stereo_depth_root, "sequences", sequence, img_id + '.npy')
                
                # for sweep demo or test submission
                if not os.path.exists(voxel_path):
                    voxel_path = None
                
                
                pose = None
                if poses is not None:
                    pose_idx = int(img_id)
                    if pose_idx < len(poses):
                        pose = poses[pose_idx]

                scans.append(
                    {   "img_2_path": img_2_path,
                        "img_3_path": img_3_path,
                        "sequence": sequence,
                        "frame_id": img_id,
                        "P2": P2,
                        "P3": P3,
                        "T_velo_2_cam": T_velo_2_cam,
                        "proj_matrix_2": proj_matrix_2,
                        "proj_matrix_3": proj_matrix_3,
                        "voxel_path": voxel_path,
                        "stereo_depth_path": stereo_depth_path,
                        "pose": pose,
                    })
                seq_to_indices.setdefault(sequence, []).append(len(scans) - 1)

        if self.history > 0:
            # attach history frame paths and flow files
            valid_indices = []
            for sequence, indices in seq_to_indices.items():
                poses = sequence_poses.get(sequence)
                for pos, idx in enumerate(indices):
                    history_left = []
                    history_right = []
                    flow_paths = []
                    flow_backward_paths = []
                    history_poses = []
                    history_stereo_depth_paths = []
                    history_voxel_paths = []
                    if self.history_unit == 'samples':
                        history_positions = [
                            pos - h * self.history_stride
                            for h in range(1, self.history + 1)
                            if pos - h * self.history_stride >= 0
                        ]
                        history_scans = [scans[indices[p]] for p in history_positions]
                    else:
                        current_frame = int(scans[idx]['frame_id'])
                        history_frame_ids = causal_history_positions(
                            range(len(poses)) if poses is not None else [],
                            current_frame,
                            self.history,
                            self.history_stride,
                        ) if poses is not None and current_frame < len(poses) else []
                        history_scans = []
                        for history_frame in history_frame_ids:
                            frame_id = '{:06d}'.format(history_frame)
                            image_2_path = os.path.join(
                                self.data_root, 'sequences', sequence, 'image_2', frame_id + '.png'
                            )
                            image_3_path = os.path.join(
                                self.data_root, 'sequences', sequence, 'image_3', frame_id + '.png'
                            )
                            depth_path = os.path.join(
                                self.stereo_depth_root, 'sequences', sequence, frame_id + '.npy'
                            )
                            pose = poses[history_frame] if poses is not None and history_frame < len(poses) else None
                            voxel_path = os.path.join(
                                self.ann_file, sequence, frame_id + '_1_1.npy'
                            )
                            if not os.path.isfile(voxel_path):
                                voxel_path = None
                            if not (
                                os.path.isfile(image_2_path)
                                and os.path.isfile(image_3_path)
                                and os.path.isfile(depth_path)
                                and pose is not None
                            ):
                                continue
                            history_scans.append(dict(
                                img_2_path=image_2_path,
                                img_3_path=image_3_path,
                                frame_id=frame_id,
                                stereo_depth_path=depth_path,
                                pose=pose,
                                voxel_path=voxel_path,
                            ))

                    for h, prev_scan in enumerate(history_scans, start=1):
                        history_left.append(prev_scan["img_2_path"])
                        history_right.append(prev_scan["img_3_path"])
                        history_poses.append(prev_scan.get("pose", None))
                        history_stereo_depth_paths.append(prev_scan["stereo_depth_path"])
                        history_voxel_paths.append(prev_scan.get("voxel_path", None))
                        if self.flow_root is not None:
                            cur_frame_id = scans[idx]["frame_id"]
                            offset = h * self.history_stride
                            flow_path = os.path.join(self.flow_root, sequence, f"{cur_frame_id}_t-{offset:02d}.npy")
                            flow_paths.append(flow_path if os.path.exists(flow_path) else None)
                        else:
                            flow_paths.append(None)
                        if self.flow_backward_root is not None:
                            cur_frame_id = scans[idx]["frame_id"]
                            offset = h * self.history_stride
                            backward_path = os.path.join(
                                self.flow_backward_root,
                                sequence,
                                f"{cur_frame_id}_t-{offset:02d}.npy",
                            )
                            flow_backward_paths.append(
                                backward_path if os.path.exists(backward_path) else None
                            )
                        else:
                            flow_backward_paths.append(None)
                    scans[idx]["history_img_paths_left"] = history_left
                    scans[idx]["history_img_paths_right"] = history_right
                    scans[idx]["flow_paths"] = flow_paths
                    scans[idx]["flow_backward_paths"] = flow_backward_paths
                    scans[idx]["history_poses"] = history_poses
                    scans[idx]["history_stereo_depth_paths"] = history_stereo_depth_paths
                    scans[idx]["history_voxel_paths"] = history_voxel_paths
                    if len(history_left) == self.history:
                        valid_indices.append(idx)

            # keep only samples with sufficient history
            scans = [scans[i] for i in valid_indices]

        return scans  # return to self.data_infos
    
    def get_ann_info(self, index, key='voxel_path'):
        info = self.data_infos[index][key]
        return None if info is None else np.load(info)

    def get_history_ann_info(self, voxel_paths):
        if voxel_paths is None:
            return None
        occ_list = []
        for path in voxel_paths:
            if path is None:
                occ_list.append(None)
            else:
                occ_list.append(np.load(path))
        return occ_list
    
    @staticmethod
    def read_calib(calib_path):
        """calib.txt: Calibration data for the cameras: P0/P1 are the 3x4 projection
            matrices after rectification. Here P0 denotes the left and P1 denotes the
            right camera. Tr transforms a point from velodyne coordinates into the
            left rectified camera coordinate system. In order to map a point X from the
            velodyne scanner to a point x in the i'th image plane, you thus have to
            transform it like:
            x = Pi * Tr * X
            - 'image_00': left rectified grayscale image sequence
            - 'image_01': right rectified grayscale image sequence
            - 'image_02': left rectified color image sequence
            - 'image_03': right rectified color image sequence
        """
        calib_all = {}
        with open(calib_path, "r") as f:
            for line in f.readlines():
                if line == "\n":
                    break
                key, value = line.split(":", 1)
                calib_all[key] = np.array([float(x) for x in value.split()])

        # reshape matrices
        calib_out = {}
        calib_out["P2"] = np.identity(4)  # 4x4 matrix
        calib_out["P3"] = np.identity(4)  # 4x4 matrix
        calib_out["P2"][:3, :4] = calib_all["P2"].reshape(3, 4)
        calib_out["P3"][:3, :4] = calib_all["P3"].reshape(3, 4)
        calib_out["Tr"] = np.identity(4)  # 4x4 matrix
        calib_out["Tr"][:3, :4] = calib_all["Tr"].reshape(3, 4) 
        
        return calib_out

    @staticmethod
    def read_poses(pose_path, Tr=None):
        if pose_path is None or (not os.path.exists(pose_path)):
            return None
        poses = []
        Tr_mat = Tr if Tr is not None else np.eye(4)
        with open(pose_path, "r") as f:
            for line in f.readlines():
                line = line.strip()
                if not line:
                    continue
                values = np.fromstring(line, sep=" ")
                if values.shape[0] != 12:
                    continue
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :4] = values.reshape(3, 4)
                pose = pose @ Tr_mat
                poses.append(pose.astype(np.float32))
        return poses
    
    def _rand_another(self, idx):
        """Randomly get another item with the same flag.

        Returns:
            int: Another index of item with the same flag.
        """
        pool = np.where(self.flag == self.flag[idx])[0]
        return np.random.choice(pool)
    
    def _set_group_flag(self):
        """Set flag according to image aspect ratio.

        Images with aspect ratio greater than 1 will be set as group 1,
        otherwise group 0. In 3D datasets, they are all the same, thus are all
        zeros.
        """
        self.flag = np.zeros(len(self), dtype=np.uint8)
    
    def dynamic_baseline(self, infos):
        P3 = infos['P3']
        P2 = infos['P2']
        baseline = P3[0,3]/(-P3[0,0]) - P2[0,3]/(-P2[0,0])
        return baseline
