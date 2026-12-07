"""Unlabeled Livox frame dataset for 3D-DINO self-supervised adaptation.

Frames are .npy float32 (N, 4) point clouds in the leveled lidar frame,
exported from field bags with the deployment preprocessing already applied
(ground calibration -> 0.2 s accumulation -> ground removal), so the training
input distribution matches what the detector sees at runtime.

Layout:
    <DATA_PATH>/points/<frame_id>.npy
    <DATA_PATH>/train.txt            # one frame_id per line

The DINO training loop only consumes `points` per sample (views are generated
and voxelized inside the loop), so this dataset skips gt/augmentor handling
entirely (DatasetTemplate.prepare_data asserts gt_boxes when training, hence
the manual encoder/processor pipeline here).
"""
import numpy as np

from .dataset import DatasetTemplate


class LivoxDinoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names,
                         training=training, root_path=root_path, logger=logger)
        split = self.dataset_cfg.DATA_SPLIT['train' if training else 'test']
        split_file = self.root_path / f'{split}.txt'
        assert split_file.exists(), f'missing split file: {split_file}'
        self.frame_ids = [ln.strip() for ln in open(split_file) if ln.strip()]
        if logger is not None:
            logger.info(f'LivoxDinoDataset[{split}]: {len(self.frame_ids)} frames '
                        f'from {self.root_path}')

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, index):
        fid = self.frame_ids[index]
        points = np.load(self.root_path / 'points' / f'{fid}.npy').astype(np.float32)
        data_dict = {'points': points, 'frame_id': fid, 'use_lead_xyz': True}
        data_dict = self.point_feature_encoder.forward(data_dict)
        data_dict = self.data_processor.forward(data_dict=data_dict)
        return data_dict
