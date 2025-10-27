# Copyright 2025 starVLA community. All rights reserved.
#
# Licensed under the MIT License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
#
#
#
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""
NuScenes dataset loader.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
import os
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import create_splits_scenes

class NuscenesDataset(Dataset):
    """
    NuScenes dataset.
    """
    def __init__(self, config):
        self.config = config
        self.is_placeholder = False
        try:
            self.nusc = NuScenes(version='v1.0-mini', dataroot=config.data_root_dir, verbose=True)
            self.scenes = create_splits_scenes()['mini_train']
            self.samples = self._get_samples()
        except (FileNotFoundError, AssertionError):
            print("Could not load NuScenes dataset. Using placeholder data instead.")
            self.is_placeholder = True
            self.num_samples = 100  # Placeholder for the actual number of samples

    def __len__(self):
        return len(self.samples) if not self.is_placeholder else self.num_samples

    def __getitem__(self, idx):
        if self.is_placeholder:
            # Generate placeholder data
            images = [Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)) for _ in range(6)]
            trajectory = np.random.randn(10, 2).astype(np.float32)  # T=10, (x, y)
        else:
            sample_token = self.samples[idx]
            sample = self.nusc.get('sample', sample_token)

            # Get camera images
            images = []
            cam_types = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
            for cam_type in cam_types:
                cam_token = sample['data'][cam_type]
                cam_data = self.nusc.get('sample_data', cam_token)
                image_path = os.path.join(self.nusc.dataroot, cam_data['filename'])
                images.append(Image.open(image_path))

            # Get future trajectory
            instance_token = self.nusc.get('sample_annotation', sample['anns'][0])['instance_token']
            future_poses = self._get_future_poses(sample_token, instance_token)
            trajectory = np.array([[pose['translation'][0], pose['translation'][1]] for pose in future_poses])

        return {
            "image": images,
            "lang": "Plan the future trajectory.",
            "action": trajectory,
        }

    def _get_samples(self):
        samples = []
        for scene_name in self.scenes:
            scene = self._get_scene_by_name(scene_name)
            sample_token = scene['first_sample_token']
            while sample_token:
                samples.append(sample_token)
                sample = self.nusc.get('sample', sample_token)
                sample_token = sample['next']
        return samples

    def _get_scene_by_name(self, name):
        for scene in self.nusc.scene:
            if scene['name'] == name:
                return scene
        return None

    def _get_future_poses(self, sample_token, instance_token, num_steps=10):
        future_poses = []
        current_sample = self.nusc.get('sample', sample_token)
        for _ in range(num_steps):
            next_sample_token = current_sample['next']
            if not next_sample_token:
                break

            next_sample = self.nusc.get('sample', next_sample_token)
            ann_token = self._get_ann_token(next_sample, instance_token)
            if not ann_token:
                break

            ann = self.nusc.get('sample_annotation', ann_token)
            future_poses.append(ann)
            current_sample = next_sample
        return future_poses

    def _get_ann_token(self, sample, instance_token):
        for ann_token in sample['anns']:
            ann = self.nusc.get('sample_annotation', ann_token)
            if ann['instance_token'] == instance_token:
                return ann_token
        return None

def get_nusc_dataset(config):
    """
    Returns a NuScenes dataset.
    """
    return NuscenesDataset(config)
