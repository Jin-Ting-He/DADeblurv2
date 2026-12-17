from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import os
import numpy as np
import matplotlib.pyplot as plt
import random
import cv2


class RandomCrop(object):
    def __init__(self, Hsize, Wsize):
        super(RandomCrop, self).__init__()
        self.Hsize = Hsize
        self.Wsize = Wsize

    def __call__(self, data):
        H, W, C = np.shape(list(data['blur_cond']))
        h, w = self.Hsize, self.Wsize

        top = random.randint(0, H - h)
        left = random.randint(0, W - w)
        for key in data.keys():
            if key == 'blur_img':
                data[key] = [img[top:top + h, left:left + w].copy() for img in data[key]]
            else:
                data[key] = data[key][top:top + h, left:left + w].copy()

        return data

class Normalize(object):
    def __init__(self, mag_norm, ZeroToOne=True):
        super(Normalize, self).__init__()
        self.ZeroToOne = ZeroToOne
        self.num = 0 if ZeroToOne else 0.5
        self.mag_norm = mag_norm

    def __call__(self, data):
        for key in data.keys():
            if key == 'blur_cond':
                data[key][:, :, 2] = (data[key][:, :, 2] / self.mag_norm - self.num).copy()
            else:
                # images
                data[key] = [((img / 255) - self.num).copy() for img in data[key]]
        return data

class ToTensor(object):
    def __call__(self, data):
        for key in data.keys():
            if key == 'blur_img':
                data[key] = [torch.from_numpy(img.transpose((2, 0, 1))).clone() for img in data[key]]
                data[key] = torch.concat(data[key], dim=0)  # Stack the list of tensors into a single tensor
            else: # (H, W, C) -> (C, H, W)
                data[key] = torch.from_numpy(data[key].transpose((2, 0, 1))).clone()
        return data

class Resize(object):
    def __init__(self, size):
        if isinstance(size, int):
            self.size = (size, size)
        elif isinstance(size, tuple):
            self.size = size
        else:
            raise RuntimeError("resize error")

    def __call__(self, data):
        data['blur_img'] = data['blur_img'].resize(self.size, resample=Image.BILINEAR).copy()
        return data


class BlurCondDataset(Dataset):
    def __init__(self, dataset_root):
        self.mag_norm = 147 # the max magnitude of training dataset
        self.transform = transforms.Compose([Normalize(self.mag_norm), ToTensor()])
        self.cond_video_path_list = []
        root_path = os.path.join(dataset_root, "cond")
        video_list = sorted(os.listdir(root_path))
        print(f"Video List: {video_list}")
        for video in video_list:
            video_folder_path = os.path.join(root_path, video)
            self.cond_video_path_list.append(video_folder_path)
        print(f"Total Videos: {len(self.cond_video_path_list)}")
                
    def __len__(self):
        return len(self.cond_video_path_list)

    def __getitem__(self, idx):
        video_folder_path = self.cond_video_path_list[idx]
        videos = {"blur_conds": [], "video_name": os.path.basename(video_folder_path), "file_names": []}
        for blur_cond_file in sorted(os.listdir(video_folder_path)):
            blur_cond_path = os.path.join(video_folder_path, blur_cond_file)
            blur_cond = np.load(blur_cond_path).transpose((1, 2, 0)) # (3, H, W) -> (H, W, 3)

            sample = {
                'blur_cond': blur_cond
            }
            self.transform(sample)
            videos['blur_conds'].append(sample['blur_cond'][2])
            videos['file_names'].append(blur_cond_file)

        return videos['video_name'], videos['file_names'], videos['blur_conds']
