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
    def __init__(self, dataset_root, train=True):
        
        self.train = train
        self.crop_size = 256
        self.mag_norm = 147 # the max magnitude of training dataset
        if train:
            self.transform = transforms.Compose([RandomCrop(self.crop_size, self.crop_size), Normalize(self.mag_norm), ToTensor()])
            self.blur_img_path_list = []
            self.blur_cond_path_list = []
            video_list = sorted(os.listdir(dataset_root))
            for video in video_list:
                file_folder = os.path.join(dataset_root, video, 'blur_img')
                file_list = sorted(os.listdir(file_folder))
                for i in range(len(file_list)):
                    if i-2 >= 0 and i+2 < len(file_list):
                        self.blur_img_path_list.append([os.path.join(file_folder, file_list[j]) for j in range(i-2, i+3)])
                        self.blur_cond_path_list.append(os.path.join(file_folder.replace('blur_img', 'blur_cond'), file_list[i].replace('png', 'npy')))
            
        else:
            self.transform = transforms.Compose([Normalize(self.mag_norm), ToTensor()])
            self.blur_img_path_list = []
            video_list = sorted(os.listdir(dataset_root))
            for video in video_list:
                file_folder = os.path.join(dataset_root, video, 'Blur/RGB')
                file_list = sorted(os.listdir(file_folder))
                for i in range(len(file_list)):
                    if i-2 >= 0 and i+2 < len(file_list):
                        self.blur_img_path_list.append([os.path.join(file_folder, file_list[j]) for j in range(i-2, i+3)])

                
    def __len__(self):
        return len(self.blur_img_path_list)

    def __getitem__(self,idx):
        if self.train:
            blur_imgs = [cv2.imread(self.blur_img_path_list[idx][i]).astype(np.float32) for i in range(5)]
            blur_cond = np.load(self.blur_cond_path_list[idx]).transpose((1, 2, 0)) # (3, H, W) -> (H, W, 3)

            sample = {
                'blur_img': blur_imgs,
                'blur_cond': blur_cond
            }
            self.transform(sample)
            return sample['blur_img'], sample['blur_cond']
        else:
            blur_imgs = [cv2.imread(self.blur_img_path_list[idx][i]).astype(np.float32) for i in range(5)]
            sample = {
                'blur_img': blur_imgs,
            }
            self.transform(sample)
            file_name = self.blur_img_path_list[idx][2].split('/')[-1]
            video_name = self.blur_img_path_list[idx][2].split('/')[-4]
            blur_img_path = self.blur_img_path_list[idx][2]

            return sample['blur_img'], video_name, file_name, blur_img_path
        
class BlurCondLossDataset(Dataset):
    def __init__(self, dataset_root):
        self.mag_norm = 147 # the max magnitude of training dataset
        self.transform = transforms.Compose([Normalize(self.mag_norm), ToTensor()])
        self.blur_img_path_list = []
        self.blur_cond_path_list = []
        video_list = sorted(os.listdir(dataset_root))
        for video in video_list:
            file_folder = os.path.join(dataset_root, video, 'blur_img')
            file_list = sorted(os.listdir(file_folder))
            for i in range(len(file_list)):
                if i-2 >= 0 and i+2 < len(file_list):
                    self.blur_img_path_list.append([os.path.join(file_folder, file_list[j]) for j in range(i-2, i+3)])
                    self.blur_cond_path_list.append(os.path.join(file_folder.replace('blur_img', 'blur_cond'), file_list[i].replace('png', 'npy')))
                
    def __len__(self):
        return len(self.blur_img_path_list)

    def __getitem__(self,idx):
        blur_imgs = [cv2.imread(self.blur_img_path_list[idx][i]).astype(np.float32) for i in range(5)]
        blur_cond = np.load(self.blur_cond_path_list[idx]).transpose((1, 2, 0)) # (3, H, W) -> (H, W, 3)

        sample = {
            'blur_img': blur_imgs,
            'blur_cond': blur_cond
        }
        self.transform(sample)
        return sample['blur_img'], sample['blur_cond']