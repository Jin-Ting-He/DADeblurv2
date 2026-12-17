import os
import numpy as np
import torch
import time
import random
import argparse
import shutil
import cv2
from tqdm import tqdm
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image

from BOE.core.raft import RAFT
from BOE.core.utils.utils import *
from BOE.core.utils import flow_viz
  
max_magnitude = 0

class Normalize(object):
    def __init__(self, mag_norm=205, ZeroToOne=True):
        super(Normalize, self).__init__()
        self.ZeroToOne = ZeroToOne
        self.num = 0 if ZeroToOne else 0.5
        self.mag_norm = mag_norm

    def __call__(self, data):
        for key in data.keys():
            if key == 'blur_mag':
                # v2
                # data[key] = (data[key] / self.mag_norm).copy()
                # data[key][data[key] > 1] = 1
                # data[key] = (data[key] - self.num).copy()

                # v1
                data[key] = ((data[key] / self.mag_norm) - self.num).copy()
            else:
                data[key] = ((data[key] / 255) - self.num).copy()
        return data

class ToTensor(object):
    def __call__(self, data):
        for key in data.keys():
            if key == 'blur_img':
                data[key] = torch.from_numpy(data[key].transpose((2, 0, 1))).clone()
            else:
                data[key] = torch.from_numpy(data[key]).clone()
        return data


class DBCGMwithRealConditionDataset(Dataset):
    def __init__(self, image_dataset_root, condition_dataset_root):
        
        self.crop_size = 256
        self.mag_norm = 205 # the max magnitude of training dataset

        self.data_root = image_dataset_root
        self.video_list = sorted(os.listdir(image_dataset_root))

        self.condition_root = condition_dataset_root
        self.total_data = []
        self.generate_data()

    def get_file_list(self, video_name):
        # get file list based on condition
        cond_file = []
        img_file = []
        cond_path = os.path.join(self.condition_root, video_name)
        img_path = os.path.join(self.data_root, video_name, 'Sharp/RGB')
        for cond_name in sorted(os.listdir(cond_path)):
            cond_file.append(os.path.join(cond_path, cond_name))
            img_file.append(os.path.join(img_path, cond_name.replace('.npy', '.png')))
        return img_file, cond_file
    
    def generate_data(self):
        num_orientation_frames = 3
        num_magnitude_frames = 5

        orientation_offset = num_orientation_frames // 2
        magnitude_offset = num_magnitude_frames // 2
        for video in self.video_list:
            img_path_list, cond_path_list = self.get_file_list(video)
            assert len(img_path_list) == len(cond_path_list), f"Image {len(img_path_list)} and condition {len(cond_path_list)} file lists do not match for video {video}"

            for idx in range(1, len(img_path_list) - 1):
                frame_paths = []
                condition_paths = []
                file_name = img_path_list[idx].split('/')[-1]

                for i in range(-orientation_offset, orientation_offset + 1):
                    frame_paths.append(img_path_list[idx + i])
                for i in range(-magnitude_offset, magnitude_offset + 1):
                    # 前2和後2不動 (不足magnitude_offset的情況)
                    if not (idx + i < 0 or idx - i < 0 or idx + i >= len(img_path_list) or idx - i >= len(img_path_list)):
                        condition_paths.append(cond_path_list[idx + i])
                
                self.total_data.append({
                    'sharp_frame_paths': frame_paths,   # list: [t-1, t, t+1]
                    't_name': file_name,   # t
                    't_path': img_path_list[idx],
                    'real_condition_paths': condition_paths,
                    'video': video,
                    't_idx': idx,
                })

    
    def __len__(self):
        return len(self.total_data)

    def __getitem__(self, idx):

        sample = {}
        sample['sharp_images'] = self.load_images(self.total_data[idx]['sharp_frame_paths'])
        sample['real_condition'] = self.load_condition(self.total_data[idx]['real_condition_paths'])
        sample['file_name'] = self.total_data[idx]['t_name']
        sample['video_name'] = self.total_data[idx]['video']
        sample['t_sharp_path'] = self.total_data[idx]['t_path']

        return sample
    
    def load_images(self, paths):
        images = []
        for img_path in paths:

            img = self.load_sharp_image(img_path)
            images.append(img)
        images = torch.stack(images)
        return images
    
    def load_sharp_image(self, imfile):
        img = np.array(Image.open(imfile)).astype(np.uint8)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        return img[None]
    
    def load_condition(self, paths):
        conditions = []
        for cond_path in paths:
            cond = np.load(cond_path)
            conditions.append(cond)
        conditions = np.stack(conditions)
        return conditions
    

class GTforDBCGMwithRealCondition():
    def __init__(self, args):
        self.output_folder = args.gt_output_path
        self.infer_data = DBCGMwithRealConditionDataset(
            image_dataset_root=args.infer_dataset_path,
            condition_dataset_root=args.real_condition_dataset_path
        )

        self.video_list = sorted(os.listdir(args.infer_dataset_path))
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # RAFT initialization
        self.optical_flow_net = self.optical_flow_net_init(args)
        # output folder init
        self.init_output_folder()
        
    
    def optical_flow_net_init(self, args):
        model = torch.nn.DataParallel(RAFT(args))
        model.load_state_dict(torch.load(args.raft_weight_path))
        model = model.module
        model = model.to(self.device)
        model.eval()
        return model
    
    def init_output_folder(self):
        os.makedirs(self.output_folder, exist_ok=True)
        for video_name in self.video_list:
            video_output_path = os.path.join(self.output_folder, video_name)
            sub_folder = ["blur_img", "blur_cond"]
            for sub in sub_folder:
                os.makedirs(os.path.join(video_output_path, sub), exist_ok=True)


    def generate_dbc(self):
        with torch.no_grad():
            pbar = tqdm(self.infer_data, total=len(self.infer_data))
            pbar.set_description(f'Generating Blur Condition')
            for i, data in enumerate(pbar):
                # deploy
                orientation_imgs = data['sharp_images'].to(self.device)
                conditions = data['real_condition'] # (T, 3, H, W)

                video_names = data['video_name']
                file_names = data['file_name']
                # orientation
                blur_condition = self.generate_orientation(orientation_imgs)
                # modify magnitude
                video_magnitudes = conditions[:, 2]
                if(len(video_magnitudes) == 5):
                    cur_blur_mag = video_magnitudes[2] # t
                    neighbor_avg_magnitude = (video_magnitudes[0] + video_magnitudes[1] + video_magnitudes[3] + video_magnitudes[4]) / 4
                    cur_blur_mag = cur_blur_mag / np.max(cur_blur_mag)
                    new_blur_magnitude = cur_blur_mag * neighbor_avg_magnitude
                    blur_condition[2] = new_blur_magnitude # 生成reblur的時候再加
                else: # 3 frames
                    print(f"Video {video_names} {file_names} has {len(video_magnitudes)}")
                    cur_blur_mag = video_magnitudes[1]
                    blur_condition[2] = cur_blur_mag.copy()
                # save
                output_file_path = os.path.join(self.output_folder, video_names, "blur_cond", file_names.replace(".png",".npy"))
                np.save(output_file_path, blur_condition)
                # copy blur image
                sharp_img_path = data['t_sharp_path']
                blur_img_path = sharp_img_path.replace("Sharp", "Blur")
                dst_file = os.path.join(self.output_folder, video_names, "blur_img", file_names)
                shutil.copy2(blur_img_path, dst_file)

    
    def generate_orientation(self, sharp_imgs):
        t_minus_1 = sharp_imgs[0]  # t-1
        t = sharp_imgs[1]          # t
        t_plus_1 = sharp_imgs[2]   # t+1
        # GORPRO: t=(1, 3, 720, 1280)

        flow0 = 0
        flow1 = 0

        ###### forward direciton ##########
        padder = InputPadder(t.shape)
        t, t_plus_1 = padder.pad(t, t_plus_1)

        flow_low_1n, flow_up_1n = self.optical_flow_net(t, t_plus_1, iters=args.epochs, test_mode=True)
        
        flow0 = flow_up_1n

        ####### reverse direction ###########
        padder = InputPadder(t.shape)
        t, t_minus_1 = padder.pad(t, t_minus_1)

        flow_low_1n, flow_up_1n = self.optical_flow_net(t, t_minus_1, iters=args.epochs, test_mode=True)
        
        flow1 -= flow_up_1n


        flow0 = flow0.cpu().squeeze().numpy()
        flow1 = flow1.cpu().squeeze().numpy()

        flow = (flow0 + flow1) / 2
        magnitude = np.linalg.norm(flow, axis=0)
        magnitude = np.expand_dims(magnitude, axis=0)

        flow = flow / magnitude #transfer to unit vector
        info = np.concatenate((flow, magnitude), axis=0).astype(np.float32)

        return info
    
    # @staticmethod
    # def viz(img, flo):

    #     # img: (H, W, 3), flow: (3, H, W)
    #     flow = flo.transpose(1,2,0)[:, :, :2] # (H, W, 2)
    
    #     # map flow to rgb image
    #     flow_img = flow_viz.flow_to_image(flow)
        
    #     mag_ch_last = flo.transpose(1, 2, 0)[:, :, 2]
    #     mag_ch_last = (mag_ch_last - np.min(mag_ch_last)) / (np.max(mag_ch_last) - np.min(mag_ch_last)) * 255
    #     mag_img = np.repeat(mag_ch_last[:, :, np.newaxis], 3, axis=2)
    #     img_flo = np.concatenate([img, flow_img, mag_img], axis=0)
    #     return img_flo
    
    @staticmethod
    def viz(blur, flow):
        flow = flow.astype(np.float32)
        magnitude_max=np.max(flow[2])
        flow[2] = flow[2]/magnitude_max
        flow = flow.transpose((1, 2, 0))
        flow_x = flow[:, :, 0] * flow[:, :, 2]
        flow_y = flow[:, :, 1] * flow[:, :, 2]
        optical_flow = np.stack((flow_x, flow_y), axis=-1)
        flo = flow_viz.flow_to_image(optical_flow)

        mag_ch_last = flow[:, :, 2] * 255
        mag_img = np.repeat(mag_ch_last[:, :, np.newaxis], 3, axis=2)
        img_flo = np.concatenate([blur, flo, mag_img], axis=0)
        return img_flo


def same_seeds(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed(seed)
      torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--infer_dataset_path", default="./datasets/GOPRO-bsd_format/train", type=str)
    parser.add_argument("--real_condition_dataset_path", default="./datasets/GOPRO_flow/train", type=str)

    parser.add_argument("--raft_weight_path", default="./weights/raft-things.pth", type=str)
    parser.add_argument('--epochs',default=20, help="iter times")
    parser.add_argument('--small', action='store_true', help='use small model')
    parser.add_argument('--mixed_precision', action='store_true', help='use mixed precision')
    parser.add_argument('--alternate_corr', action='store_true', help='use efficent correlation implementation')

    parser.add_argument("--gt_output_path", default="./DBCGM_Condition/GOPRO-bsd_format/train", type=str)
    args = parser.parse_args()

    same_seeds(0)

    full_dbcgm = GTforDBCGMwithRealCondition(args)
    full_dbcgm.generate_dbc()
    print(f"Maximum magnitude: {max_magnitude}")