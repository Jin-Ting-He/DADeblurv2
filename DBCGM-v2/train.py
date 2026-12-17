import argparse
import logging
import os
import random
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import GroupedConcatUnetMamba

import torch.distributed as dist
import numpy as np
from dataloader import BlurCondDataset
from torch.utils.data.distributed import DistributedSampler
from train.optimizer import Optimizer

from datetime import datetime


class Trainer():
    def __init__(self, args, model) -> None:
        self.args = args
        if not self.args.test_only:
            self.model_setting(model)
            self.dataset_setting()
            self.weight_path = self.args.weight_path
            os.makedirs(self.weight_path, exist_ok=True)

            self.l1_loss = torch.nn.L1Loss()
            self.opt = Optimizer(self.model, self.args)

            self.min_loss = float('inf')
        else:
            self.model = model
            self.infer_output_root = args.infer_output_path
            self.video_list = sorted(os.listdir(args.infer_dataset_path))
            self.output_folder_init()
            self.l1_loss = torch.nn.L1Loss()

        

    def train(self):
        if is_main_process():
            now = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

            log_dir = "logs"
            os.makedirs(log_dir, exist_ok=True)  # 確保資料夾存在
            command = " ".join(sys.argv)
            with open(os.path.join(log_dir, 'experiments.log'), "a") as f:
                f.write(f"[{now}] Command:\n{command}\n")
                f.write(f"=========================\n\n")

            log_file_name = f"train_{now}.log"
            log_path = os.path.join(self.weight_path, log_file_name)
            logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s',
                                filename=log_path, filemode='w')
        
        for epoch in range(self.args.epochs):
            self.model.train()

            train_loss = self.train_one_epoch(epoch)

            test_loss = self.test(epoch)

            if is_main_process():
                logging.info(f'Epoch {epoch+1}/{self.args.epochs} - Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}')

                if (test_loss < self.min_loss):
                    self.min_loss = test_loss
                    torch.save(self.model.module.state_dict(), os.path.join(self.weight_path, "best_net.pth"))
                    logging.info(f'Saved best model at epoch {epoch+1}')
                if (epoch+1) % 200 == 0:
                    torch.save(self.model.module.state_dict(), os.path.join(self.weight_path, f"epoch_{epoch+1}.pth"))

        if is_main_process():
            logging.info('Training complete\n')
            logging.info(f'Best Test Loss: {self.min_loss:.4f}')
            torch.save(self.model.module.state_dict(), os.path.join(self.weight_path, f"last_ep{self.args.epochs}.pth"))
            
    def train_one_epoch(self, epoch):

        total_loss = 0
        num_samples = 0
        self.train_sampler.set_epoch(epoch)
        pbar = tqdm(self.train_dl, total=len(self.train_dl))
        pbar.set_description(f'Epoch [{epoch}/{self.args.epochs}] training')
        for i, data in enumerate(pbar):

            blur_img, blur_mag = data
            blur_img, blur_mag = blur_img.to(self.args.device), blur_mag.to(self.args.device) # (B, 15, H, W), (B, 3, H, W))
        
            pred_mag = self.model(blur_img)

            loss = self.l1_loss(pred_mag, blur_mag)

            loss.backward()
            self.opt.step()
            self.opt.zero_grad() 

            total_loss += loss.detach().item()
            num_samples += 1
            avg_loss = total_loss / num_samples

            pbar.set_description(f"Epoch {epoch+1} Loss: {avg_loss:.4f} Lr: {self.opt.get_lr()}")
            pbar.update(1)
        pbar.close()    
        self.opt.lr_schedule()
        return avg_loss

    def test(self, epoch):
        self.model.eval()
        with torch.no_grad():
            total_loss = 0
            num_samples = 0
            self.test_sampler.set_epoch(epoch)
            pbar = tqdm(self.test_dl, total=len(self.test_dl))
            pbar.set_description(f'Epoch [{epoch}/{self.args.epochs}] testing')
            
            for i, data in enumerate(pbar):
                blur_img, blur_mag = data
                blur_img, blur_mag = blur_img.to(self.args.device), blur_mag.to(self.args.device)
                
                pred_mag = self.model(blur_img)
                
                loss = self.l1_loss(pred_mag, blur_mag)

                total_loss += loss.detach().item()
                num_samples += 1
                avg_loss = total_loss / num_samples

                pbar.set_description(f"Epoch {epoch+1} Current Average Loss: {avg_loss:.4f}, Num Samples: {num_samples}")
                pbar.update(1)
            pbar.close() 
            return avg_loss

    def inference(self):
        # load model
        checkpoint_path = os.path.join(self.args.weight_path, self.args.model_name)
        checkpoint = torch.load(checkpoint_path, map_location=lambda storage, loc: storage.cuda())
        self.model = self.model.cuda()
        self.model.load_state_dict(checkpoint)
        print(f"Loading Model {checkpoint_path} Done")

        # load dataset
        infer_dataset = BlurCondDataset(dataset_root=self.args.infer_dataset_path, train=False)
        infer_dl = DataLoader(infer_dataset, batch_size=1, shuffle=False, pin_memory=True)
        print(f"Loading Dataset from {self.args.infer_dataset_path} Done")

        pbar = tqdm(infer_dl, total=len(infer_dl))
        pbar.set_description(f'Inferencing')


        self.model.eval()
        with torch.no_grad():
            for i, data in enumerate(pbar):

                blur_img, video_name, file_name, blur_img_path = data

                blur_img = blur_img.cuda()

                b, c, h, w = blur_img.shape
                h_n = (64 - h % 64) % 64
                w_n = (64 - w % 64) % 64    
                blur_img = F.pad(blur_img, (0, w_n, 0, h_n), 'reflect')
                
                output = self.model(blur_img) # (B, C, H, W)
                output = output[:, :, :h, :w]
                output[0, 0:2] = output[0, 0:2].clamp(-1, 1) # orientation
                output[0, 2] = output[0, 2].clamp(0, 1) # magnitude
                # output = output.clamp(0, 1)
                output = output[0].to('cpu').detach().numpy().squeeze()

                output[2] = output[2] * 147
                npy = output.copy()

                output_video_folder = os.path.join(self.infer_output_root, 'cond', video_name[0])
                output_np_path = os.path.join(output_video_folder, file_name[0].replace('.png', '.npy'))
                np.save(output_np_path, npy)
      

    def compute_loss(self, infer_dl):
        pbar = tqdm(infer_dl, total=len(infer_dl))
        pbar.set_description(f'Compute L1 loss')

        self.model.eval()
        with torch.no_grad():
            total_loss = 0
            num_samples = 0
            
            for i, data in enumerate(pbar):
                blur_img, blur_mag = data
                blur_img, blur_mag = blur_img.cuda(), blur_mag.cuda()

                b, c, h, w = blur_img.shape
                h_n = (64 - h % 64) % 64
                w_n = (64 - w % 64) % 64    
                pad_blur_img = F.pad(blur_img, (0, w_n, 0, h_n), 'reflect')
                
                pred_mag = self.model(pad_blur_img)
                crop_pred_mag = pred_mag[:, :, :h, :w]
                
                loss = self.l1_loss(crop_pred_mag, blur_mag)

                total_loss += loss.detach().item()
                num_samples += 1
                avg_loss = total_loss / num_samples

                pbar.set_description(f"Loss: {avg_loss:.4f}")
                pbar.update(1)
            pbar.close()
            return avg_loss



    def model_setting(self, model):
        if self.args.local_rank != -1:
            torch.cuda.set_device(self.args.local_rank)
            device = torch.device("cuda", self.args.local_rank)
            dist.init_process_group(backend="nccl", init_method='env://')
        self.args.device = device
        self.model = model.to(self.args.device)
        self.model = nn.parallel.DistributedDataParallel(self.model, device_ids=[self.args.local_rank], output_device=self.args.local_rank,
                                                         find_unused_parameters=True)

    def dataset_setting(self):

        dataset_train = BlurCondDataset(dataset_root=self.args.train_dataset_path, train=True)
        self.train_sampler = DistributedSampler(dataset_train)
        self.train_dl = DataLoader(dataset_train, sampler=self.train_sampler, batch_size=self.args.batch_size,
                                   pin_memory=False, drop_last=True, num_workers=4)
        
        dataset_test = BlurCondDataset(dataset_root=self.args.test_dataset_path, train=True)
        self.test_sampler = DistributedSampler(dataset_test)
        self.test_dl = DataLoader(dataset_test, sampler=self.test_sampler, batch_size=self.args.batch_size,
                                  pin_memory=False, drop_last=True, num_workers=4)

    def output_folder_init(self):
        subfolders = ['cond']
        for video in self.video_list:
            for sub in subfolders:
                os.makedirs(os.path.join(self.infer_output_root, sub, video), exist_ok=True)
    

def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch_size', '-b', dest='batch_size', metavar='B', type=int, default=1, help='Batch size')

    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=0.5, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=10.0,
                        help='Percent of the data that is used as validation (0-100)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=2, help='Number of classes')

    parser.add_argument("--train_dataset_path", default="./DBCGM_Condition/GOPRO-bsd_format/train", type=str)
    parser.add_argument("--test_dataset_path", default="./DBCGM_Condition/GOPRO-bsd_format/test", type=str)
    parser.add_argument("--infer_dataset_path", default="./datasets/GOPRO-bsd_format/test", type=str)
    parser.add_argument("--infer_output_path", default="./infer_output/GOPRO-bsd_format/test", type=str)
    parser.add_argument("--weight_path", default="./weights/500_epochs", type=str)
    parser.add_argument('--test_only', action='store_true')
    parser.add_argument("--init_lr", default=1e-3, type=float)
    parser.add_argument("--final_lr", default=1e-5, type=float)
    parser.add_argument("--local_rank", default=os.getenv('LOCAL_RANK', -1), type=int)
    parser.add_argument("--model_name", default="best_net.pth", type=str)
    parser.add_argument("--ssm_mode", default="shv", type=str, help="Mode for spatial shift module, options: shv, sh, sv, hv")

    return parser.parse_args()


def is_main_process():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def set_seed(seed=42, loader=None):
    random.seed(seed) 
    np.random.seed(seed)  
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True        
    try:
        loader.sampler.generator.manual_seed(seed)
    except AttributeError:
        pass


if __name__ == '__main__':
    args = get_args()
    set_seed(42)

    model = GroupedConcatUnetMamba(n_channels=15, n_classes=args.classes, bilinear=args.bilinear)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    trainer = Trainer(args, model)
    if args.test_only:
        trainer.inference()
    else:
        trainer.train()