import argparse
import os
import torch
import numpy as np
import json
import random
from torch.utils.data import DataLoader
from torchvision.transforms.functional import to_pil_image
import torch
import torch.nn.functional as F
from collections import defaultdict
import time
from dataloader import BlurCondDataset

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

class Optimized_RSDM():
    def __init__(self, args) -> None:
        self.args = args
        self.output_setting()
        self.output_dict = {"sharp_regions": []}
        self.dataset_setting()

    def output_setting(self):
        self.input_path = os.path.join(self.args.input_dataset_folder, self.args.input_dataset, 'test')
        self.output_json_path = os.path.join(self.args.output_json_folder, self.args.input_dataset+".json")
        os.makedirs(self.args.output_json_folder, exist_ok=True)
    
    def dataset_setting(self):
        
        self.dataset = BlurCondDataset(dataset_root=self.input_path)

    def run(self):
        print(f"K = {self.args.topk_ratio}, M = {self.args.topm_ratio}")
        num_samples = 0
        start_time = time.time()
        for i, video_data in enumerate(self.dataset):
            temp_list = []
            video_name, file_names, blur_conds = video_data
            print(f"Processing video {i+1} / {len(self.dataset)}: {video_name}")

            for blur_cond, file_name in zip(blur_conds, file_names):
                num_samples += 1
                topk_coord = select_clear_patches_bbox(
                    blur_cond,
                    patch_size=256,
                    stride=64,
                    topk_ratio=self.args.topk_ratio
                )

                temp_list.append({
                    "video_name": video_name,
                    "file_name": file_name.replace('.npy', '.png'),
                    "bbox": topk_coord["coord"],
                    "blurriness": topk_coord["score"],
                })
            k = int(len(temp_list) * self.args.topm_ratio)

            k = max(k, 1)

            sorted_list = sorted(temp_list, key=lambda x: x["blurriness"])

            selected = sorted_list[:k]
            self.output_dict["sharp_regions"].extend(selected)
        end_time = time.time()
        print(f"Total Time: {end_time - start_time:.6f} seconds")

        # store the json
        with open(self.output_json_path, 'w') as file:
            json.dump(self.output_dict, file, indent=4)

        videos = defaultdict(list)
        for item in self.output_dict["sharp_regions"]:
            videos[item["video_name"]].append(item)
        for video in videos.keys():
            videos[video] = sorted(videos[video], key=lambda x: x["file_name"])

        output_path = self.output_json_path.replace('.json', '.txt')


        with open(output_path, "w") as f:
            f.write(f"Total Run Time: {end_time - start_time:.6f} seconds\n")
            f.write(f"Run time per sample: {(end_time - start_time)/num_samples:.6f} seconds\n\n")
            for video_name, items in videos.items():
                f.write(f"# Video: {video_name}\n")
                for item in items:
                    bbox = tuple(item["bbox"])
                    f.write(f"  - {item['file_name']} | {bbox} | blurriness: {item['blurriness']}\n")
                f.write("\n")  # 每個 video 空一行

        print(f"Saved to {output_path}")


def select_clear_patches_bbox(
    blur_map,
    patch_size=256,
    stride=64,
    topk_ratio=0.2
):
    """
    blur_map: (H, W) torch tensor
    patch_size: int
    stride: int
    topk_ratio: float, ex: 0.05 = 取前 5% 的清晰 patch

    Return:
        bboxes: list of (x1, y1, x2, y2)
    """
    H, W = blur_map.shape

    blur = blur_map.unsqueeze(0).unsqueeze(0)  # -> (1,1,H,W)
    avg_blur = F.avg_pool2d(blur, kernel_size=patch_size, stride=stride)
    avg_blur = avg_blur.squeeze()   # -> (H_pooled, W_pooled)
    # print(f"avg blur: {avg_blur}")

    num_candidates = avg_blur.numel()
    topk = max(1, int(num_candidates * topk_ratio))

    values, idxs = torch.topk(-avg_blur.flatten(), k=topk)
    idxs = idxs.cpu()

    pooled_h, pooled_w = avg_blur.shape
    # print(f"Pooled Size: H={pooled_h}, W={pooled_w}")
    coords = []
    for idx, v in zip(idxs, values):
        ph = idx // pooled_w
        pw = idx % pooled_w

        x1 = ph * stride
        y1 = pw * stride
        x2 = x1 + patch_size
        y2 = y1 + patch_size

        x2 = min(x2, H)
        y2 = min(y2, W)

        coord = (x1, y1, x2, y2)
        coord = tuple(v.item() if torch.is_tensor(v) else v for v in coord)
        coords.append({"coord": coord, "score": -v.item()})

        scores = [c["score"] for c in coords]
        max_s = max(scores)
        min_s = min(scores)

        weights = [(max_s - s) for s in scores]

        if sum(weights) == 0:
            selected = random.choice(coords)
        else:
            selected = random.choices(coords, weights=weights, k=1)[0]


    return selected
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dataset", default="BSD_2ms16ms", type=str)
    parser.add_argument("--input_dataset_folder", default="disk2/jthe/datasets/", type=str)
    parser.add_argument("--output_json_folder", default="home/jthe/DADeblur/RSDM/output/json/", type=str)
    parser.add_argument("--topk_ratio", default=0.4, type=float)
    parser.add_argument("--topm_ratio", default=0.2, type=float) # the ratio of relative sharpness region from entire dataset
    
    args = parser.parse_args()

    
    rsdm = Optimized_RSDM(args)
    rsdm.run()
