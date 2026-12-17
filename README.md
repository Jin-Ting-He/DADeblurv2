
# DADeblur-v2: Enhanced Domain-adaptive Video Deblurring via Test-time Blurring

<div align="center">

### Official Implementation of our IEEE Transactions on Circuits and Systems for Video Technology (TCSVT) Paper

**Huei-Yu Hsieh\*, Jin-Ting He\*, Fu-Jen Tsai, Yan-Tsung Peng, Chun-Rong Huang, Chung-Chi Tsai, Kuan-Min Lin, Chia-Wen Lin, and Yen-Yu Lin**

\*Equal contribution.

</div>

---

## 🔔 News

- **[2026]** Our paper has been accepted by IEEE Transactions on Circuits and Systems for Video Technology (IEEE TCSVT).
- **[2026]** Code and pretrained weights are now available in our [GitHub repository](https://github.com/Jin-Ting-He/DADeblurv2) and [Google Drive folder](https://drive.google.com/drive/folders/1_SOn_4K7Dr7Rt2G3mPctdBTAJ1t-o4Bi?usp=sharing).

## 📖 Overview

Dynamic scene video deblurring aims to remove blur artifacts captured during the exposure process. Despite the impressive performance of existing methods, they often suffer significant performance drops due to domain gaps between training and testing environments, particularly during inference in diverse real-world scenarios.
To address this issue, we propose **DADeblur-v2**, a domain-adaptive video deblurring framework designed for test-time adaptation of a deblurring model to an unseen target domain. Since blurred-sharp training pairs are unavailable during inference, our framework leverages a diffusion-based blurring model to synthesize domain-adaptive training pairs, enabling the deblurring model to be fine-tuned for the target domain.
Specifically, to synthesize blurred images consistent with the target domain distribution, we introduce a domain-adaptive blur condition generation module that captures spatio-temporal dependencies across video frames to produce domain-specific blur conditions. 
Based on these estimated conditions, we further design a relative sharpness detection module to identify relatively sharp regions from blurry input frames, which serve as pseudo-sharp images. These pseudo-sharp images, together with the corresponding blur conditions, are subsequently fed into a diffusion-based blurring model to generate realistic blurred images that faithfully approximate the target domain characteristics.
Finally, the generated pseudo-sharp and blurred pairs are used to finetune a deblurring model to bridge the domain gap. Extensive experimental results demonstrate that DADeblur-v2 significantly improves state-of-the-art video deblurring methods, providing average performance gains of **2.96dB** on various real-world video deblurring datasets.

<p align="center">
  <img src="docs/assets/pipeline.jpg" width="95%" alt="Overall architecture of DADeblur-v2">
</p>

## ✨ Key Contributions

- We propose DADeblur-v2, an enhanced test-time adaptation framework that enables domain-consistent blurred image synthesis for effective model calibration in unseen domains.     
- We propose DADeblur-v2, an enhanced test-time domain adaptation framework for video deblurring built upon ID-Blau, which enables domain-specific blur condition generation for effective test-time fine-tuning of deblurring models. 
- We develop the improved Relative Sharpness Detection Module (RSDM-v2), which incorporates predicted blur conditions to efficiently extract relatively sharp regions from a blurry video. These regions subsequently serve as pseudo-sharp images for synthetic blur generation.
- We introduce an enhanced Domain-adaptive Blur Condition Generation Module (DBCGM-v2), which incorporates a Multi-view Selective Scan Module with a Multi-view Channel Grouping Scan strategy to jointly capture spatio-temporal dependencies across consecutive frames, enabling efficient and temporally consistent blur condition estimation.
- Extensive experimental results demonstrate that our method consistently boosts the performance of five state-of-the-art video deblurring models, providing an average performance gain of 2.96dB across five real-world datasets.

## 📊 Experimental Results

We evaluate DADeblur-v2 on five real-world video deblurring datasets using five state-of-the-art video deblurring backbones.

### Quantitative Results

DADeblur-v2 consistently improves video deblurring performance across different backbones and real-world datasets.

<p align="center">
  <img src="docs/assets/main_table.png" width="95%" alt="Main Experiments Table of DADeblur-v2">
</p>

### Computational Efficiency

Compared with the original DADeblur, DADeblur-v2 significantly reduces computational overhead.

| Metric                  | DADeblur   | DADeblur-v2 |
| :---------------------- | ---------: | ----------: |
| Internal module runtime | 1118.576 s | 144.801 s |
| Parameters              | 33.24 M    | 7.68 M |
| Total adaptation time   | 1724.944 s | 751.169 s |

The total adaptation time is reduced by **56.45%**, demonstrating the efficiency of the proposed framework.

*Runtime evaluation was conducted using an NVIDIA RTX 3090 GPU.*

## 🛠️ Installation
DADeblur-v2 requires two Conda environments for the training and adaptation pipeline.

### Environment Requirements
| Environment | Python | PyTorch | CUDA |
|---|---|---|---|
| DBCGM-v2 | 3.9 | 2.4.1 | 12.1 |
| DADeblur-v2 | 3.9 | 2.7.1 | 11.8 |

### Setup
Create the environments using the provided YAML files:
```bash
git clone https://github.com/Jin-Ting-He/DADeblurv2.git
cd DADeblur-v2

## Environment 1: DBCGM-v2
conda env create -f environment_dbcgmv2.yml

## Environment 2: DADeblur-v2
conda env create -f environment_dadeblurv2.yml
```

## 📂 Dataset Preparation

### Training Dataset
The proposed framework uses the [GoPro](https://seungjunnah.github.io/Datasets/gopro.html) training dataset to train ID-Blau, DBCGM-v2, and Video deblurring models.

### Testing Dataset
We evaluate on five real-world video deblurring datasets to validate our test-time adaptation method:

- [BSD](https://drive.google.com/drive/folders/1LKLCE_RqPF5chqWgmh3pj7cg-t9KM2Hd)
  - BSD-1ms8ms
  - BSD-2ms16ms
  - BSD-3ms24ms
- [RealBlur](https://github.com/rimchang/RealBlur?tab=readme-ov-file)
- [RBVD](https://drive.google.com/drive/folders/1YQUIGdW4SCAQW5-dxg2lwjTig2XKLeSG)

### Dataset Structure
The dataset formats we use follow the BSD dataset format.

```bash
dataset/
├── video1/
│ ├── Blur/RGB/
│ ├── Sharp/RGB/
├── video2/
│ ├── Blur/RGB/
│ ├── Sharp/RGB/
├── video3/
│ ├── Blur/RGB/
│ ├── Sharp/RGB/
```

## 📦 Pretrained Models

Pre-trained weights for DBCGM-v2 and the adapted deblurring
models are available [here](https://drive.google.com/drive/folders/1_SOn_4K7Dr7Rt2G3mPctdBTAJ1t-o4Bi?usp=sharing).

The provided weights are organized by model and target dataset.

## 🚀 Usage

### Stage 1: Train DBCGM-v2
First, We use the [RAFT](https://github.com/princeton-vl/RAFT) and [GoPro](https://seungjunnah.github.io/Datasets/gopro.html) to generate training dataset for DBCGM-v2.
You can downlowd the GoPro dataset and the pre-trained RAFT model from their websites, and follow the steps to construct or directly download the GoPro flow data from [ID-Blau](https://github.com/plusgood-steven/ID-Blau).
```bash
conda activate DBCGMv2
cd DBCGM-v2
python PrepareGT/prepare_gt.py \
  --infer_dataset_path {PATH_TO_GOPRO_BSDFORMAT} \
  --real_condition_dataset_path {PATH_TO_GOPRO_FLOW}\
  --raft_weight_path {PATH_TO_RAFT_WEIGHTS} \
  --gt_output_path "./DBCGM_Condition"
```

Training
```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node=2 --master_port=29514 train.py \
  --epochs 500 --batch_size 12 --classes 3 \
  --weight_path ./weights --bilinear \
  --train_dataset_path {PATH_TO_TRAINING_DATA} \
  --test_dataset_path {PATH_TO_TESTING_DATA} \
  --weight_path {PATH_TO_SAVE_MODEL}
```

### Stage 2: Pseudo-training Pair Generation

#### Step 1: Domain-adaptive Blur Condition Generation
With the pre-trained DBCGM-v2, the first step is to estimate the domain-specific blur conditions for target testing videos.
```bash
python train.py --test_only --classes 3 \
  --infer_dataset_path {PATH_TO_DATA} \
  --infer_output_path {OUTPUT_PATH} \
  --weight_path ./weights/best_net.pth \
  --bilinear
```
#### Step 2: Relative Sharpness Detection
Leveraging the motion priors predicted by DBCGM-v2, the RSDM-v2 module will search for relatively sharp regions from target testing videos.
```bash
python optimized_rsdm/weighted_sampling.py \
  --input_dataset {DATASET_NAME} \
  --input_dataset_folder {PATH_TO_CONDITION} \
  --output_json_folder {OUTPUT_PATH}
```
#### Step 3: Generate domain-specific training data
This section utilizes [ID-Blau](https://github.com/plusgood-steven/ID-Blau) and our domain-adaptive blur condition to generate new training data for fine-tuning deblurring model.
```bash
python BlurringModel/main.py \
  --model_path {PATH_TO_IDBLAU_CKPT}  \
  --input_folder_path {PATH_TO_DATASET} \
  --rsdm_results {PATH_TO_RSDM_JSON} \
  --blur_condition_folder_path {PATH_TO_BLUR_CONDITION} \
  --output_folder_path {OUTPUT_PATH}
```
### Stage 3: Test-time Adaptation and Testing
Now, you can use the result from our RSDM and the new generated training data from ID-Blau to fine-tune your video deblurring model. In this section, We take [ESTRNN](https://github.com/zzh-tech/ESTRNN) for example. You can download the GoPro pre-trained weight from their github page.
#### Adapting
```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun \
  --nproc_per_node=2 --master_port=29540 \
  DeblurringModel/ESTRNN/deblur_finetune_DDP.py \
  --data_path {PATH_TO_RSDM_JSON}  \
  --valid_data_path {PATH_TO_DATASET} \
  --dir_path {OUTPUT_PATH} \
  --model_name {DATASET_NAME} \
  --resume {GOPRO_PRE-TRAINED_CKPT} \
  --reblur_data_path {PATH_TO_GENERATED_DATA}
```
#### Testing
```bash
python DeblurringModel/ESTRNN/deblur_inference.py \
  --data_path {PATH_TO_DATASET} \
  --dir_path {OUTPUT_PATH} \
  --model_path {ADAPTED_MODEL}\
  --dataset {DATASET_NAME}
```
## 📝 Citation

If you find this work useful in your research, please consider citing our paper:

```bibtex
@article{hsieh2026dadeblurv2,
  title   = {DADeblur-v2: Enhanced Domain-adaptive Video Deblurring via Test-time Blurring},
  author  = {Hsieh, Huei-Yu and He, Jin-Ting and Tsai, Fu-Jen and Peng, Yan-Tsung and Huang, Chun-Rong and Tsai, Chung-Chi and Lin, Kuan-Min and Lin, Chia-Wen and Lin, Yen-Yu},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  year    = {2026},
  doi     = {10.1109/TCSVT.2026.3757715}
}
```

## 🙏 Acknowledgement

This work builds upon [ID-Blau](https://github.com/plusgood-steven/ID-Blau) and [DADeblur](https://github.com/Jin-Ting-He/DADeblur).

We sincerely thank the authors of the related works and publicly available video deblurring benchmarks for their valuable contributions.

<!-- ## 📄 License

License information will be provided upon the official code release. -->
