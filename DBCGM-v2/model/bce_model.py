from .unet_model import UNetEncoder, ConcatDecoder
from .EVSSM_arch import EVS
import torch.nn as nn
import torch

class GroupedConcatUnetMamba(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, bilinear=False):
        super().__init__()
        self.encoder = UNetEncoder(n_channels, bilinear)
        self.decoder = ConcatDecoder(n_classes, bilinear)

        self.num_splits = 4

        channel_dim = 256
        self.evs_blks = nn.Sequential()
        for i in range(4):
            block = EVS(dim=channel_dim, ffn_expansion_factor=3, bias=False, att=True, idx=i,
                        patch=96)

            self.evs_blks.add_module(f"block{i}", block)

        self.evs_blks_W = nn.Sequential()
        for i in range(4):
            block = EVS(dim=channel_dim // self.num_splits, ffn_expansion_factor=3, bias=False, att=True, idx=i,
                        patch=96)

            self.evs_blks_W.add_module(f"block{i}", block)

        self.evs_blks_H = nn.Sequential()
        for i in range(4):
            block = EVS(dim=channel_dim // self.num_splits, ffn_expansion_factor=3, bias=False, att=True, idx=i,
                        patch=96)

            self.evs_blks_H.add_module(f"block{i}", block)


    def forward(self, x):  

        feats = self.encoder(x)  # list of features
        
        feat_list = list(feats)

        mamba_in = feat_list[-1]
        B, C, H, W = mamba_in.shape

        mamba_W_in = mamba_in.view(B, self.num_splits, C // self.num_splits, H, W) # (B, 4, C/4, H, W)
        mamba_W_in = torch.cat([mamba_W_in[:, i] for i in range(self.num_splits)], dim=3) # (B, C/d, H, W*d)
        mamba_H_in = mamba_in.view(B, self.num_splits, C // self.num_splits, H, W)
        mamba_H_in = torch.cat([mamba_H_in[:, i] for i in range(self.num_splits)], dim=2)

        mamba_out = self.evs_blks(mamba_in) # (B, C, H, T*W)


        mamba_out_W = self.evs_blks_W(mamba_W_in) # (B, C //4 , H, W * 5)
        mamba_out_H = self.evs_blks_H(mamba_H_in) #

        mamba_out_W = torch.split(mamba_out_W, W, dim=3)

        mamba_out_W = torch.stack([mamba_out_W[i] for i in range(self.num_splits)], dim=1)  # (B, T, C, H, W)

        mamba_out_H = torch.split(mamba_out_H, H, dim=2)
        mamba_out_H = torch.stack([mamba_out_H[i] for i in range(self.num_splits)], dim=1)  # (B, T, C, H, W)

        mamba_out_W = mamba_out_W.view(B, C, H, W)
        mamba_out_H = mamba_out_H.view(B, C, H, W)

        sum_mamba_out = mamba_out + mamba_out_H + mamba_out_W

        out = self.decoder(feat_list, sum_mamba_out)
        return out