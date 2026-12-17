""" Full assembly of the parts to form the complete network """

from .unet_parts import *
from .EVSSM_arch import EVS


class UNetEncoder(nn.Module):
    def __init__(self, n_channels=3, bilinear=False):
        super().__init__()
        base_dim = 32
        self.inc = DoubleConv(n_channels, base_dim)
        self.down1 = Down(base_dim, base_dim * 2)
        self.down2 = Down(base_dim * 2, base_dim * 4)
        self.down3 = Down(base_dim * 4, base_dim * 8)
        factor = 2 if bilinear else 1
        

    def forward(self, x):
        x1 = self.inc(x)   # (B, 64, H, W)
        x2 = self.down1(x1) # (B, 128, H/2, W/2)
        x3 = self.down2(x2) # (B, 256, H/4, W/4)
        x4 = self.down3(x3) # (B, 512, H/8, W/8)
        return x1, x2, x3, x4 # skip connections


class UNetDecoder(nn.Module):
    def __init__(self, n_classes, bilinear=False):
        super().__init__()
        factor = 2 if bilinear else 1
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, features):
        x1, x2, x3, x4, x5 = features
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)
    

class SharedEncoderUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, bilinear=False):
        super().__init__()
        self.encoder = UNetEncoder(n_channels, bilinear)
        self.decoder = UNetDecoder(n_classes, bilinear)

        self.evs_blks = nn.Sequential()
        for i in range(4):
            block = EVS(dim=512, ffn_expansion_factor=3, bias=False, att=True, idx=i,
                        patch=96)

            self.evs_blks.add_module(f"block{i}", block)

    def forward(self, x):  
        B, C, H, W = x.shape
        T = C // 3
        x = x.view(B, T, 3, H, W)

        x = x.view(B * T, 3, H, W)
        feats = self.encoder(x)  # list of features

        feats = [f.view(B, T, f.shape[1], f.shape[2], f.shape[3]) for f in feats]

        b, t, c, h, w = feats[4].shape
        x_concat = torch.cat([feats[4][:, i] for i in range(5)], dim=3)  # dim=3 是 width
        enc_feat5 = self.evs_blks(x_concat) # (B, C, H, 5*W)

        feat_splits = torch.split(enc_feat5, w, dim=3)  # dim=3 是 width
        feats[4] = torch.stack([feat_splits[i] for i in range(5)], dim=1)  # (B, T, C, H, W)

        fused_feats = [f.mean(dim=1) for f in feats]  # (B, C, H, W)

        out = self.decoder(fused_feats)
        return out


class ConcatDecoder(nn.Module):
    def __init__(self, n_classes, bilinear=False):
        super().__init__()
        factor = 2 if bilinear else 1
        base_dim = 32
        self.up1 = Up(base_dim * 16, base_dim * 8 // factor, bilinear) # 512, 256
        self.up2 = Up(base_dim * 8, base_dim * 4 // factor, bilinear) # 256, 128
        self.up3 = Up(base_dim * 4, base_dim * 2 // factor, bilinear) # 128, 64
        self.up4 = Up(base_dim * 2, base_dim, bilinear) # 64, 32
        self.outc = OutConv(base_dim, n_classes)

    def forward(self, features, mamba_features):
        x1, x2, x3, x4 = features # 64, 128, 256, 512, 512
        # print(f"x1: {x1.shape}, x2: {x2.shape}, x3: {x3.shape}, x4: {x4.shape}, x5: {x5.shape}, mamba: {mamba_features.shape}")
        x = self.up1(mamba_features, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)


class ConcatUnetMamba(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, bilinear=False):
        super().__init__()
        self.encoder = UNetEncoder(n_channels, bilinear)
        self.decoder = ConcatDecoder(n_classes, bilinear)

        self.evs_blks = nn.Sequential()
        for i in range(4):
            block = EVS(dim=256, ffn_expansion_factor=3, bias=False, att=True, idx=i,
                        patch=96)

            self.evs_blks.add_module(f"block{i}", block)

    
    def forward(self, x):  

        feats = self.encoder(x)  # list of features
        
        feat_list = list(feats)

        mamba_out = self.evs_blks(feat_list[-1]) # (B, C, H, W)

        # 再丟進 decoder
        out = self.decoder(feat_list, mamba_out)
        return out


class SharedEncoderUNetfusionConv(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, bilinear=False):
        super().__init__()
        self.encoder = UNetEncoder(n_channels, bilinear)
        self.decoder = ConcatDecoder(n_classes, bilinear)

        self.evs_blks = nn.Sequential()
        for i in range(4):
            block = EVS(dim=512, ffn_expansion_factor=3, bias=False, att=True, idx=i,
                        patch=96)
            self.evs_blks.add_module(f"block{i}", block)

        # fusion convs: 一個層一個
        self.fusion_convs = nn.ModuleList([
            nn.Conv2d(in_channels*5, in_channels, kernel_size=1) 
            for in_channels in [64, 128, 256, 512, 512]  # 對應 encoder/decoder 的 feature channels
        ])

        self.fuse_mamba = nn.Conv2d(512*5, 512, kernel_size=1)

    def forward0(self, x):  
        # x: (B, 15, H, W) → reshape → (B, 5, 3, H, W)
        B, TC, H, W = x.shape
        C = 3
        T = TC // C
        x = x.view(B, T, 3, H, W)

        # 展開 batch, 共用 encoder
        x = x.view(B * T, 3, H, W)
        feats = self.encoder(x)  # list of features
        # 每個 feature: (B*T, C, H, W)

        # reshape 回 (B, T, C, H, W)
        feats = [f.view(B, T, f.shape[1], f.shape[2], f.shape[3]) for f in feats]

        # 沿著 width concat
        b, t, c, h, w = feats[-1].shape
        x_concat = torch.cat([feats[-1][:, i] for i in range(5)], dim=3)  # dim=3 是 width
        enc_feat5 = self.evs_blks(x_concat) # (B, C, H, 5*W)

        # 再拆回來
        feat_splits = torch.split(enc_feat5, w, dim=3)  # dim=3 是 width
        feats[-1] = torch.stack([feat_splits[i] for i in range(5)], dim=1)  # (B, T, C, H, W)

        # 這裡要融合 T 個 frame → 一個 feature
        fused_feats = []
        for i, f in enumerate(feats):  # f: (B, T, C, H, W)
            B, T, C, H, W = f.shape
            f = f.view(B, T*C, H, W)               # concat frames on channel
            f = self.fusion_convs[i](f)            # conv fusion
            fused_feats.append(f)                  # (B, C, H, W)

        # 再丟進 decoder
        out = self.decoder(fused_feats)
        return out

    def forward(self, x):  
        # x: (B, 15, H, W) → reshape → (B, 5, 3, H, W)
        B, TC, H, W = x.shape
        C = 3
        T = TC // C
        x = x.view(B, T, 3, H, W)

        # 展開 batch, 共用 encoder
        x = x.view(B * T, 3, H, W)
        feats = self.encoder(x)  # list of features
        # 每個 feature: (B*T, C, H, W)

        # reshape 回 (B, T, C, H, W)
        feats = [f.view(B, T, f.shape[1], f.shape[2], f.shape[3]) for f in feats]

        # 沿著 width concat
        b, t, c, h, w = feats[-1].shape
        x_concat = torch.cat([feats[-1][:, i] for i in range(5)], dim=3)  # dim=3 是 width
        enc_feat5 = self.evs_blks(x_concat) # (B, C, H, 5*W)

        # 再拆回來
        feat_splits = torch.split(enc_feat5, w, dim=3)  # dim=3 是 width
        mamba_out = torch.stack([feat_splits[i] for i in range(5)], dim=1)  # (B, T, C, H, W)

        # 這裡要融合 T 個 frame → 一個 feature
        fused_feats = []
        for i, f in enumerate(feats):  # f: (B, T, C, H, W)
            B, T, C, H, W = f.shape
            f = f.view(B, T*C, H, W)               # concat frames on channel
            f = self.fusion_convs[i](f)            # conv fusion
            fused_feats.append(f)                  # (B, C, H, W)
        B, T, C, H, W = mamba_out.shape
        mamba_out = self.fuse_mamba(mamba_out.view(B, T*C, H, W))

        # 再丟進 decoder
        out = self.decoder(fused_feats, mamba_out)
        return out


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        base_dim = 32
        # base_dim = 64
        self.inc = (DoubleConv(n_channels, base_dim))
        self.down1 = (Down(base_dim, base_dim*2))
        self.down2 = (Down(base_dim*2, base_dim*4))
        self.down3 = (Down(base_dim*4, base_dim*8))
        factor = 2 if bilinear else 1
        # self.down4 = (Down(base_dim*8, base_dim*16 // factor))
        self.up1 = (Up(base_dim*16, base_dim*8 // factor, bilinear))
        self.up2 = (Up(base_dim*8, base_dim*4 // factor, bilinear))
        self.up3 = (Up(base_dim*4, base_dim*2 // factor, bilinear))
        self.up4 = (Up(base_dim*2, base_dim, bilinear))
        self.outc = (OutConv(base_dim, n_classes))

    def forward(self, x):
        x1 = self.inc(x) # (B, 64, H, W)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        # x5 = self.down4(x4) # (B, 512, H/16, W/16)
        x = self.up1(x4, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1) # (B, 64, H, W)
        logits = self.outc(x)
        return logits