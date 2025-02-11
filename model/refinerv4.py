import torch
from torch import nn
from torch.nn import functional as F

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False,groups=2),
            # nn.BatchNorm2d(out_channels),
            nn.GroupNorm(num_channels=out_channels, num_groups=4, eps=1e-6, affine=True),
            nn.GELU()
        )

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            # nn.BatchNorm2d(out_channels),
            nn.GroupNorm(num_channels=out_channels, num_groups=2, eps=1e-6, affine=True),
            nn.GELU()
        )
    
    def forward(self, x):
        size = x.shape[-2:]
        x = super().forward(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=64, atrous_rates=[3, 6, 9]):
        super().__init__()
        modules = []
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False, groups=2),
            # nn.BatchNorm2d(out_channels),
            nn.GroupNorm(num_channels=out_channels, num_groups=2, eps=1e-6, affine=True),
            nn.GELU()
        ))

        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)
        
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False,groups=2),
            # nn.BatchNorm2d(out_channels),
            nn.GroupNorm(num_channels=out_channels, num_groups=2, eps=1e-6, affine=True),
            nn.GELU(),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)


class Refiner(nn.Module):
    def __init__(self, inner_dim=64):
        super().__init__()
        self.inner_dim = inner_dim
        
        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Conv2d(3, inner_dim, 3, padding=1),
            # nn.BatchNorm2d(inner_dim),
            nn.GroupNorm(num_channels=inner_dim, num_groups=4, eps=1e-6, affine=True),
            nn.GELU()
        )
        
        # SAM and DINO feature fusion at 64x64
        self.sam_dino_fusion = nn.Sequential(
            nn.Conv2d(256 + 768, inner_dim, 1,groups=4),
            # nn.BatchNorm2d(inner_dim),
            nn.GroupNorm(num_channels=inner_dim, num_groups=4, eps=1e-6, affine=True),
            nn.GELU()
        )
        
        # ASPP modules for different scales
        # 计算输入通道：coarse_mask(2) + fused_feat(inner_dim) + masked_feat_1(inner_dim) + masked_feat_2(inner_dim)
        self.aspp_64 = ASPP(2 + inner_dim * 3, inner_dim, [3, 6, 9])
        
        # 计算输入通道：coarse_mask(2) + prev_feat(inner_dim) + dino_feat(768)
        self.aspp_128 = ASPP(2 + inner_dim + 768, inner_dim, [6, 12, 18])
        self.aspp_256 = ASPP(2 + inner_dim + 768, inner_dim, [12, 24, 36])
        self.aspp_512 = ASPP(2 + inner_dim + 768, inner_dim, [12, 24, 36])
        
        self.out_block = nn.Conv2d(in_channels=inner_dim, out_channels=1,kernel_size=3,padding=1)
        

    def forward(self, edge, coarse_mask, sam_feat, dino_feats):
        # Edge encoding
        edge_feat = self.edge_encoder(edge)  # B, inner_dim, 512, 512
        
        # 64x64 scale processing
        fused_feat = self.sam_dino_fusion(torch.cat([sam_feat, dino_feats[-1]], dim=1))
        masked_feat_1 = fused_feat * coarse_mask[:, 0:1]
        masked_feat_2 = fused_feat * coarse_mask[:, 1:2]
        
        feat_64 = self.aspp_64(torch.cat([
            coarse_mask,          # 2 channels
            fused_feat,           # inner_dim channels
            masked_feat_1,        # inner_dim channels
            masked_feat_2         # inner_dim channels
        ], dim=1))
        
        # 128x128 scale processing
        coarse_mask_128 = F.interpolate(coarse_mask, scale_factor=2, mode='bilinear', align_corners=False)
        feat_64_up = F.interpolate(feat_64, scale_factor=2, mode='bilinear', align_corners=False)
        dino_feat_128 = F.interpolate(dino_feats[2], scale_factor=2, mode='bilinear', align_corners=False)
        
        feat_128 = self.aspp_128(torch.cat([
            coarse_mask_128,      # 2 channels
            feat_64_up,           # inner_dim channels
            dino_feat_128         # 768 channels
        ], dim=1))
        
        # 256x256 scale processing
        coarse_mask_256 = F.interpolate(coarse_mask, scale_factor=4, mode='bilinear', align_corners=False)
        feat_128_up = F.interpolate(feat_128, scale_factor=2, mode='bilinear', align_corners=False)
        dino_feat_256 = F.interpolate(dino_feats[1], scale_factor=4, mode='bilinear', align_corners=False)
        
        feat_256 = self.aspp_256(torch.cat([
            coarse_mask_256,      # 2 channels
            feat_128_up,          # inner_dim channels
            dino_feat_256         # 768 channels
        ], dim=1))
        
        # 512x512 scale processing
        coarse_mask_512 = F.interpolate(coarse_mask, scale_factor=8, mode='bilinear', align_corners=False)
        feat_256_up = F.interpolate(feat_256, scale_factor=2, mode='bilinear', align_corners=False)
        dino_feat_512 = F.interpolate(dino_feats[0], scale_factor=8, mode='bilinear', align_corners=False)
        
        feat_512 = self.aspp_512(torch.cat([
            coarse_mask_512,      # 2 channels
            feat_256_up,          # inner_dim channels
            dino_feat_512         # 768 channels
        ], dim=1))
        
        out = self.out_block(feat_512)
        return out
        
        # return feat_64, feat_128, feat_256, feat_512

# 测试代码
if __name__ == '__main__':
    # 创建测试输入
    batch_size = 2
    
    edge = torch.randn(batch_size, 3, 512, 512)
    coarse_mask = torch.randn(batch_size, 2, 64, 64)
    sam_feat = torch.randn(batch_size, 256, 64, 64)
    
    # 创建4个DINO特征 (layers 2, 5, 8, 11)
    dino_feats = [
        torch.randn(batch_size, 768, 64, 64),  # layer 2
        torch.randn(batch_size, 768, 64, 64),  # layer 5
        torch.randn(batch_size, 768, 64, 64),  # layer 8
        torch.randn(batch_size, 768, 64, 64)   # layer 11
    ]
    
    # 创建Refiner模块
    refiner = Refiner(inner_dim=32)
    # count parameters
    print(f"Refiner parameters: {sum(p.numel() for p in refiner.parameters() if p.requires_grad)}")
    
    # 前向传播
    # feat_64, feat_128, feat_256, feat_512 = refiner(edge, coarse_mask, sam_feat, dino_feats)
    out = refiner(edge, coarse_mask, sam_feat, dino_feats)
    print("out", out.shape)
    
    
    # 打印输出形状
    # print(f"64x64 feature shape: {feat_64.shape}")
    # print(f"128x128 feature shape: {feat_128.shape}")
    # print(f"256x256 feature shape: {feat_256.shape}")
    # print(f"512x512 feature shape: {feat_512.shape}")