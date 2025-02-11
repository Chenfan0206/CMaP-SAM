import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False,groups=2),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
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
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        ))

        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)
        
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)

class ScaleProcessor(nn.Module):
    def __init__(self, inner_dim, scale, with_prev=False, with_edge=False):
        super().__init__()
        self.scale = scale
        
        # Feature fusion for SAM and DINO features
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(256 + 768, inner_dim, 1,groups=8),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # Calculate ASPP input channels
        aspp_in_channels = 2 + inner_dim * 3  # 2 masks + 3 feature maps
        if with_prev:
            aspp_in_channels += inner_dim
        if with_edge:
            aspp_in_channels += inner_dim
            
        self.aspp = ASPP(aspp_in_channels, inner_dim)
        
    def forward(self, sam_mask, dino_mask, sam_feat, dino_feat, prev_feat=None, edge_feat=None):
        # Resize all inputs to current scale
        sam_mask = F.interpolate(sam_mask, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        dino_mask = F.interpolate(dino_mask, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        sam_feat = F.interpolate(sam_feat, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        dino_feat = F.interpolate(dino_feat, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        
        # Fuse SAM and DINO features
        fused_feat = self.feature_fusion(torch.cat([sam_feat, dino_feat], dim=1))
        
        # Apply masks
        sam_masked_feat = fused_feat * sam_mask
        dino_masked_feat = fused_feat * dino_mask
        
        # Prepare ASPP input
        aspp_inputs = [sam_mask, dino_mask, fused_feat, sam_masked_feat, dino_masked_feat]
        if prev_feat is not None:
            prev_feat = F.interpolate(prev_feat, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
            aspp_inputs.append(prev_feat)
        if edge_feat is not None:
            edge_feat = F.interpolate(edge_feat, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
            aspp_inputs.append(edge_feat)
            
        x = torch.cat(aspp_inputs, dim=1)
        return self.aspp(x)

class Refiner(nn.Module):
    def __init__(self, inner_dim=64):
        super().__init__()
        
        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Conv2d(3, inner_dim, 3, padding=1),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # Multi-scale processors
        self.proc_64 = ScaleProcessor(inner_dim, 64)
        self.proc_128 = ScaleProcessor(inner_dim, 128, with_prev=True)
        self.proc_256 = ScaleProcessor(inner_dim, 256, with_prev=True)
        self.proc_512 = ScaleProcessor(inner_dim, 512, with_prev=True, with_edge=True)
        
        # Final output layer
        self.final_conv = nn.Conv2d(inner_dim, 1, 1)
        
    def forward(self, edge, sam_coarse_mask, dino_coarse_mask, sam_feat, dino_feats):
        # Edge encoding
        edge_feat = self.edge_encoder(edge)
        
        # Multi-scale processing
        feat_64 = self.proc_64(
            sam_coarse_mask, dino_coarse_mask, 
            sam_feat, dino_feats[-1]
        )
        
        feat_128 = self.proc_128(
            sam_coarse_mask, dino_coarse_mask,
            sam_feat, dino_feats[2], 
            prev_feat=feat_64
        )
        
        feat_256 = self.proc_256(
            sam_coarse_mask, dino_coarse_mask,
            sam_feat, dino_feats[1],
            prev_feat=feat_128
        )
        
        feat_512 = self.proc_512(
            sam_coarse_mask, dino_coarse_mask,
            sam_feat, dino_feats[0],
            prev_feat=feat_256,
            edge_feat=edge_feat
        )
        
        # Final output
        output = self.final_conv(feat_512)
        
        # return output, feat_64, feat_128, feat_256, feat_512
        
        return output

# 测试代码
if __name__ == '__main__':
    # 创建测试输入
    batch_size = 2
    
    edge = torch.randn(batch_size, 3, 512, 512)
    sam_coarse_mask = torch.randn(batch_size, 1, 256, 256)
    dino_coarse_mask = torch.randn(batch_size, 1, 64, 64)
    sam_feat = torch.randn(batch_size, 256, 64, 64)
    
    # 创建4个DINO特征 (layers 2, 5, 8, 11)
    dino_feats = [
        torch.randn(batch_size, 768, 64, 64),  # layer 2
        torch.randn(batch_size, 768, 64, 64),  # layer 5
        torch.randn(batch_size, 768, 64, 64),  # layer 8
        torch.randn(batch_size, 768, 64, 64)   # layer 11
    ]
    
    # 创建Refiner模块
    refiner = Refiner(inner_dim=64)
    # count parameters
    print(f"Total parameters: {sum(p.numel() for p in refiner.parameters())}")
    
    # 前向传播
    output, feat_64, feat_128, feat_256, feat_512 = refiner(
        edge, sam_coarse_mask, dino_coarse_mask, sam_feat, dino_feats
    )
    
    # 打印输出形状
    print(f"Final output shape: {output.shape}")
    print(f"64x64 feature shape: {feat_64.shape}")
    print(f"128x128 feature shape: {feat_128.shape}")
    print(f"256x256 feature shape: {feat_256.shape}")
    print(f"512x512 feature shape: {feat_512.shape}")