import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False, groups=2),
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

class MultiScaleDecoder(nn.Module):
    def __init__(self, inner_dim, scale):
        super().__init__()
        self.scale = scale
        
        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Conv2d(3, inner_dim, 3, padding=1),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # Feature fusion for SAM and DINO
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(256 + 768, inner_dim, 1, groups=8),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # ASPP modules for each branch
        self.sam_fg_aspp = ASPP(inner_dim, inner_dim)
        self.sam_bg_aspp = ASPP(inner_dim, inner_dim)
        self.dino_fg_aspp = ASPP(inner_dim, inner_dim)
        self.dino_bg_aspp = ASPP(inner_dim, inner_dim)
        
        # Branch fusion
        self.branch_fusion = nn.Sequential(
            nn.Conv2d(inner_dim * 4, inner_dim, kernel_size=3, padding=1, groups=8),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # Final ASPP
        final_aspp_in = inner_dim * 2 if scale > 64 else inner_dim  # *2 for prev_feature
        self.final_aspp = ASPP(final_aspp_in, inner_dim)
        
    def forward(self, edge, sam_mask, dino_mask, sam_feat, dino_feat, prev_feat=None):
        # Resize all inputs to current scale
        curr_size = (self.scale, self.scale)
        edge = F.interpolate(edge, size=curr_size, mode='bilinear', align_corners=False)
        sam_mask = F.interpolate(sam_mask, size=curr_size, mode='bilinear', align_corners=False)
        dino_mask = F.interpolate(dino_mask, size=curr_size, mode='bilinear', align_corners=False)
        sam_feat = F.interpolate(sam_feat, size=curr_size, mode='bilinear', align_corners=False)
        dino_feat = F.interpolate(dino_feat, size=curr_size, mode='bilinear', align_corners=False)
        
        # Process edge and feature fusion
        edge_feat = self.edge_encoder(edge)
        unified_feat = self.feature_fusion(torch.cat([sam_feat, dino_feat], dim=1))
        
        # Four parallel branches
        sam_fg_feat = self.sam_fg_aspp(unified_feat * sam_mask)
        sam_bg_feat = self.sam_bg_aspp(unified_feat * (1 - sam_mask))
        dino_fg_feat = self.dino_fg_aspp(unified_feat * dino_mask)
        dino_bg_feat = self.dino_bg_aspp(unified_feat * (1 - dino_mask))
        
        # Fuse branches
        branch_feats = torch.cat([sam_fg_feat, sam_bg_feat, dino_fg_feat, dino_bg_feat], dim=1)
        fused_feat = self.branch_fusion(branch_feats)
        
        # Add edge information
        fused_feat = fused_feat + edge_feat
        
        # Process with previous feature if available
        if prev_feat is not None:
            prev_feat = F.interpolate(prev_feat, size=curr_size, mode='bilinear', align_corners=False)
            fused_feat = torch.cat([fused_feat, prev_feat], dim=1)
        
        # Final ASPP processing
        out_feat = self.final_aspp(fused_feat)
        
        return out_feat

class Refiner(nn.Module):
    def __init__(self, inner_dim=64):
        super().__init__()
        
        # Multi-scale decoders
        self.decoder_64 = MultiScaleDecoder(inner_dim, 64)
        self.decoder_128 = MultiScaleDecoder(inner_dim, 128)
        self.decoder_256 = MultiScaleDecoder(inner_dim, 256)
        self.decoder_512 = MultiScaleDecoder(inner_dim, 512)
        
        # Final output layer with mask concatenation
        self.final_conv = nn.Sequential(
            nn.Conv2d(inner_dim + 2, inner_dim, 3, padding=1),
            nn.BatchNorm2d(inner_dim),
            nn.GELU(),
            nn.Conv2d(inner_dim, 1, 1)
        )
        
    def forward(self, edges, sam_mask, dino_mask, sam_feats, dino_feats):
        # Multi-scale processing
        feat_64 = self.decoder_64(
            edges[0], sam_mask, dino_mask,
            sam_feats[3], dino_feats[3]
        )
        
        feat_128 = self.decoder_128(
            edges[1], sam_mask, dino_mask,
            sam_feats[2], dino_feats[2],
            prev_feat=feat_64
        )
        
        feat_256 = self.decoder_256(
            edges[2], sam_mask, dino_mask,
            sam_feats[1], dino_feats[1],
            prev_feat=feat_128
        )
        
        feat_512 = self.decoder_512(
            edges[3], sam_mask, dino_mask,
            sam_feats[0], dino_feats[0],
            prev_feat=feat_256
        )
        
        # Prepare final masks
        sam_mask_512 = F.interpolate(sam_mask, size=(512, 512), mode='bilinear', align_corners=False)
        dino_mask_512 = F.interpolate(dino_mask, size=(512, 512), mode='bilinear', align_corners=False)
        
        # Final output with mask concatenation

        output = self.final_conv(torch.cat([feat_512, sam_mask_512, dino_mask_512], dim=1))
        
        return output

# 测试代码
def test_refiner():
    # 创建测试输入
    batch_size = 2
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建不同尺度的edge特征
    edges = [
        torch.randn(batch_size, 3, 64, 64),    # edge_64
        torch.randn(batch_size, 3, 128, 128),  # edge_128
        torch.randn(batch_size, 3, 256, 256),  # edge_256
        torch.randn(batch_size, 3, 512, 512)   # edge_512
    ]
    
    # 创建masks
    sam_mask = torch.randn(batch_size, 1, 256, 256)
    dino_mask = torch.randn(batch_size, 1, 64, 64)
    
    # 创建SAM特征 (4个层次)
    sam_feats = [
        torch.randn(batch_size, 256, 64, 64),  # layer 2
        torch.randn(batch_size, 256, 64, 64),  # layer 5
        torch.randn(batch_size, 256, 64, 64),  # layer 8
        torch.randn(batch_size, 256, 64, 64)   # layer 11
    ]
    
    # 创建DINO特征 (4个层次)
    dino_feats = [
        torch.randn(batch_size, 768, 64, 64),  # layer 2
        torch.randn(batch_size, 768, 64, 64),  # layer 5
        torch.randn(batch_size, 768, 64, 64),  # layer 8
        torch.randn(batch_size, 768, 64, 64)   # layer 11
    ]
    
    # 将所有tensor移到设备上
    edges = [edge.to(device) for edge in edges]
    sam_mask = sam_mask.to(device)
    dino_mask = dino_mask.to(device)
    sam_feats = [feat.to(device) for feat in sam_feats]
    dino_feats = [feat.to(device) for feat in dino_feats]
    
    # 创建模型
    model = Refiner(inner_dim=32).to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # 前向传播
    with torch.no_grad():
        output = model(edges, sam_mask, dino_mask, sam_feats, dino_feats)
    
    # 打印输出形状
    print(f"Output shape: {output.shape}")
    
    # 测试模型在训练模式下是否可以反向传播
    model.train()
    output = model(edges, sam_mask, dino_mask, sam_feats, dino_feats)
    loss = output.mean()
    loss.backward()
    print("Backward pass successful!")
    
    return model, output

if __name__ == '__main__':
    model, output = test_refiner()