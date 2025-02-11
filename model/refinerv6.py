import torch
import torch.nn as nn
import torch.nn.functional as F

# 保持原有的ASPP相关模块定义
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

class ScaleDecoder(nn.Module):
    def __init__(self, inner_dim, scale, atrous_rates):
        super().__init__()
        self.scale = scale
        
        # Edge encoder
        self.edge_encoder = nn.Sequential(
            nn.Conv2d(3, inner_dim, 3, padding=1),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # Feature fusion
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(256 + 768, inner_dim, 1, groups=8),
            nn.BatchNorm2d(inner_dim),
            nn.GELU()
        )
        
        # ASPP module
        aspp_in_channels = inner_dim * 4 + 2  # edge_feat + fused_feat + 2 masked_feats + 2 masks
        if scale > 64:  # 如果不是最底层，需要加入上一层的特征
            aspp_in_channels += inner_dim
        self.aspp = ASPP(aspp_in_channels, inner_dim, atrous_rates)
        
    def forward(self, edge, sam_mask, dino_mask, sam_feat, dino_feat, prev_feat=None):
        # 将所有输入resize到当前尺度
        edge = F.interpolate(edge, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        sam_mask = F.interpolate(sam_mask, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        dino_mask = F.interpolate(dino_mask, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        sam_feat = F.interpolate(sam_feat, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        dino_feat = F.interpolate(dino_feat, size=(self.scale, self.scale), mode='bilinear', align_corners=False)
        
        # 特征处理
        edge_feat = self.edge_encoder(edge)
        fused_feat = self.feature_fusion(torch.cat([sam_feat, dino_feat], dim=1))
        
        # Mask交互
        sam_masked_feat = fused_feat * sam_mask
        dino_masked_feat = fused_feat * dino_mask
        
        # 准备ASPP输入
        aspp_inputs = [edge_feat, fused_feat, sam_masked_feat, dino_masked_feat, 
                      sam_mask, dino_mask]
        if prev_feat is not None:
            prev_feat = F.interpolate(prev_feat, size=(self.scale, self.scale), 
                                    mode='bilinear', align_corners=False)
            aspp_inputs.append(prev_feat)
            
        x = torch.cat(aspp_inputs, dim=1)
        return self.aspp(x)

class Refiner(nn.Module):
    def __init__(self, inner_dim=64):
        super().__init__()
        
        # 多尺度decoder
        self.decoder_64 = ScaleDecoder(inner_dim, 64, [3, 6, 9])
        self.decoder_128 = ScaleDecoder(inner_dim, 128, [6, 12, 18])
        self.decoder_256 = ScaleDecoder(inner_dim, 256, [12, 24, 36])
        self.decoder_512 = ScaleDecoder(inner_dim, 512, [24, 48, 72])
        
        # 最终输出层
        self.final_conv = nn.Conv2d(inner_dim, 1, 1)
        
    def forward(self, edges, sam_mask, dino_mask, sam_feats, dino_feats):
        # 多尺度处理
        feat_64 = self.decoder_64(
            edges[0], sam_mask, dino_mask, 
            sam_feats[3], dino_feats[3]  # 使用第11层特征
        )
        
        feat_128 = self.decoder_128(
            edges[1], sam_mask, dino_mask,
            sam_feats[2], dino_feats[2],  # 使用第8层特征
            prev_feat=feat_64
        )
        
        feat_256 = self.decoder_256(
            edges[2], sam_mask, dino_mask,
            sam_feats[1], dino_feats[1],  # 使用第5层特征
            prev_feat=feat_128
        )
        
        feat_512 = self.decoder_512(
            edges[3], sam_mask, dino_mask,
            sam_feats[0], dino_feats[0],  # 使用第2层特征
            prev_feat=feat_256
        )
        
        # 最终输出
        output = self.final_conv(feat_512)
        
        return output

# 测试代码
if __name__ == '__main__':
    # 创建测试输入
    batch_size = 2
    
    # 创建4个尺度的edge特征
    edges = [
        torch.randn(batch_size, 3, 64, 64),
        torch.randn(batch_size, 3, 128, 128),
        torch.randn(batch_size, 3, 256, 256),
        torch.randn(batch_size, 3, 512, 512)
    ]
    
    sam_mask = torch.randn(batch_size, 1, 256, 256)
    dino_mask = torch.randn(batch_size, 1, 64, 64)
    
    # 创建4个SAM特征 (layers 2, 5, 8, 11)
    sam_feats = [
        torch.randn(batch_size, 256, 64, 64),  # layer 2
        torch.randn(batch_size, 256, 64, 64),  # layer 5
        torch.randn(batch_size, 256, 64, 64),  # layer 8
        torch.randn(batch_size, 256, 64, 64)   # layer 11
    ]
    
    # 创建4个DINO特征 (layers 2, 5, 8, 11)
    dino_feats = [
        torch.randn(batch_size, 768, 64, 64),  # layer 2
        torch.randn(batch_size, 768, 64, 64),  # layer 5
        torch.randn(batch_size, 768, 64, 64),  # layer 8
        torch.randn(batch_size, 768, 64, 64)   # layer 11
    ]
    
    # 创建Refiner模块
    refiner = Refiner(inner_dim=64)
    
    # 计算参数量
    print(f"Total parameters: {sum(p.numel() for p in refiner.parameters())}")
    
    # 前向传播
    output = refiner(edges, sam_mask, dino_mask, sam_feats, dino_feats)
    
    # 打印输出形状
    print(f"Final output shape: {output.shape}")