import torch
import torch.nn as nn
import torch.nn.functional as F

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                                  stride=stride, padding=padding, groups=in_channels)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class SpatialNorm(nn.Module):
    def __init__(self, f_channels, control_channels):
        super().__init__()
        self.norm_layer = nn.GroupNorm(num_channels=f_channels, num_groups=16, eps=1e-6, affine=True)
        
        # Replace FC layers with conv layers to maintain spatial information
        self.conv_net = nn.Sequential(
            nn.Conv2d(control_channels, control_channels//4, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(control_channels//4, 2 * f_channels, kernel_size=3, padding=1)
        )

    def forward(self, f, control):
        modulation_params = self.conv_net(control)
        shift, scale = modulation_params.chunk(2, dim=1)
        
        norm_f = self.norm_layer(f)
        new_f = norm_f * (1 + scale) + shift
        return new_f



class Refiner(nn.Module):
    def __init__(self, sam_channel=768, dino_channel=768, inner_channel=64, dropout=0.1):
        super().__init__()
        
        self.sam_logit_encoder = DepthwiseSeparableConv(1, inner_channel)
        self.dino_feats_encoder = DepthwiseSeparableConv(dino_channel, inner_channel)
        self.edge_encoder = DepthwiseSeparableConv(3, inner_channel)


        self.dino_feats_norm = SpatialNorm(inner_channel, inner_channel)
        self.edge_norm = SpatialNorm(inner_channel, inner_channel)

        self.final_conv = DepthwiseSeparableConv(inner_channel*3 + 2, 1)

        self._init()


    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, sam_logit,query_coarse_priors, sam_feats, dino_feats, edge,query_dino_258):
        sam_logit = torch.sigmoid(sam_logit)
        target_size = sam_logit.shape[-2:]
        
        encoded_logit = self.sam_logit_encoder(sam_logit)
        encoded_dino_feats = F.interpolate(self.dino_feats_encoder(dino_feats), size=target_size, mode='bilinear', align_corners=False)
        encoded_edge = F.interpolate(self.edge_encoder(edge),size=target_size, mode='bilinear', align_corners=False)
        
        norm_dino_feats = self.dino_feats_norm(encoded_dino_feats, encoded_logit)
        norm_edge = self.edge_norm(encoded_edge, encoded_logit)

        output = self.final_conv(torch.cat([
            sam_logit,
            encoded_logit,
            torch.nn.functional.interpolate(query_coarse_priors, size=target_size, mode='bilinear', align_corners=False),
            norm_dino_feats,
            norm_edge,
        ], dim=1))
        
        return output

# Test the model
if __name__ == "__main__":
    batch = 4
    sam_channel = 256
    dino_channel = 256
    inner_channel = 64

    # Create sample inputs
    sam_logit = torch.randn(batch, 1, 256, 256)
    sam_feats = torch.randn(batch, sam_channel, 64, 64)
    dino_feats = torch.randn(batch, dino_channel, 64, 64)
    proposal = torch.randn(batch, 64, 64, 64)
    edge = torch.randn(batch, 3, 256, 256)

    # Initialize model
    model = Refiner()
    
    # Forward pass
    output = model(sam_logit, sam_feats, dino_feats, proposal, edge)
    print(f"Output shape: {output.shape}")  # Should be [4, 1, 256, 256]