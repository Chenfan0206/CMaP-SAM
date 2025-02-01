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
        # control features are used to generate spatial-aware modulation parameters
        modulation_params = self.conv_net(control)
        shift, scale = modulation_params.chunk(2, dim=1)
        
        norm_f = self.norm_layer(f)
        new_f = norm_f * (1 + scale) + shift
        return new_f



class Refiner(nn.Module):
    def __init__(self, sam_channel=768, dino_channel=768, inner_channel=64, dropout=0.1):
        super().__init__()
        
        # 1. Encode all inputs to inner_channel using depthwise separable convs
        self.sam_logit_encoder = DepthwiseSeparableConv(1, inner_channel)
        self.sam_feats_encoder = DepthwiseSeparableConv(sam_channel, inner_channel)
        self.dino_feats_encoder = DepthwiseSeparableConv(dino_channel, inner_channel)
        self.proposal_encoder = DepthwiseSeparableConv(64, inner_channel) 
        self.edge_encoder = DepthwiseSeparableConv(3, inner_channel)
        self.coarse_prior_encoder = DepthwiseSeparableConv(20, inner_channel)


        # Spatial normalization layers controlled by encoded sam_logit
        self.sam_feats_norm = SpatialNorm(inner_channel, inner_channel)
        self.dino_feats_norm = SpatialNorm(inner_channel, inner_channel)
        self.proposal_norm = SpatialNorm(inner_channel, inner_channel)
        self.edge_norm = SpatialNorm(inner_channel, inner_channel)
        self.coarse_prior_norm = SpatialNorm(inner_channel, inner_channel)

        # For processing auxiliary features
        self.dropout = nn.Dropout(dropout)
        
        # Final processing
        self.fusion_conv = DepthwiseSeparableConv(inner_channel * 6+1, inner_channel)
        self.final_conv = DepthwiseSeparableConv(inner_channel*2 + 1, 1)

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

    def forward(self, sam_logit,query_coarse_priors, sam_feats, dino_feats, proposal, edge):
        # Upsample features to match sam_logit size if needed
        sam_logit = torch.sigmoid(sam_logit)
        target_size = sam_logit.shape[-2:]
        
        # 1. Enc# 1. Encode all inputs
        # coarse_priors = torch.cat([F.interpolate(coarse_prior, size=target_size, mode='bilinear', align_corners=False), sam_logit], dim=1)
        # encoded_logit = self.sam_logit_encoder(coarse_priors)
        encoded_logit = self.sam_logit_encoder(sam_logit)

        
        # Encode and upsample other features
        encoded_sam_feats = F.interpolate(self.sam_feats_encoder(sam_feats), 
                                        size=target_size, mode='bilinear', align_corners=False)
        encoded_dino_feats = F.interpolate(self.dino_feats_encoder(dino_feats), 
                                         size=target_size, mode='bilinear', align_corners=False)
        encoded_proposal = F.interpolate(self.proposal_encoder(proposal), 
                                       size=target_size, mode='bilinear', align_corners=False)
        encoded_edge = F.interpolate(self.edge_encoder(edge), 
                                  size=target_size, mode='bilinear', align_corners=False)
        encoded_coarse_prior = F.interpolate(self.coarse_prior_encoder(query_coarse_priors), 
                                  size=target_size, mode='bilinear', align_corners=False)
        
        # 2. Apply spatial normalization using encoded_logit as control
        norm_sam_feats = self.sam_feats_norm(encoded_sam_feats, encoded_logit)
        norm_dino_feats = self.dino_feats_norm(encoded_dino_feats, encoded_logit)
        norm_proposal = self.proposal_norm(encoded_proposal, encoded_logit)
        norm_edge = self.edge_norm(encoded_edge, encoded_logit)
        norm_coarse_prior = self.coarse_prior_norm(encoded_coarse_prior, encoded_logit)
        
        # 3. Concatenate and process auxiliary features
        aux_feats = torch.cat([
            # coarse_priors,
            sam_logit,
            encoded_logit,
            norm_sam_feats,
            norm_dino_feats,
            norm_proposal,
            norm_edge,
            norm_coarse_prior
        ], dim=1)
        aux_feats = self.dropout(aux_feats)
        fused_aux_feats = self.fusion_conv(aux_feats)
        
        # 4. Final output - concatenate with original sam_logit
        output = self.final_conv(torch.cat([fused_aux_feats,sam_logit, encoded_logit], dim=1))
        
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