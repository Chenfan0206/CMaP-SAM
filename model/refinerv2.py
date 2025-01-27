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

class Refiner(nn.Module):
    def __init__(self, sam_channel=768, dino_channel=768, inner_channel=64, dropout=0.1):
        super().__init__()
        
        # 1. Encode all inputs to inner_channel using depthwise separable convs
        self.sam_logit_encoder = DepthwiseSeparableConv(1, inner_channel)
        self.sam_feats_encoder = DepthwiseSeparableConv(sam_channel, inner_channel)
        self.dino_feats_encoder = DepthwiseSeparableConv(dino_channel, inner_channel)
        self.proposal_encoder = DepthwiseSeparableConv(64, inner_channel) 
        self.edge_encoder = DepthwiseSeparableConv(3, inner_channel)

        # For processing auxiliary features
        self.dropout = nn.Dropout(dropout)
        
        # 3. Process concatenated features
        self.process_conv = DepthwiseSeparableConv(inner_channel * 5, inner_channel)
        
        # 4. Final output conv
        self.final_conv = DepthwiseSeparableConv(inner_channel + 1, 1)

    def forward(self, sam_logit, sam_feats, dino_feats, proposal, edge):
        # Upsample features to match sam_logit size if needed
        sam_logit = torch.sigmoid(sam_logit)
        target_size = sam_logit.shape[-2:]
        
        # 1. Encode all inputs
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
        
        # 2. Concatenate auxiliary features with dropout
        aux_feats = torch.cat([
            encoded_sam_feats,
            encoded_dino_feats,
            encoded_proposal,
            encoded_edge
        ], dim=1)
        aux_feats = self.dropout(aux_feats)
        
        # Concatenate all features
        all_feats = torch.cat([encoded_logit, aux_feats], dim=1)
        
        # 3. Process concatenated features
        processed = self.process_conv(all_feats)
        
        # 4. Final output
        output = self.final_conv(torch.cat([processed, sam_logit], dim=1))
        
        return output

# Test the model
if __name__ == "__main__":
    batch = 4
    sam_channel = 768
    dino_channel = 768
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