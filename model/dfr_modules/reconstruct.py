import torch
import torch.nn as nn
import torch.nn.functional as F
from .refinerv3 import Refiner
from .block import HybridFusion


class Reconstruct(nn.Module):
    def __init__(self, sam_dim, dino_dim):
        super(Reconstruct, self).__init__()
        
        self.refiner = Refiner(sam_channel=sam_dim, dino_channel=dino_dim, 
                              inner_channel=64, dropout=0.1)
        self.dense_fusion = HybridFusion(channels=sam_dim)
        self.kshot_weight = nn.Parameter(torch.tensor(1.0))
        
        self.dense_embedding_fusion = nn.Sequential(
            nn.Conv2d(sam_dim*2, sam_dim, kernel_size=3, padding=1, groups=8),
            nn.GELU(),)
        

                self.sam_model.mask_decoder = MaskDecoderHQ(sam_type, self.sam_model.mask_decoder.state_dict())