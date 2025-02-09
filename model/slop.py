r""" SLOP-SAM: Markov Steady-state Location Prior for SAM-driven Few-shot Segmentation
 """
import sys
sys.path.append("..")
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
from .slop_modules.markov import Markov
from .slop_modules.fuse import Fuse
from .slop_modules.reconstruct import Reconstruct

class SLOP(nn.Module):
    def __init__(self, args, vlm_backbone_type, sam_type):
        super(SLOP, self).__init__()
        sam_dim = 256
        dino_dim = 768
        self.args = args
        self.Markov = Markov(sam_type, vlm_backbone_type,args)
        self.Reconstruct = Reconstruct(args, sam_dim, dino_dim, self.Markov.sam_model.mask_decoder.state_dict())
        del self.Markov.sam_model.mask_decoder
        self.learnable_token = torch.nn.Parameter(torch.randn(1, sam_dim))
        self.softAdapter =  nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 256, kernel_size=1)
        )
        self.adapter_weight = nn.Parameter(torch.tensor(0.0)) # type: ignore    

    def set_train_mode(self):
        self.Markov.set_train_mode()
        self.Reconstruct.set_train_mode()

    def set_val_mode(self):
        for module in self.children():
            module.eval()
            
    def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
        sparse_embeddings, dense_embeddings = [], []
        for item in fg_mask: 
            sparse_embedding, dense_embedding = sam_prompt_encoder(points=None, masks=torch.nn.functional.interpolate(item.unsqueeze(0), size=(256,256), mode='bilinear', align_corners=False), boxes=None, protos=None)
            sparse_embeddings.append(sparse_embedding)
            dense_embeddings.append(dense_embedding)
        return sparse_embeddings, torch.cat(dense_embeddings, dim=0)
    
    def forward(self, batch, training, benchmark="pascal"):
        bs = batch["query_img"].shape[0]
        img_size = batch["query_img"].shape[-2:]
        with torch.no_grad():
            query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity = self.Markov(batch)
        sparse_embeddings, dense_embeddings = self.similarity_2_points_2_sparse_dense(visual_fg_similarity, self.Markov.sam_model.prompt_encoder)
        dense_embeddings = dense_embeddings + self.softAdapter(visual_fg_similarity)*self.adapter_weight
        logits, logits_refine = self.Reconstruct(batch=batch,
            query_sam_feats_low0=query_sam_feat_low0,
            query_sam_feat_last=query_sam_feat_last,
            query_dino=query_dino,
            sparse_embedding_list=sparse_embeddings,
            dense_embeddings=dense_embeddings,
            hq_token=self.learnable_token.expand(bs, -1),  # reshape from [1,c] to [bs,c]
            prompt_encoder=self.Markov.sam_model.prompt_encoder,
            query_coarse_priors=visual_fg_similarity
        )
        return logits, logits_refine
    






