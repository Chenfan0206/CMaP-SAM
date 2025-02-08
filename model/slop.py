r""" DFR: A Decompose-Fuse-Reconstruct Framework for Multi-Modal Few-Shot Segmentation
 """
import sys
sys.path.append("..")
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
from .dfr_modules.decompose import Decompose
from .dfr_modules.fuse import Fuse
from .dfr_modules.reconstruct import Reconstruct
from model.block import similarity_map_to_points



class SLOP(nn.Module):
    def __init__(self, args, vlm_backbone_type, sam_type):
        super(SLOP, self).__init__()

        sam_dim = 256
        lb_dim = 768
        dino_dim = 768
        self.args = args

        self.Decompose = Decompose(sam_type, vlm_backbone_type)
        # self.Fuse = Fuse(args, sam_dim, lb_dim)
        self.Reconstruct = Reconstruct(args, sam_dim, dino_dim, self.Decompose.sam_model.mask_decoder.state_dict())
        del self.Decompose.sam_model.mask_decoder
        
        self.learnable_token = torch.nn.Parameter(torch.randn(1, 256))
                
        self.softAdapter =  nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 256, kernel_size=1)
        )
        self.adapter_weight = nn.Parameter(torch.tensor(0.0)) # type: ignore    


    def set_train_mode(self):
        self.Decompose.set_train_mode()
        # self.Fuse.set_train_mode()
        self.Reconstruct.set_train_mode()


    def set_val_mode(self):
        for module in self.children():
            module.eval()
            
    
    def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
        sparse_embeddings, dense_embeddings = [], []
        # print("fg_mask", fg_mask.shape)
        # exit()
        for item in fg_mask: # batch 分开处理
            # 送入到similarity_map_to_points的item是[1 h w]
            # _item = item.unsqueeze(0)
            _item = item
            
            points,labels = similarity_map_to_points(_item, (1024,1024), t=0.9, down_sample= int(_item.shape[-1]/16))
            # print(len(points))
            coords_torch = torch.as_tensor(points, dtype=torch.float, device=fg_mask.device)
            labels_torch = torch.as_tensor(np.asarray(labels), dtype=torch.int, device=fg_mask.device)
            coords_torch, labels_torch = coords_torch[None, :, :], labels_torch[None, :]
            mask_input = torch.nn.functional.interpolate(_item.unsqueeze(0), size=(256,256), mode='bilinear', align_corners=False)
            try:
                sparse_embedding, dense_embedding = sam_prompt_encoder(points=(coords_torch, labels_torch), masks=mask_input, boxes=None, protos=None)
            except:
                sparse_embedding, dense_embedding = sam_prompt_encoder(points=None, masks=mask_input, boxes=None, protos=None)
            sparse_embeddings.append(sparse_embedding)
            dense_embeddings.append(dense_embedding)

        dense_embeddings = torch.cat(dense_embeddings, dim=0)        
        return sparse_embeddings, dense_embeddings
    


        

    def forward(self, batch, training, benchmark="pascal"):
        # print(benchmark)
        bs = batch["query_img"].shape[0]
        img_size = batch["query_img"].shape[-2:]


        with torch.no_grad():
            query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity = self.Decompose(batch)
        
        sparse_embeddings, dense_embeddings = self.similarity_2_points_2_sparse_dense(visual_fg_similarity, self.Decompose.sam_model.prompt_encoder)
        dense_embeddings = dense_embeddings + self.softAdapter(visual_fg_similarity)*self.adapter_weight
        
        logits, logits_refine = self.Reconstruct(batch=batch,
            query_sam_feats_low0=query_sam_feat_low0,
            query_sam_feat_last=query_sam_feat_last,
            query_dino=query_dino,
            sparse_embedding_list=sparse_embeddings,
            dense_embeddings=dense_embeddings,
            hq_token=self.learnable_token.expand(bs, -1),  # reshape from [1,c] to [bs,c]
            prompt_encoder=self.Decompose.sam_model.prompt_encoder,
            query_coarse_priors=visual_fg_similarity
        )

        # return [logits, logits_refine], constrastive_loss
        return logits, logits_refine
    






