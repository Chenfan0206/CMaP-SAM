import torch
import torch.nn as nn
import torch.nn.functional as F
# from model.refinerv3 import Refiner
# from model.refinerv4 import Refiner
# from model.refinerv5 import Refiner
# from model.refinerv6 import Refiner
from model.refinerv7 import Refiner



from model.block import HybridFusion
from segment_anything.modeling.mask_decoderHQ import MaskDecoderHQ
import einops


class Reconstruct(nn.Module):
    def __init__(self, args,sam_dim, dino_dim, mask_decoder_state_dict):
        super(Reconstruct, self).__init__()
        
        # self.refiner = Refiner(sam_channel=sam_dim, dino_channel=dino_dim, 
                            #   inner_channel=64, dropout=0.1)
        # self.refiner = Refiner(inner_dim=32)
        self.refiner = Refiner(inner_dim=32)
        # self.dense_fusion = HybridFusion(channels=sam_dim)
        # self.kshot_weight = nn.Parameter(torch.tensor(1.0)) # type: ignore
        
 
        self.mask_decoder = MaskDecoderHQ(args.sam_type, mask_decoder_state_dict)
        
    def set_train_mode(self):
        # for module in self.children():
        #     module.train()
        # for p in self.parameters():
        #     p.requires_grad = True
        pass
    
    def forward_mask_decoder(self, query_feats, q_sparse_em, q_dense_em, interm_embeddings,hq_token_weight,prompt_encoder):

        ## 将 q_sparse_em, q_dense_em转化为[]的形式， 在batch维度上拆分
        # batch_size = q_sparse_em.shape[0]
        batch_size = query_feats.shape[0]


        # sparse_embeddings_list = q_sparse_em.split(1, dim=0)
        sparse_embeddings_list = q_sparse_em
        dense_embeddings_list = q_dense_em.split(1, dim=0)


        masks_sam, masks_hq = self.mask_decoder(
            image_embeddings=query_feats, # 4 256 64 64
            image_pe=[prompt_encoder.get_dense_pe() for _ in range(batch_size)],
            sparse_prompt_embeddings=sparse_embeddings_list,
            dense_prompt_embeddings=dense_embeddings_list, 
            multimask_output=False,
            interm_embeddings=interm_embeddings, # 4 个 torch.Size([1, 64, 64, 1024])
            hq_token_weight=hq_token_weight, # None
            return_all_hq_masks=  False
        ) # [2 1 256 256] [2 1 256 256]


        # postprocess_masks_hq = [m_hq.clone() for m_hq in masks_hq]
        # for i in range(len(postprocess_masks_hq)):
        #     # postprocess_masks_hq[i]= self.postprocess(output_masks=postprocess_masks_hq[i], ori_img_size=ori_img_size[i])
        #     postprocess_masks_hq[i]= self.postprocess(output_masks=postprocess_masks_hq[i], ori_img_size=ori_size)

        # return postprocess_masks_hq

        return masks_hq


    # def forward(self, batch, query_sam_feats_low0, query_sam_feat_last, query_dino, visual_fg_similarity,sparse_embedding_list, dense_embeddings, hq_token,prompt_encoder):
    #     img_size = batch["query_img"].shape[-2:]


    #     interm_embeddings = query_sam_feats_low0
    #     interm_embeddings = einops.rearrange(interm_embeddings, 'b c h w -> b h w c')

    #     logits = self.forward_mask_decoder(query_feats=query_sam_feat_last , q_sparse_em=sparse_embedding_list,q_dense_em= dense_embeddings,interm_embeddings=interm_embeddings, hq_token_weight = hq_token, prompt_encoder=prompt_encoder)# 2 个 [1 1 256 256]


    #     logits = F.interpolate(torch.cat(logits, dim=0), size=img_size, mode="bilinear", align_corners=False)


    #     logits_refine = self.refiner(sam_logit=logits, coarse_prior=visual_fg_similarity,sam_feats=query_sam_feat_last,dino_feats = query_dino, edge=batch["edge"], proposal = batch["query_sam_proposal"].float())

    #     return logits, logits_refine   


    def forward(self, batch, query_sam_feats_low0, query_sam_feat_last, query_dino,sparse_embedding_list, dense_embeddings, hq_token,prompt_encoder,query_coarse_priors,query_dino_258):
        img_size = batch["query_img"].shape[-2:]


        interm_embeddings = query_sam_feats_low0
        interm_embeddings = einops.rearrange(interm_embeddings, 'b c h w -> b h w c')

        logits = self.forward_mask_decoder(query_feats=query_sam_feat_last , q_sparse_em=sparse_embedding_list,q_dense_em= dense_embeddings,interm_embeddings=interm_embeddings, hq_token_weight = hq_token, prompt_encoder=prompt_encoder)# 2 个 [1 1 256 256]


        # logits = F.interpolate(torch.cat(logits, dim=0), size=img_size, mode="bilinear", align_corners=False)
        logits = torch.cat(logits, dim=0)
        

        # logits_refine = self.refiner(sam_logit=logits, query_coarse_priors=query_coarse_priors, sam_feats=query_sam_feat_last, dino_feats = query_dino, edge=batch["edge"],query_dino_258=query_dino_258)
        # logits_refine = self.refiner(
        #     edge=batch["edge"],
        #     coarse_mask = torch.cat([torch.sigmoid(logits), query_coarse_priors],dim=1),
        #     sam_feat = query_sam_feat_last,
        #     dino_feats = [
        #         query_dino_258[0],
        #         query_dino_258[1],
        #         query_dino_258[2],
        #         query_dino
        #     ]
        # )
        logits_refine = self.refiner(
            edges=[
                batch["edge_64"],
                batch["edge_128"],
                batch["edge_256"],
                batch["edge_512"]
            ],
            sam_mask = torch.sigmoid(logits),
            dino_mask = query_coarse_priors,
            sam_feats = [
                query_sam_feat_last,
                query_sam_feat_last,
                query_sam_feat_last,
                query_sam_feat_last,
            ],
            dino_feats = [
                query_dino_258[0],
                query_dino_258[1],
                query_dino_258[2],
                query_dino
            ]
        )
        
        return  F.interpolate(logits, size=img_size, mode="bilinear", align_corners=False), F.interpolate(logits_refine, size=img_size, mode="bilinear", align_corners=False)