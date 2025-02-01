r""" DFR: A Decompose-Fuse-Reconstruct Framework for Multi-Modal Few-Shot Segmentation
 """
import sys
sys.path.append("..")
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from .dfr_modules.decompose import Decompose
from .dfr_modules.fuse import Fuse
from .dfr_modules.reconstruct import Reconstruct



class DFR(nn.Module):
    def __init__(self, args, vlm_backbone_type, sam_type):
        super(DFR, self).__init__()

        sam_dim = 256
        lb_dim = 768
        dino_dim = 768
        self.args = args

        self.Decompose = Decompose(sam_type, vlm_backbone_type)
        self.Fuse = Fuse(args, sam_dim, lb_dim)
        self.Reconstruct = Reconstruct(args, sam_dim, dino_dim, self.Decompose.sam_model.mask_decoder.state_dict())
        del self.Decompose.sam_model.mask_decoder

        # self.reference_mode = args.reference_mode


    def set_train_mode(self):
        self.Decompose.set_train_mode()
        self.Fuse.set_train_mode()
        self.Reconstruct.set_train_mode()


    def set_val_mode(self):
        for module in self.children():
            module.eval()


        

    def forward(self, batch, training, benchmark="pascal"):
        # print(benchmark)
        bs = batch["query_img"].shape[0]
        img_size = batch["query_img"].shape[-2:]


        with torch.no_grad():
            query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity,voice_infos, text_infos = self.Decompose(batch)

        sparse_embedding_list, dense_embeddings, hq_token, constrastive_loss,query_coarse_priors = self.Fuse(
            batch = batch,
            visual_fg_similarity = visual_fg_similarity,
            support_sam_feats_last = support_sam_feat_last,
            sam_prompt_encoder = self.Decompose.sam_model.prompt_encoder,
            query_sam_feat_last = query_sam_feat_last,
            voice_infos = voice_infos,
            text_infos = text_infos,
            training = training
        )

        logits, logits_refine = self.Reconstruct(batch=batch,
            query_sam_feats_low0=query_sam_feat_low0,
            query_sam_feat_last=query_sam_feat_last,
            query_dino=query_dino,
            # visual_fg_similarity=visual_fg_similarity,
            sparse_embedding_list=sparse_embedding_list,
            dense_embeddings=dense_embeddings,
            hq_token=hq_token,
            prompt_encoder=self.Decompose.sam_model.prompt_encoder,
            query_coarse_priors=query_coarse_priors
        )

        return [logits, logits_refine], constrastive_loss






