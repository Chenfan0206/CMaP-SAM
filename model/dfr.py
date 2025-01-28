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
        self.Fuse = Fuse(sam_dim, lb_dim)
        self.Reconstruct = Reconstruct(args, sam_dim, dino_dim, self.Decompose.sam_model.mask_decoder.state_dict())
        del self.Decompose.sam_model.mask_decoder


        
    def set_train_mode(self):
        self.Decompose.set_train_mode()
        self.Fuse.set_train_mode()
        self.Reconstruct.set_train_mode()


    def set_val_mode(self):
        for module in self.children():
            module.eval()
        


    def get_visual_prototype_and_similarity(self, query_feat, support_feats, support_masks):
        _fg = []
        # _bg = []
        # query_feat: [b c h w] 
        # support_masks B N H W
        # support_feats b n c h w
        # 
        # # side = int(sm.shape[1] ** 0.5) # square output
        # side = int(query_feat.shape[1] ** 0.5)
        # query_feat = einops.rearrange(query_feat, 'b (h w) c -> b c h w', h=side)
        query_feat = torch.relu(query_feat)
        query_feat_norm = query_feat / (query_feat.norm(dim=1, keepdim=True)+1e-8)

        fg_support_masks = F.interpolate(support_masks,size=support_feats.shape[-2:],mode="bilinear",align_corners=False)
        Aqq, Aqs = self.get_affinit(query_feat_norm, support_feats, fg_support_masks)

        
        fg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), fg_support_masks).squeeze(-1).squeeze(-1)
        fg_support_proto_norm = fg_support_proto / fg_support_proto.norm(dim=2, keepdim=True)
        
        fg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, fg_support_proto_norm)
        _max = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='min')
        fg_sm = (fg_sm - _min) / (_max - _min + 1e-8)
        fg_sm = torch.where(torch.isnan(fg_sm.float()), torch.zeros_like(fg_sm), fg_sm)
        # fg_sm = fg_sm**2

        # bg_support_masks = 1 - fg_support_masks
        # bg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), bg_support_masks).squeeze(-1).squeeze(-1)
        # bg_support_proto_norm = bg_support_proto / bg_support_proto.norm(dim=2, keepdim=True)

        # bg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, bg_support_proto_norm)
        # bg_sm = bg_sm* (1-fg_sm)
        # _max = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='max')
        # _min = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='min')
        # bg_sm = (bg_sm - _min) / (_max - _min + 1e-8)
        # bg_sm = torch.where(torch.isnan(bg_sm.float()), torch.zeros_like(bg_sm), bg_sm)

        # bg_sm = bg_sm* (1-fg_sm)
        # _max = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='max')
        # _min = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='min')
        # bg_sm = (bg_sm - _min) / (_max - _min + 1e-8)
        # bg_sm = torch.where(torch.isnan(bg_sm.float()), torch.zeros_like(bg_sm), bg_sm)


        # fg_sm = self.affinity_enhance(Aqq, fg_sm)
        # bg_sm = self.affinity_enhance(Aqq, bg_sm)

        _fg.append(fg_sm)
        # _bg.append(bg_sm)
        for i in range(1):
            fg_sm = self.affinity_enhance(Aqq, fg_sm)
            _fg.append(fg_sm)
            # bg_sm = self.affinity_enhance(Aqq, bg_sm)
            # _bg.append(bg_sm)
        
        tmp = self.affinity_enhance_qs(Aqs, fg_support_masks)
        _fg.append(tmp)
        _fg.append(self.affinity_enhance(Aqq, tmp))

        # tmp = self.affinity_enhance_qs(Aqs, bg_support_masks)
        # _bg.append(tmp)
        # _bg.append(self.affinity_enhance(Aqq, tmp))

        # return fg_support_proto, bg_support_proto, fg_sm, bg_sm, Aqq
        # return fg_support_proto, bg_support_proto, fg_sm_qs, bg_sm_qs, Aqq

        # return fg_support_proto, bg_support_proto, torch.cat(_fg,dim=1), torch.cat(_bg,dim=1),Aqq
        return fg_support_proto, torch.cat(_fg,dim=1)
    


    

    def forward(self, batch, training, benchmark="pascal_all"):
        # print(benchmark)
        bs = batch["query_img"].shape[0]
        img_size = batch["query_img"].shape[-2:]


        with torch.no_grad():
            query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity = self.Decompose(batch)

        sparse_embedding_list, dense_embeddings, hq_token, constrastive_loss = self.Fuse(
            batch = batch,
            visual_fg_similarity = visual_fg_similarity,
            support_sam_feats_last = support_sam_feat_last,
            sam_prompt_encoder = self.Decompose.sam_model.prompt_encoder,
            query_sam_feat_last = query_sam_feat_last
        )

        logits, logits_refine = self.Reconstruct(batch=batch,
            query_sam_feats_low0=query_sam_feat_low0,
            query_sam_feat_last=query_sam_feat_last,
            query_dino=query_dino,
            visual_fg_similarity=visual_fg_similarity,
            sparse_embedding_list=sparse_embedding_list,
            dense_embeddings=dense_embeddings,
            hq_token=hq_token,
            prompt_encoder=self.Decompose.sam_model.prompt_encoder
        )

        return [logits, logits_refine], constrastive_loss






