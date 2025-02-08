import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry
from mmpretrain import get_model
import einops
import os
import cv2
import numpy as np
from model.block import Weighted_GAP_Nway, unnorm, visualize_proposals_with_points_batch,reorder_vectors_efficient
# from model.block import find_proposals as find_proposals
from model.block import find_proposals_v2 as find_proposals




class Decompose(nn.Module):
    def __init__(self, sam_type, vlm_backbone_type):
        super(Decompose, self).__init__()
        
        sam_ckpts = {
            "vit_h": "pretrained/sam_vit_h_4b8939.pth",
            "vit_l": "pretrained/sam_vit_l_0b3195.pth",
            "vit_b": "pretrained/sam_vit_b_01ec64.pth"
        }
        
        self.sam_model = sam_model_registry[sam_type](sam_ckpts[sam_type])

        self.image_encoder = get_model(vlm_backbone_type, pretrained=True)
        self.image_encoder.backbone.out_indices = [11] # type: ignore
        self.image_encoder.backbone.out_type = 'featmap'  # type: ignore

    
    def set_train_mode(self):
        for p in self.sam_model.parameters():
            p.requires_grad = False
        for p in self.image_encoder.parameters():  # type: ignore
            p.requires_grad = False
        self.sam_model.eval()
        self.image_encoder.eval()  # type: ignore
        


    def get_sam_feats(self, batch):
        bs = batch["query_img"].shape[0]
        query_sam_feat_low0, query_sam_feat_last = self.sam_model.image_encoder.forward_all_stage(torch.nn.functional.interpolate(batch["query_img"], size=(1024,1024), mode='bilinear', align_corners=False))

        _support_img = einops.rearrange(batch["support_imgs"], 'b n c h w -> (b n) c h w')
        _support_img = torch.nn.functional.interpolate(_support_img, size=(1024,1024), mode='bilinear', align_corners=False)
        _, support_sam_feat_last = self.sam_model.image_encoder.forward_all_stage(_support_img)
        support_sam_feat_last = einops.rearrange(support_sam_feat_last, '(b n) c h w -> b n c h w', b=bs)

        return query_sam_feat_low0, query_sam_feat_last, support_sam_feat_last
        
    def get_dino_feat(self, batch):
        if "query_dino_feat" in batch and "support_dino_feats" in batch:
            return batch["query_dino_feat"], batch["support_dino_feats"]
        else:
        
            bs = batch["query_img"].shape[0]
            query_dino = self.image_encoder.extract_feat(torch.nn.functional.interpolate(batch["query_img"], size=(896,896), mode='bilinear', align_corners=False))[-1] # type: ignore

            _support_img = einops.rearrange(batch["support_imgs"], 'b n c h w -> (b n) c h w')
            _support_img = torch.nn.functional.interpolate(_support_img, size=(896,896), mode='bilinear', align_corners=False)
            support_dino = self.image_encoder.extract_feat(_support_img)[-1] # type: ignore
            support_dino = einops.rearrange(support_dino, '(b n) c h w -> b n c h w', b=bs)
            
            return query_dino, support_dino
        
    def get_voice_proposals(self, batch):

        voice_proposals,voice_points,topk = find_proposals(batch['query_languagebind_feats_each_proposal'], reorder_vectors_efficient(batch["voices"], batch['class_id']).contiguous(), batch['query_sam_proposal'],threshold=0.7)
        # visualize_proposals_with_points_batch(voice_proposals,voice_points,batch,save_dir='mine/ignore/voice-mask/proposals_with_points-new3')
        return voice_proposals,voice_points,topk

    def get_text_proposals(self, batch):
        # text_proposals,text_points,topk = find_proposals(batch['query_languagebind_feats_each_proposal'], batch['text_embedding'][:,0], batch['query_sam_proposal'],threshold=0.35)

        text_proposals,text_points,topk = find_proposals(batch['query_languagebind_feats_each_proposal'], batch['text_embedding'][:,0:21], batch['query_sam_proposal'],threshold=0.9)

        # visualize_proposals_with_points_batch(text_proposals,text_points,batch,save_dir='mine/ignore/text-mask/proposals_with_points-new')
        return text_proposals,text_points,topk
    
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
        
        return fg_support_proto, fg_sm
        
        # tmp = self.affinity_enhance_qs(Aqs, fg_support_masks)
        # _fg.append(tmp)
        # _fg.append(self.affinity_enhance(Aqq, tmp))

        # tmp = self.affinity_enhance_qs(Aqs, bg_support_masks)
        # _bg.append(tmp)
        # _bg.append(self.affinity_enhance(Aqq, tmp))

        # return fg_support_proto, bg_support_proto, fg_sm, bg_sm, Aqq
        # return fg_support_proto, bg_support_proto, fg_sm_qs, bg_sm_qs, Aqq

        # return fg_support_proto, bg_support_proto, torch.cat(_fg,dim=1), torch.cat(_bg,dim=1),Aqq
        # return fg_support_proto, torch.cat(_fg,dim=1)
    

    def get_affinit(self, query_feat_norm, support_feats, support_masks):
        Aqq = torch.einsum('b c h w, b c x y -> b h w x y', query_feat_norm, query_feat_norm)
        # print("Aqq.shape", Aqq.shape, Aqq.max(), Aqq.min())
        # exit()
        masked_support_feats = torch.relu(support_feats * support_masks.unsqueeze(2)) # 8 1 512 32 32
        masked_support_feats = masked_support_feats/(masked_support_feats.norm(dim=2, keepdim=True)+1e-8)
        Aqs = torch.einsum('b c h w, b n c x y -> b n h w x y', query_feat_norm, masked_support_feats)
        return Aqq, Aqs
    


    
    def affinity_enhance(self, A, mask):
        # A : b H W H W
        # mask : B N H W
        h = mask.shape[-2]
        A = einops.rearrange(A, 'b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)')
        mask = einops.rearrange(mask, 'b n h w -> b n (h w)')
        tmp = torch.einsum('bxy, bny -> bnx', torch.softmax(A, dim=-1), mask)

        _min = einops.reduce(tmp, 'b n x -> b n ()', reduction='min')
        _max = einops.reduce(tmp, 'b n x -> b n ()', reduction='max')
        tmp = (tmp - _min) / (_max - _min + 1e-8)
        tmp = torch.where(torch.isnan(tmp.float()), torch.zeros_like(tmp), tmp)
        tmp = einops.rearrange(tmp, 'b n (h w) -> b n h w', h=h)
        return tmp



    def affinity_enhance_qs(self, A, mask):
        # A : b N H W H W
        # mask : B N H W

        # print("A.shape", A.shape)
        # print("mask.shape", mask.shape)
        # A.shape torch.Size([8, 1, 32, 32, 32, 32])
        # mask.shape torch.Size([8, 1, 32, 32])   
        # exit()
        # print("mask.shape", mask.shape, mask.max(), mask.min())
        # print("A.shape", A.shape, A.max(), A.min())
        # exit()

        h = mask.shape[-2]
        A = einops.rearrange(A, 'b n h1 w1 h2 w2 -> b n (h1 w1) (h2 w2)')
        mask = einops.rearrange(mask, 'b n h w -> b n (h w)')
        tmp = torch.einsum('bnxy, bny -> bnx', torch.softmax(A, dim=-1), mask)

        _min = einops.reduce(tmp, 'b n x -> b n ()', reduction='min')
        _max = einops.reduce(tmp, 'b n x -> b n ()', reduction='max')
        tmp = (tmp - _min) / (_max - _min + 1e-8)
        tmp = torch.where(torch.isnan(tmp.float()), torch.zeros_like(tmp), tmp)
        tmp = einops.rearrange(tmp, 'b n (h w) -> b n h w', h=h)
        # print("tmp.shape", tmp.shape, tmp.max(), tmp.min())
        # exit()
        return tmp


    def visualize_similarity_maps(self, query_img, _fg, saved_dir='logs/lung/20241222-vis', prefix='pascal'):
        """Visualize similarity maps alongside the original image
        
        Args:
            query_img: Original query image tensor (B,C,H,W)
            _fg: Foreground similarity maps (B,N,H,W) 
            _bg: Background similarity maps (B,N,H,W)
            saved_dir: Directory to save visualization
            prefix: Prefix for saved filename
        """
        os.makedirs(saved_dir, exist_ok=True)

        # Process query image
        unnorm_img = unnorm(query_img) # rgb bchw 
        unnorm_img_vis = einops.rearrange(unnorm_img, 'b c h w -> (b h) w c')
        unnorm_img_vis = cv2.cvtColor((unnorm_img_vis.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)

        # Process foreground similarity maps
        num_fg_prior = _fg.shape[1]
        fg_similarity_map_vis = (einops.rearrange(_fg, 'b n h w -> (b h) (n w)').detach().cpu().numpy()*255).astype('uint8')
        fg_similarity_map_vis = cv2.applyColorMap(fg_similarity_map_vis, cv2.COLORMAP_JET)
        fg_similarity_map_vis = cv2.resize(fg_similarity_map_vis, (unnorm_img_vis.shape[1]*num_fg_prior, unnorm_img_vis.shape[0]))
        # # Process background similarity maps
        # num_bg_prior = _bg.shape[1] 
        # bg_similarity_map_vis = (einops.rearrange(_bg, 'b n h w -> (b h) (n w)').detach().cpu().numpy()*255).astype('uint8')
        # bg_similarity_map_vis = cv2.applyColorMap(bg_similarity_map_vis, cv2.COLORMAP_JET)
        # bg_similarity_map_vis = cv2.resize(bg_similarity_map_vis, (unnorm_img_vis.shape[1]*num_bg_prior, unnorm_img_vis.shape[0]))

        # # Combine visualizations
        # _all = [unnorm_img_vis, fg_similarity_map_vis, bg_similarity_map_vis]
        # for item in _all:
        #     print(item.shape)
        # exit()
        # vis = np.concatenate([unnorm_img_vis, fg_similarity_map_vis, bg_similarity_map_vis], axis=1)
        vis = np.concatenate([unnorm_img_vis, fg_similarity_map_vis], axis=1)
        
        save_path = os.path.join(saved_dir, f"{prefix}_visual_similarity_A.jpg")

        cv2.imwrite(save_path, vis)
        print(f"Similarity maps visualization saved to: {save_path}")


    def forward(self, batch):
        query_sam_feat_low0, query_sam_feat_last, support_sam_feat_last = self.get_sam_feats(batch)
        query_dino, support_dino = self.get_dino_feat(batch)


        visual_fg_prototype, visual_fg_similarity = self.get_visual_prototype_and_similarity(query_dino, support_dino, batch["support_masks"])

        # self.visualize_similarity_maps(batch["query_img"], visual_fg_similarity, saved_dir='logs/dfr/20250127-vis', prefix='dino')
        # text_infos  = self.get_text_proposals(batch)
        # voice_infos = self.get_voice_proposals(batch)
        # voice_proposals,voice_points, voice_topk_proposals = self.get_voice_proposals(batch)
        # text_proposals, text_points, text_topk_proposals  = self.get_text_proposals(batch)


        # return query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity, voice_infos, text_infos
    
        return query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity
    



