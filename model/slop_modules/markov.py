import torch
import torch.nn as nn
import torch.nn.functional as F
from segment_anything import sam_model_registry
from mmpretrain import get_model
import einops
import os
import cv2
import numpy as np
from model.block import Weighted_GAP_Nway, unnorm
import time
import random



class Markov(nn.Module):
    def __init__(self, sam_type, vlm_backbone_type, args):
        super(Markov, self).__init__()
        
        sam_ckpts = {
            "vit_h": "pretrained/sam_vit_h_4b8939.pth",
            "vit_l": "pretrained/sam_vit_l_0b3195.pth",
            "vit_b": "pretrained/sam_vit_b_01ec64.pth"
        }
        self.sam_model = sam_model_registry[sam_type](sam_ckpts[sam_type])
        self.image_encoder = get_model(vlm_backbone_type, pretrained=True)
        self.image_encoder.backbone.out_indices = [2,5,8,11] # type: ignore
        # self.image_encoder.backbone.out_indices = [11] # type: ignore
        
        self.image_encoder.backbone.out_type = 'featmap'  # type: ignore
        self.args = args

    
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
            # query_dino = self.image_encoder.extract_feat(torch.nn.functional.interpolate(batch["query_img"], size=(896,896), mode='bilinear', align_corners=False))[-1] # type: ignore
            query_dino = self.image_encoder.extract_feat(torch.nn.functional.interpolate(batch["query_img"], size=(896,896), mode='bilinear', align_corners=False)) # type: ignore
            
            query_dino_258 = query_dino[:-1]
            query_dino = query_dino[-1]
            

            _support_img = einops.rearrange(batch["support_imgs"], 'b n c h w -> (b n) c h w')
            _support_img = torch.nn.functional.interpolate(_support_img, size=(896,896), mode='bilinear', align_corners=False)
            support_dino = self.image_encoder.extract_feat(_support_img)[-1] # type: ignore
            support_dino = einops.rearrange(support_dino, '(b n) c h w -> b n c h w', b=bs)
            
            return query_dino, support_dino, query_dino_258
        

    
    def compute_steady_state(self, Aqq, prior_0, **kwargs):
        b, h1, w1, h2, w2 = Aqq.shape
        assert h1 == h2 and w1 == w2, "Spatial dimensions must match"
        assert prior_0.shape == (b, 1, h1, w1), "Prior shape mismatch"
        max_iter = kwargs.get('max_iter', 100)
        tol = kwargs.get('tol', 1e-6)
        tao = kwargs.get('tao', 0.1)
        alpha = kwargs.get('alpha', 0.9)
        # print(alpha, tao)
        A_softmax = torch.softmax(einops.rearrange(Aqq/tao, 'b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)'), dim=-1)        
        prior_0 = einops.rearrange(prior_0, 'b n h w -> b n (h w)')  # [b, 1, hw]
        _states = [prior_0]
        x = prior_0
        for _id in range(max_iter):
            tmp = torch.einsum('bxy,bny->bnx', A_softmax, x)
            _min = einops.reduce(tmp, 'b n x -> b n ()', reduction='min')
            _max = einops.reduce(tmp, 'b n x -> b n ()', reduction='max')
            tmp = (tmp - _min) / (_max - _min + 1e-8)
            tmp = alpha * _states[0] + (1 - alpha) * tmp            
            # tmp = alpha * _states[-1] + (1 - alpha) * tmp
            
            _min = einops.reduce(tmp, 'b n x -> b n ()', reduction='min')
            _max = einops.reduce(tmp, 'b n x -> b n ()', reduction='max')
            tmp = (tmp - _min) / (_max - _min + 1e-8)
            
            tmp = torch.where(torch.isnan(tmp.float()), torch.zeros_like(tmp), tmp)
            if torch.max(torch.abs(tmp - x)) < tol:
                break
            x = tmp
            _states.append(x)
        # print(_id)
        _states = [einops.rearrange(state, 'b n (h w) -> b n h w', h=h1) for state in _states]
        return  _states 
    
    
    
    def get_visual_prototype_and_similarity(self, query_feat, support_feats, support_masks,training):
        _fg = []
        _bg = []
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

        
        fg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), fg_support_masks).squeeze(-1).squeeze(-1)
        fg_support_proto_norm = fg_support_proto / fg_support_proto.norm(dim=2, keepdim=True)
        
        
        
        state_0 = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, fg_support_proto_norm)
        _max = einops.reduce(state_0, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(state_0, 'b n h w -> b n () ()', reduction='min')
        state_0 = (state_0 - _min) / (_max - _min + 1e-8)
        state_0 = torch.where(torch.isnan(state_0.float()), torch.zeros_like(state_0), state_0)
        
    
        transition_matrix, Aqs = self.get_transition_matrix(query_feat, support_feats, fg_support_masks)
        transition_matrix = self.sparsify_transitions(transition_matrix, top_k=self.args.topk)         
        
        max_iter=random.randint(1, 32) if training else 32
        if training:
            max_iter = random.randint(1, 32) if random.random() < 0.5 else 32
        else:
            max_iter = 32
        steady_state = self.compute_steady_state(transition_matrix, state_0, max_iter=max_iter, tol=1e-6, alpha=self.args.alpha, tao=self.args.temperature)
        
        bg_support_masks = 1 - fg_support_masks
        bg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), bg_support_masks).squeeze(-1).squeeze(-1)
        bg_support_proto_norm = bg_support_proto / bg_support_proto.norm(dim=2, keepdim=True)

        bg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, bg_support_proto_norm)
        _max = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='min')
        bg_sm = (bg_sm - _min) / (_max - _min + 1e-8)
        bg_sm = torch.where(torch.isnan(bg_sm.float()), torch.zeros_like(bg_sm), bg_sm)

        bg_sm = bg_sm* (1-state_0)
        _max = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='min')
        bg_sm = (bg_sm - _min) / (_max - _min + 1e-8)
        bg_sm = torch.where(torch.isnan(bg_sm.float()), torch.zeros_like(bg_sm), bg_sm)
        
        
        return fg_support_proto, torch.cat(steady_state,dim=1), bg_sm

        
    def get_transition_matrix(self, query_feat_norm, support_feats, support_masks):
        Aqq = torch.einsum('b c h w, b c x y -> b h w x y', query_feat_norm, query_feat_norm)
        # print("Aqq.shape", Aqq.shape, Aqq.max(), Aqq.min())
        # exit()
        masked_support_feats = torch.relu(support_feats * support_masks.unsqueeze(2)) # 8 1 512 32 32
        masked_support_feats = masked_support_feats/(masked_support_feats.norm(dim=2, keepdim=True)+1e-8)
        Aqs = torch.einsum('b c h w, b n c x y -> b n h w x y', query_feat_norm, masked_support_feats)
        return Aqq, Aqs
    
    def sparsify_transitions(self, Aqq, top_k=100):
        b, h, w, h2, w2 = Aqq.shape
        assert h == h2 and w == w2, "Spatial dimensions must match"
        Aqq_flat = Aqq.view(b, h*w, h*w)
        values, indices = torch.topk(Aqq_flat, k=top_k, dim=-1)  # [b, h*w, top_k]
        sparse_Aqq_flat = torch.zeros_like(Aqq_flat)
        batch_indices = torch.arange(b, device=Aqq.device).view(-1, 1, 1).expand(-1, h*w, top_k)
        row_indices = torch.arange(h*w, device=Aqq.device).view(1, -1, 1).expand(b, -1, top_k)
        sparse_Aqq_flat[batch_indices, row_indices, indices] = values
        sparse_Aqq_flat = sparse_Aqq_flat / (sparse_Aqq_flat.sum(dim=-1, keepdim=True) + 1e-8)
        # _min  = einops.reduce(sparse_Aqq_flat, 'b h w -> b () ()', reduction='min')
        # _max  = einops.reduce(sparse_Aqq_flat, 'b h w -> b () ()', reduction='max') 
        # sparse_Aqq_flat = (sparse_Aqq_flat - _min) / (_max - _min + 1e-8)
        sparse_Aqq = sparse_Aqq_flat.view(b, h, w, h, w)
        return sparse_Aqq
    
    
    def visualize_similarity_maps(self, batch, _fg, saved_dir='logs/lung/20241222-vis', prefix='pascal'):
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
        query_img = batch["query_img"]
        unnorm_img = unnorm(query_img) # rgb bchw 
        unnorm_img_vis = einops.rearrange(unnorm_img, 'b c h w -> (b h) w c')
        unnorm_img_vis = cv2.cvtColor((unnorm_img_vis.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)
        
        query_mask = batch["query_mask"].detach().cpu().numpy() # b h w
        query_mask = einops.repeat(query_mask, 'b h w -> b h w c', c=3)
        query_mask = einops.rearrange(query_mask, 'b h w c -> (b h) w c')
        query_mask = np.asarray(query_mask*255, dtype='uint8')
        
        
        support_imgs = batch["support_imgs"]
        support_imgs = einops.rearrange(support_imgs, 'b n c h w -> (b n) c h w')
        support_imgs = unnorm(support_imgs)
        support_imgs_vis = einops.rearrange(support_imgs, 'b c h w -> (b h) w c')
        support_imgs_vis = cv2.cvtColor((support_imgs_vis.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)
        
        support_masks = batch["support_masks"].detach().cpu().numpy() # b n h w
        # support_masks = cv2.resize(support_masks, (unnorm_img_vis.shape[1], unnorm_img_vis.shape[0]), interpolation=cv2.INTER_NEAREST)
        support_masks = einops.repeat(support_masks, 'b n h w -> b n h w c', c=3)
        support_masks = einops.rearrange(support_masks, 'b n h w c -> (b h) (n w) c')
        support_masks = np.asarray(support_masks*255, dtype='uint8')
        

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
        # vis = np.concatenate([unnorm_img_vis, fg_similarity_map_vis], axis=1)
        # vis = np.concatenate([support_imgs_vis, unnorm_img_vis,fg_similarity_map_vis], axis=1)
        vis = np.concatenate([support_imgs_vis, support_masks, unnorm_img_vis, query_mask, fg_similarity_map_vis], axis=1)
                              
        random_str = str(time.time()).replace('.','')
        save_path = os.path.join(saved_dir, "{}_{}visual_similarity_A.jpg".format(prefix, random_str))

        cv2.imwrite(save_path, vis)
        print(f"Similarity maps visualization saved to: {save_path}")
        # exit()


    def forward(self, batch,training):
        query_sam_feat_low0, query_sam_feat_last, support_sam_feat_last = self.get_sam_feats(batch)
        query_dino, support_dino, query_dino_258 = self.get_dino_feat(batch)


        visual_fg_prototype, markov_steady_state,bg_sm = self.get_visual_prototype_and_similarity(query_dino, support_dino, batch["support_masks"],training)
        
        random_value = torch.rand(1)
        # random_value = 0
        if random_value < 0.001:
            self.visualize_similarity_maps(batch, markov_steady_state, saved_dir='logs/slop/20250210_vis_Banach_prior0', prefix='dino')
        # self.visualize_similarity_maps(batch, markov_steady_state, saved_dir='logs/slop/20250209_vis', prefix='dino')  
        # exit()  
        
        # markov_steady_state = markov_steady_state[:,0:1]
        markov_steady_state = markov_steady_state[:,-1:]
        return query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, markov_steady_state,bg_sm,query_dino_258
    



