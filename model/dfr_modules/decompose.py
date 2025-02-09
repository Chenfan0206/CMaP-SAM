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
    
    # def compute_steady_state(self, Aqq, prior_0):
    #     """
    #     直接计算马尔科夫链稳态
    #     Args:
    #         Aqq: [b, h1, w1, h2, w2] query self-affinity matrix
    #         prior_0: [b, n, h, w] 初始位置先验
    #     Returns:
    #         steady_state: [b, n, h, w] 稳态位置先验
    #     """
    #     b, h1, w1, h2, w2 = Aqq.shape
    #     n = prior_0.shape[1]
        
    #     # 将Aqq重排为转移矩阵形式
    #     P = einops.rearrange(Aqq, 'b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)')
    #     prior_0_flat = einops.rearrange(prior_0, 'b n h w -> b n (h w)')
        
    #     # 方法1: 求解线性方程组(I-P^T)x = 0
    #     I = torch.eye(P.shape[-1], device=P.device).unsqueeze(0).expand(b, -1, -1)
    #     P_t = P.transpose(-1, -2)
        
    #     # 使用SVD求解
    #     U, S, Vh = torch.linalg.svd(I - P_t)
    #     # 找到最小奇异值对应的右奇异向量
    #     steady_state = Vh[..., -1, :]
        
    #     # 确保非负和归一化
    #     steady_state = F.relu(steady_state)
    #     steady_state = steady_state / (steady_state.sum(dim=-1, keepdim=True) + 1e-8)
        
    #     # 扩展到n个通道
    #     steady_state = steady_state.unsqueeze(1).expand(-1, n, -1)
        
    #     # 重排回空间维度
    #     steady_state = einops.rearrange(steady_state, 'b n (h w) -> b n h w', h=h1)
        
    #     return steady_state
    
    def compute_steady_state(self, Aqq, prior_0, method='svd', **kwargs):
        b, h1, w1, h2, w2 = Aqq.shape
        assert h1 == h2 and w1 == w2, "Spatial dimensions must match"
        assert prior_0.shape == (b, 1, h1, w1), "Prior shape mismatch"
        max_iter = kwargs.get('max_iter', 100)
        tol = kwargs.get('tol', 1e-6)
        A_softmax = torch.softmax(einops.rearrange(Aqq, 'b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)'), dim=-1)        
        x = einops.rearrange(prior_0, 'b n h w -> b n (h w)')  # [b, 1, hw]
        _states = [einops.rearrange(x, 'b n (h w) -> b n h w', h=h1)]
        for _id in range(max_iter):
            tmp = torch.einsum('bxy,bny->bnx', A_softmax, x)
            _min = einops.reduce(tmp, 'b n x -> b n ()', reduction='min')
            _max = einops.reduce(tmp, 'b n x -> b n ()', reduction='max')
            tmp = (tmp - _min) / (_max - _min + 1e-8)
            tmp = torch.where(torch.isnan(tmp.float()), torch.zeros_like(tmp), tmp)
            if torch.max(torch.abs(tmp - x)) < tol:
                break
            x = tmp
            _states.append(einops.rearrange(x, 'b n (h w) -> b n h w', h=h1))
        return  einops.rearrange(x, 'b n (h w) -> b n h w', h=h1) 
    
    
    
    def get_visual_prototype_and_similarity(self, query_feat, support_feats, support_masks):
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
        
        fg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, fg_support_proto_norm)
        _max = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='min')
        fg_sm = (fg_sm - _min) / (_max - _min + 1e-8)
        fg_sm = torch.where(torch.isnan(fg_sm.float()), torch.zeros_like(fg_sm), fg_sm)
        
        
        Aqq, Aqs = self.get_affinit(query_feat, support_feats, fg_support_masks)
        # Aqq = self.get_filtered_affinity(Aqq, fg_sm)
        Aqq = self.sparsify_transitions(Aqq, top_k=8)
        # Aqq = self.sparsify_transitions_spatial(Aqq, top_k=100, spatial_radius=5)
        
        
        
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

        # _fg.append(fg_sm)
        # # _bg.append(bg_sm)
        # for i in range(200):
        #     fg_sm = self.affinity_enhance(Aqq, fg_sm)
        #     _fg.append(fg_sm)
        
        
        
        # _fg = [fg_sm]
        # steady_state = self.compute_steady_state(Aqq, fg_sm)
        # _fg.append(steady_state)
        
    
        _fg = [fg_sm]
        steady_state = self.compute_steady_state(Aqq, fg_sm, method='power', max_iter=20, tol=1e-8, damping=0.9)
        _fg.append(steady_state)

        return fg_support_proto, torch.cat(_fg,dim=1)

        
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
    
    
    # def get_affinit(self, query_feat_norm, support_feats, support_masks, fg_sm):
    #     query_feat_norm = query_feat_norm * fg_sm
    #     query_feat_norm = query_feat_norm / (query_feat_norm.norm(dim=1, keepdim=True)+1e-8)
        
    #     Aqq = torch.einsum('b c h w, b c x y -> b h w x y', query_feat_norm, query_feat_norm)
    #     # print("Aqq.shape", Aqq.shape, Aqq.max(), Aqq.min())
    #     # exit()
    #     masked_support_feats = torch.relu(support_feats * support_masks.unsqueeze(2)) # 8 1 512 32 32
    #     masked_support_feats = masked_support_feats/(masked_support_feats.norm(dim=2, keepdim=True)+1e-8)
    #     Aqs = torch.einsum('b c h w, b n c x y -> b n h w x y', query_feat_norm, masked_support_feats)
    #     return Aqq, Aqs
    
    
    def sparsify_transitions(self, Aqq, top_k=100):
        """
        处理5D张量的稀疏化操作
        Args:
            Aqq: shape [batch, h, w, h, w] 的转移矩阵
            top_k: 每个位置保留的最大转移概率数
        Returns:
            sparse_Aqq: 相同shape的稀疏化转移矩阵
        """
        b, h, w, h2, w2 = Aqq.shape
        assert h == h2 and w == w2, "Spatial dimensions must match"
        
        # 重塑为3D张量进行top-k操作
        Aqq_flat = Aqq.view(b, h*w, h*w)
        
        # 找到每行最大的top_k个值的索引
        values, indices = torch.topk(Aqq_flat, k=top_k, dim=-1)  # [b, h*w, top_k]
        
        # 创建新的稀疏转移矩阵
        sparse_Aqq_flat = torch.zeros_like(Aqq_flat)
        
        # 准备索引
        batch_indices = torch.arange(b, device=Aqq.device).view(-1, 1, 1).expand(-1, h*w, top_k)
        row_indices = torch.arange(h*w, device=Aqq.device).view(1, -1, 1).expand(b, -1, top_k)
        
        # 填充值
        sparse_Aqq_flat[batch_indices, row_indices, indices] = values
        
        # 重新归一化
        sparse_Aqq_flat = sparse_Aqq_flat / (sparse_Aqq_flat.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 恢复5D形状
        sparse_Aqq = sparse_Aqq_flat.view(b, h, w, h, w)
        
        return sparse_Aqq
    
    def sparsify_transitions_spatial(self, Aqq, top_k=100, spatial_radius=None):
        """
        考虑空间局部性的稀疏化操作
        Args:
            Aqq: shape [batch, h, w, h, w] 的转移矩阵
            top_k: 每个位置保留的最大转移概率数
            spatial_radius: 可选的空间约束半径
        """
        b, h, w, h2, w2 = Aqq.shape
        assert h == h2 and w == w2, "Spatial dimensions must match"
        device = Aqq.device
        
        if spatial_radius is not None:
            # 创建空间距离掩码
            y_grid, x_grid = torch.meshgrid(
                torch.arange(h, device=device),
                torch.arange(w, device=device),
                indexing='ij'
            )
            
            # 对每个源位置计算目标位置的距离
            distances = torch.zeros(h, w, h, w, device=device)
            for i in range(h):
                for j in range(w):
                    distances[i, j] = torch.sqrt(
                        (y_grid - i)**2 + (x_grid - j)**2
                    )
            
            # 将距离超过radius的位置设为负无穷
            mask = distances > spatial_radius
            Aqq_masked = Aqq.clone()
            Aqq_masked[..., mask] = float('-inf')
        else:
            Aqq_masked = Aqq
        
        # 重塑为3D张量
        Aqq_flat = Aqq_masked.view(b, h*w, h*w)
        
        # 找到每行最大的top_k个值的索引
        values, indices = torch.topk(Aqq_flat, k=min(top_k, h*w), dim=-1)
        
        # 创建新的稀疏转移矩阵
        sparse_Aqq_flat = torch.zeros_like(Aqq_flat)
        
        # 准备索引
        batch_indices = torch.arange(b, device=device).view(-1, 1, 1).expand(-1, h*w, top_k)
        row_indices = torch.arange(h*w, device=device).view(1, -1, 1).expand(b, -1, top_k)
        
        # 填充值（忽略负无穷值）
        valid_mask = values > float('-inf')
        sparse_Aqq_flat[batch_indices[valid_mask], 
                        row_indices[valid_mask], 
                        indices[valid_mask]] = values[valid_mask]
        
        # 重新归一化
        sparse_Aqq_flat = sparse_Aqq_flat / (sparse_Aqq_flat.sum(dim=-1, keepdim=True) + 1e-8)
        
        # 恢复5D形状
        sparse_Aqq = sparse_Aqq_flat.view(b, h, w, h, w)
    
        return sparse_Aqq
    
    
    def get_filtered_affinity(self, Aqq, initial_prior):
        """
        使用初始前景先验的soft值过滤Aqq
        Args:
            Aqq: [b, h1, w1, h2, w2] 原始自相似度矩阵
            initial_prior: [b, n, h, w] 初始前景先验
        Returns:
            filtered_Aqq: 过滤后的自相似度矩阵
        """
        b, h1, w1, h2, w2 = Aqq.shape
        
        # 直接使用soft值，不进行阈值处理
        prior_soft = initial_prior.squeeze(1)  # [b, h, w]
        
        # 创建soft attention矩阵
        prior_flat = einops.rearrange(prior_soft, 'b h w -> b (h w)')  # [b, h*w]
        attention_matrix = torch.einsum('bi,bj->bij', prior_flat, prior_flat)  # [b, h*w, h*w]
        _min = einops.reduce(attention_matrix, 'b x y -> b x ()', reduction='min')
        _max = einops.reduce(attention_matrix, 'b x y -> b x ()', reduction='max')
        attention_matrix = (attention_matrix - _min) / (_max - _min + 1e-8)
        
        # 重塑Aqq
        Aqq_flat = einops.rearrange(Aqq, 'b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)')
        
        # 使用soft值进行加权
        filtered_Aqq = Aqq_flat * attention_matrix
        
        # 重新归一化
        filtered_Aqq = torch.softmax(filtered_Aqq, dim=-1)
        
        # 重塑回原始形状
        filtered_Aqq = einops.rearrange(filtered_Aqq, 'b (h1 w1) (h2 w2) -> b h1 w1 h2 w2', 
                                    h1=h1, w1=w1, h2=h2, w2=w2)
        
        return filtered_Aqq
    
    
    
    
    # def get_affinit(self, query_feat_norm, support_feats, support_masks):
    #     Aqq = torch.einsum('b c h w, b c x y -> b h w x y', query_feat_norm, query_feat_norm)
        
    #     # Calculate spatial distance weights with better control
    #     h, w = query_feat_norm.shape[-2:]
    #     # Calculate spatial distance matrix directly
    #     y_grid, x_grid = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    #     y_grid, x_grid = y_grid.to(query_feat_norm.device), x_grid.to(query_feat_norm.device)

    #     # Reshape grids to compute pairwise distances efficiently
    #     y1 = y_grid.reshape(-1, 1).expand(-1, h*w)  # (h*w, h*w)
    #     x1 = x_grid.reshape(-1, 1).expand(-1, h*w)  # (h*w, h*w)
    #     y2 = y_grid.reshape(1, -1).expand(h*w, -1)  # (h*w, h*w)  
    #     x2 = x_grid.reshape(1, -1).expand(h*w, -1)  # (h*w, h*w)

    #     # Compute distances 
    #     dist_matrix = torch.sqrt((y1 - y2)**2 + (x1 - x2)**2)  # (h*w, h*w)

    #     # Reshape to desired output shape
    #     dist_matrix = dist_matrix.reshape(h, w, h, w)  # (h, w, h, w)
    #     dist_matrix = dist_matrix.unsqueeze(0).expand(query_feat_norm.shape[0], -1, -1, -1, -1)  # (b, h, w, h, w)
        
    #     # Normalize distance matrix to 0-1 range
    #     dist_max = dist_matrix.max()
    #     dist_matrix = dist_matrix / dist_max  # Normalize to 0-1

    #     # Convert distance to similarity (closer = higher similarity)
    #     dist_similarity = 1 - dist_matrix

    #     # Combine with Aqq using element-wise multiplication 
    #     sigma = 10.0  # Adjustable parameter for distance weighting
    #     dist_weight = torch.exp(-dist_matrix / (2 * sigma**2))
    #     Aqq = Aqq * dist_weight

    #     # 其余代码保持不变
    #     masked_support_feats = torch.relu(support_feats * support_masks.unsqueeze(2))
    #     masked_support_feats = masked_support_feats/(masked_support_feats.norm(dim=2, keepdim=True)+1e-8)
    #     Aqs = torch.einsum('b c h w, b n c x y -> b n h w x y', query_feat_norm, masked_support_feats)
        
    #     return Aqq, Aqs
    


    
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
    
    
    # def affinity_enhance(self, A, mask, original_mask, alpha=0.5):
    #     """
    #     Args:
    #         A: affinity matrix
    #         mask: current mask
    #         original_mask: 原始的前景位置先验
    #         alpha: 原始先验的权重
    #     """
    #     h = mask.shape[-2]
    #     A = einops.rearrange(A, 'b h1 w1 h2 w2 -> b (h1 w1) (h2 w2)')
    #     mask = einops.rearrange(mask, 'b n h w -> b n (h w)')
        
    #     # 传播步骤
    #     tmp = torch.einsum('bxy, bny -> bnx', torch.softmax(A, dim=-1), mask)
        
        
    #     # 与原始mask加权融合
    #     original_mask_flat = einops.rearrange(original_mask, 'b n h w -> b n (h w)')
    #     tmp = alpha * original_mask_flat + (1 - alpha) * tmp

    #     # 归一化
    #     _min = einops.reduce(tmp, 'b n x -> b n ()', reduction='min')
    #     _max = einops.reduce(tmp, 'b n x -> b n ()', reduction='max')
    #     tmp = (tmp - _min) / (_max - _min + 1e-8)
    #     tmp = torch.where(torch.isnan(tmp.float()), torch.zeros_like(tmp), tmp)
        
    #     tmp = einops.rearrange(tmp, 'b n (h w) -> b n h w', h=h)
    #     return tmp
    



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
        
        import time
        random_str = str(time.time()).replace('.','')
        save_path = os.path.join(saved_dir, "{}_{}visual_similarity_A.jpg".format(prefix, random_str))

        cv2.imwrite(save_path, vis)
        print(f"Similarity maps visualization saved to: {save_path}")
        exit()


    def forward(self, batch):
        query_sam_feat_low0, query_sam_feat_last, support_sam_feat_last = self.get_sam_feats(batch)
        query_dino, support_dino = self.get_dino_feat(batch)


        visual_fg_prototype, visual_fg_similarity = self.get_visual_prototype_and_similarity(query_dino, support_dino, batch["support_masks"])
        # visual_fg_similarity = visual_fg_similarity[:,0:1]
        visual_fg_similarity = visual_fg_similarity[:,1:2]
        

        # self.visualize_similarity_maps(batch["query_img"], visual_fg_similarity, saved_dir='logs/dfr/20250209_vis', prefix='dino')
        # text_infos  = self.get_text_proposals(batch)
        # voice_infos = self.get_voice_proposals(batch)
        # voice_proposals,voice_points, voice_topk_proposals = self.get_voice_proposals(batch)
        # text_proposals, text_points, text_topk_proposals  = self.get_text_proposals(batch)


        # return query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity, voice_infos, text_infos
    
        return query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity
    



