import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
from model.block import AdaIN, SpatialNorm, similarity_map_to_points
from model.contrastive_fusion_3 import ContrastiveFusionModule as ContrastiveFusionModule







class HybridFusion(nn.Module):
    # 用来将[B, L, C, H, W]的可变长度L的特诊融合到一起， 输出[B, C, H, W]
    def __init__(self, channels=256):
        super().__init__()
        
        self.temporal_conv = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=(3,1,1), padding=(1,0,0),groups=channels),
            # nn.LayerNorm(channels),
            nn.SiLU(),
            nn.Conv3d(channels, channels, kernel_size=(1,1,1), padding=(0,0,0))
            )
        
        # 空间处理
        # self.spatial_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1,groups=channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0)
            )


        # 通道注意力 - 修改为使用Linear层
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool3d((1,1,1)),
            nn.Flatten(),  # 展平
            nn.Linear(channels, channels//4),
            nn.SiLU(),
            nn.Linear(channels//4, channels),
            nn.Sigmoid()
        )

        self.channel_reduce = nn.Sequential(
            nn.Linear(channels, channels//8),
            nn.SiLU(),
            nn.Linear(channels//8, 1),
        )
        

    def forward(self, x):
        # x: [B, L, C, H, W]
        B, L, C, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4)  # [B, C, L, H, W]
        
        # 时序特征
        temp_feat = self.temporal_conv(x)

        tmp = torch.mean(temp_feat, dim=[3, 4], keepdim=False)
        tmp_norm = F.normalize(tmp, p=2, dim=1)
        sim = torch.einsum('b c x, b c y -> b x y', tmp_norm, tmp_norm)
        tmp = torch.einsum('b l x, b c x -> b l c', torch.softmax(sim, dim=-1), tmp)
        tmp = self.channel_reduce(tmp).view(B,L)
        tmp = F.softmax(tmp, dim=1).view(B,1,L,1,1)
        temp_feat = temp_feat * tmp+temp_feat

        # 通道注意力
        chan_att = self.channel_att(x)  # [B, C]
        chan_att = chan_att.view(B, C, 1, 1, 1)  # 调整形状以便广播
        temp_feat = temp_feat * chan_att
        
        out = torch.mean(temp_feat, dim=2)  # [B, C, H, W]
        out = self.spatial_conv(out)
        
        return out





class Fuse(nn.Module):
    def __init__(self, sam_dim, lb_dim):
        super(Fuse, self).__init__()


        # dino coarse prior
        self.kshot_weight = nn.Parameter(torch.tensor(1.0)) # type: ignore
        self.dense_fusion = HybridFusion(channels=sam_dim)
        
        # Dimension reduction layers
        self.lb_dim_reduce_vision = nn.Sequential(nn.Linear(lb_dim, sam_dim), nn.GELU())
        self.lb_dim_reduce_text = nn.Sequential(nn.Linear(lb_dim, sam_dim), nn.GELU())
        self.lb_dim_reduce_audio = nn.Sequential(nn.Linear(lb_dim, sam_dim), nn.GELU())
        
        # Fusion modules
        self.sam_vlm_fusion = AdaIN(x_dim=sam_dim, y_dim=sam_dim)
        self.text_learnable_token = nn.Parameter(torch.randn(1, 1, sam_dim)) # type: ignore
        
        # Additional fusion layers
        self.fc_layers = nn.Sequential(
            nn.Linear(sam_dim+sam_dim, sam_dim),
            nn.GELU())
        self.sn = SpatialNorm(sam_dim, sam_dim)
        self.contrastive_fusion = ContrastiveFusionModule(feat_dim=sam_dim, hidden_dim=sam_dim,  num_heads=8, dropout=0.1, temperature=0.1)

    def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
        sparse_embeddings, dense_embeddings = [], []
        # fg_mean = fg_mask.mean(dim=1, keepdim=True)
        for item in fg_mask: # batch 分开处理
            this_batch_sparse_embeddings, this_batch_dense_embeddings = [], []
            # 原来的是 1 32 32. 。现在的是 K 32 32
            for _item in item:
                _item = _item.unsqueeze(0)
                points,labels = similarity_map_to_points(_item, (1024,1024), t=0.8, down_sample= int(_item.shape[-1]/16))
                # print(len(points))
                coords_torch = torch.as_tensor(points, dtype=torch.float, device=fg_mask.device)
                labels_torch = torch.as_tensor(np.asarray(labels), dtype=torch.int, device=fg_mask.device)
                coords_torch, labels_torch = coords_torch[None, :, :], labels_torch[None, :]
                mask_input = torch.nn.functional.interpolate(_item.unsqueeze(0), size=(256,256), mode='bilinear', align_corners=False)
                try:
                    sparse_embedding, dense_embedding = sam_prompt_encoder(points=(coords_torch, labels_torch), masks=mask_input, boxes=None, protos=None)
                except:
                    sparse_embedding, dense_embedding = sam_prompt_encoder(points=None, masks=mask_input, boxes=None, protos=None)
                this_batch_sparse_embeddings.append(sparse_embedding)
                this_batch_dense_embeddings.append(dense_embedding)
            sparse_embeddings.append(this_batch_sparse_embeddings)
            dense_embeddings.append(torch.cat(this_batch_dense_embeddings, dim=0))
        dense_embeddings = torch.stack(dense_embeddings, dim=0)
        dense_embeddings =  dense_embeddings[:,0,:,:]+ self.kshot_weight * self.dense_fusion(dense_embeddings)
        sparse_embeddings = [item[0] for item in sparse_embeddings]
        
        return sparse_embeddings, dense_embeddings
    



    def forward(self, sam, lb_vision, lb_text, lb_audio):


        _sprase, _dense = self.similarity_2_points_2_sparse_dense(fg_mask=visual_fg_similarity, sam_prompt_encoder=self.sam_model.prompt_encoder)


        # Dimension reduction
        lb_vision = self.lb_dim_reduce_vision(lb_vision)
        lb_text = self.lb_dim_reduce_text(lb_text)
        lb_audio = self.lb_dim_reduce_audio(lb_audio)
        
        # Fusion
        sam = self.sam_vlm_fusion(sam, lb_vision)
        sam = sam + self.text_learnable_token
        
        # Additional fusion layers
        sam = self.fc_layers(torch.cat([sam, lb_text], dim=1))
        sam = self.sn(sam, lb_audio)
        sam = self.contrastive_fusion(sam)
        
        return sam