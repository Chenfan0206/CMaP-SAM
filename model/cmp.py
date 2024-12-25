import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import einops

# sm shape N_t
def similarity_map_to_points(sm, shape, t=0.8, down_sample=2):
    sm = sm[0]
    side = sm.shape[-1]
    sm = sm.reshape(1, 1, side, side)

    # down sample to smooth results
    down_side = side // down_sample
    sm = torch.nn.functional.interpolate(sm, (down_side, down_side), mode='bilinear')[0, 0, :, :]
    h, w = sm.shape
    sm = sm.reshape(-1)

    sm = (sm - sm.min()) / (sm.max() - sm.min()+1e-8)
    rank = sm.sort(0)[1]
    scale_h = float(shape[0]) / h
    scale_w = float(shape[1]) / w

    # num = min((sm >= t).sum(), sm.shape[0] // 2)
    num = min((sm >= t).sum(), 16)
    labels = np.ones(num * 2).astype('uint8')
    labels[num:] = 0
    points = []

    # positives
    for idx in rank[-num:]:
        x = min((idx % w + 0.5) * scale_w, shape[1] - 1) # +0.5 to center
        y = min((idx // w + 0.5) * scale_h, shape[0] - 1)
        points.append([int(x.item()), int(y.item())])

    # negatives
    for idx in rank[:num]:
        x = min((idx % w + 0.5) * scale_w, shape[1] - 1)
        y = min((idx // w + 0.5) * scale_h, shape[0] - 1)
        points.append([int(x.item()), int(y.item())])

    # print(len(points), len(labels))
    return points, labels


class LayerNorm2d(nn.Module):
    """
    Adapted from
    https://github.com/SysCV/sam-hq/blob/322488826bda616798901c6280d13a9a90444ae7/train/train.py#L29
    """
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
    ):
        super().__init__()
        self.mlp1 = nn.Linear(input_dim, hidden_dim)
        self.mlp2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.mlp1(x)
        x = F.gelu(x)
        x = self.mlp2(x)
        x = F.gelu(x)
        return x



class HybridFusion(nn.Module):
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


class MultiHeadCrossAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)

    def forward(self, query, key, value):
        return self.attn(query, key, value)[0]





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






class SideAdapter2D(nn.Module):
    def __init__(self, sparse_dim=256,dense_dim=256):
        super().__init__()

        ## clip dim, 512, sparse_dim 256, dense_dim 256

        self.adapter_inner_dim = 64
        self.dense_dim = dense_dim
        self.sparse_dim = sparse_dim

        self.dim_increase = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=self.dense_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups=16, num_channels=self.dense_dim),
            nn.GELU())
        self.fusion = HybridFusion(channels=self.dense_dim)
        
        
        # self.fg_mean_conv = nn.Sequential(
        #     nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
        #     nn.GELU()
        # )

        # self.fg_variance_conv = nn.Sequential(
        #     nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
        #     nn.GELU()
        # )
        # self.bg_variance_conv = nn.Sequential(
        #     nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
        #     nn.GELU()
        # )
        # self.bg_mean_conv = nn.Sequential(
        #     nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
        #     nn.GELU()
        # )

        # self.adapter = nn.Sequential(
        #     nn.Conv2d(self.adapter_inner_dim*4, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False,groups=8),
        #     nn.GELU(),
        #     nn.Conv2d(self.adapter_inner_dim, self.dense_dim , kernel_size=3, padding=1, bias=False,groups=8),
        # )
        
        self.alpha = nn.Parameter(torch.zeros(self.dense_dim))

    

    def forward(self, fg_masks, bg_masks, dense_embeddings):
        fg_masks = torch.nn.functional.interpolate(fg_masks, size=(dense_embeddings.shape[-2],dense_embeddings.shape[-1]), mode='bilinear', align_corners=False)
        bs = fg_masks.shape[0]
        fg_masks = self.dim_increase(einops.rearrange(fg_masks,'b k h w -> (b k) 1 h w'))
        fg_masks = einops.rearrange(fg_masks,'(b k) c h w -> b k c h w',b=bs)
        fg_masks = self.fusion(fg_masks)

        # print(fg_masks.shape,bg_masks.shape,dense_embeddings.shape)
        # exit()

        # fg_mean = fg_masks.mean(dim=1, keepdim=True)
        # fg_mean = torch.nn.functional.interpolate(fg_mean, size=(256,256), mode='bilinear', align_corners=False)

        # fg_variance = fg_masks.var(dim=1, keepdim=True)
        # bg_mean = bg_masks.mean(dim=1, keepdim=True)
        # bg_variance = bg_masks.var(dim=1, keepdim=True)

        # fg_mean = torch.nn.functional.interpolate(fg_mean, size=(64,64), mode='bilinear', align_corners=False)
        # fg_variance = torch.nn.functional.interpolate(fg_variance, size=(64,64), mode='bilinear', align_corners=False)
        # bg_mean = torch.nn.functional.interpolate(bg_mean, size=(64,64), mode='bilinear', align_corners=False)
        # bg_variance = torch.nn.functional.interpolate(bg_variance, size=(64,64), mode='bilinear', align_corners=False)

        # fg_mean = self.fg_mean_conv(fg_mean)
        # fg_variance = self.fg_variance_conv(fg_variance)
        # bg_variance = self.bg_variance_conv(bg_variance)
        # bg_mean = self.bg_mean_conv(bg_mean)

        # print(dense_embeddings.shape)
        # print(fg_masks.shape)
        # exit()

        dense_embeddings = dense_embeddings + fg_masks  * self.alpha[None,:,None,None]
        # print(dense_embeddings.shape)

        return dense_embeddings



class SpatialNorm(nn.Module):
    """
    Spatially conditioned normalization as defined in https://arxiv.org/abs/2209.09002
    """

    def __init__(
        self,
        f_channels,
        zq_channels,
    ):
        super().__init__()
        self.norm_layer = nn.GroupNorm(num_channels=f_channels, num_groups=16, eps=1e-6, affine=True)
        self.conv_y = nn.Conv2d(zq_channels, f_channels, kernel_size=3, stride=1, padding=1,groups=16)
        self.conv_b = nn.Conv2d(zq_channels, f_channels, kernel_size=3, stride=1, padding=1,groups=16)

    def forward(self, f, zq):
        f_size = f.shape[-2:]
        zq = F.interpolate(zq, size=f_size, mode="bilinear", align_corners=False)
        norm_f = self.norm_layer(f)
        new_f = norm_f * self.conv_y(zq) + self.conv_b(zq)
        return new_f


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class AdaIN(nn.Module):
    def __init__(
        self,
        x_dim,
        y_dim,
    ):
        super().__init__()
        # self.fcs = nn.Sequential(
        #     nn.SiLU(),
        #     nn.Linear(y_dim, 2 * x_dim, bias=True)
        # )

        self.fcs = nn.Sequential(
            nn.Linear(y_dim, y_dim//4 ,bias=True),
            nn.SiLU(),
            nn.Linear(y_dim//4, 2 * x_dim, bias=True)
        )

    def forward(self, x, y):
        shift, scale = self.fcs(y).chunk(2, dim=1)
        return modulate(x, shift, scale)



class DenseEncahnce(nn.Module):
    def __init__(self,semantic_dim, geometric_dim, query_dim):
        super().__init__()

        self.adapter_of_mask_encoder = SideAdapter2D(sparse_dim=256,dense_dim=256)

        self.adain = AdaIN(query_dim, semantic_dim)
        self.spatial_norm = SpatialNorm(geometric_dim,query_dim)
        # self.sparse_mlp = MLP(query_dim*2, query_dim//2, geometric_dim)
        self.dense_conv = nn.Conv2d(geometric_dim, geometric_dim, kernel_size=3, stride=1, padding=1,groups=16)
        self.alpha = nn.Parameter(torch.zeros(geometric_dim))


    # def forward(self, geometric_prompt, semantic_prompt, query_feat):
    #     query_feat = torch.nn.functional.interpolate(query_feat, size=(64,64), mode='bilinear', align_corners=False)
    #     adain_out = self.adain(query_feat, semantic_prompt) # 4 512 64 64
    #     sn_out = self.spatial_norm(geometric_prompt,adain_out) # 4 256 64 64
    #     sparse_prompt = self.sparse_mlp(semantic_prompt) # 4 256
    #     # dense_prompt = self.dense_conv(sn_out)+geometric_prompt # 4 256 64 64
    #     dense_prompt = self.dense_conv(sn_out) * self.alpha + geometric_prompt # 4 256 64 64
    #     return sparse_prompt, dense_prompt

    def forward(self, dense_embeddings,fg_mask, bg_mask, da_prompt, query_feat):
        dense_embeddings = self.adapter_of_mask_encoder(fg_mask, bg_mask, dense_embeddings)
        query_feat = torch.nn.functional.interpolate(query_feat, size=(64,64), mode='bilinear', align_corners=False)
        adain_out = self.adain(query_feat, da_prompt) # 4 512 64 64
        sn_out = self.spatial_norm(dense_embeddings,adain_out) # 4 256 64 64
        dense_embeddings = self.dense_conv(sn_out) * self.alpha[None,:,None,None]+ dense_embeddings # 4 256 64 64
        return dense_embeddings
 

class SparseEnhance(nn.Module):
    def __init__(self,da_dim,sparse_dim):
        super().__init__()
        self.dim_reduce = nn.Sequential(nn.Linear(da_dim, sparse_dim),nn.LayerNorm(sparse_dim))
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.zeros(sparse_dim))

    def forward(self, sparse_embeddings, da_prompt):
        da_prompt = self.dim_reduce(da_prompt) # 2 256
        for i in range(len(sparse_embeddings)):
            sparse_embeddings[i] = sparse_embeddings[i] + da_prompt[i:i+1].unsqueeze(1)* self.alpha[None,None,:]
        return sparse_embeddings


class  da_prompt_enhance(nn.Module):
    def __init__(self,semantic_dim, geometric_dim, query_dim):
        super().__init__()
        self.dense_encahnce = DenseEncahnce(semantic_dim, geometric_dim, query_dim)
        self.sparse_enhanche = SparseEnhance(semantic_dim, geometric_dim)


    def forward(self, sparse_embeddings, dense_embeddings,fg_mask, bg_mask, da_prompt, query_feat):
        sparse_embeddings = self.sparse_enhanche(sparse_embeddings, da_prompt)
        dense_embeddings = self.dense_encahnce(dense_embeddings,fg_mask, bg_mask, da_prompt, query_feat)


        return sparse_embeddings, dense_embeddings





class CMP_module(nn.Module):
    def __init__(self, args):
        super(CMP_module, self).__init__()

        # 1. init fg_token, bg_token, learnable_token, according to args
        token_dim = {
            "ViT-B/16":512,
            "RN50x64":2048,
            "RN50":2048,
        }
        sam_dim = 256


        self.token_dim = token_dim[args.vlm_backbone_type]
        # self.fg_token = nn.Parameter(torch.randn(1, 1, self.token_dim))
        # self.bg_token = nn.Parameter(torch.randn(1, 1, self.token_dim))
        # self.fg_learnable_token = nn.Parameter(torch.randn(1,args.num_learnable_token, self.token_dim))
        # self.bg_learnable_token = nn.Parameter(torch.randn(1,args.num_learnable_token, self.token_dim))


        self.fg_token = nn.Parameter(torch.randn(1, 1, sam_dim))
        self.bg_token = nn.Parameter(torch.randn(1, 1, sam_dim))
        self.fg_learnable_token = nn.Parameter(torch.randn(1,args.num_learnable_token, sam_dim))
        self.bg_learnable_token = nn.Parameter(torch.randn(1,args.num_learnable_token, sam_dim))


        self.args = args
        
        # 2. init foregorund self-attention module, background self-attention module, and cross-attention module
        # self.fg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=16, dropout=0.1,batch_first=True)
        # self.bg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=16, dropout=0.1,batch_first=True)


        # self.fg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)
        # self.bg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)

        if args.attention_type == 'MHA':
            # self.fg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)
            # self.bg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)
            # # self.cross_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)


            self.fg_self_attn = nn.MultiheadAttention(embed_dim=sam_dim, num_heads=8, dropout=0.1,batch_first=True)
            self.bg_self_attn = nn.MultiheadAttention(embed_dim=sam_dim, num_heads=8, dropout=0.1,batch_first=True)
            # self.cross_attn = nn.MultiheadAttention(embed_dim=sam_dim, num_heads=8, dropout=0.1,batch_first=True)

        elif args.attention_type == 'GQA':
            from grouped_query_attention_pytorch.attention import MultiheadGQA
            # self.fg_self_attn = MultiheadGQA(embed_dim=self.token_dim, query_heads=8, kv_heads=2, dropout=0.2)
            self.fg_self_attn = MultiheadGQA(embed_dim=sam_dim, query_heads=8, kv_heads=2, dropout=0.2)
            
            # self.bg_self_attn = MultiheadGQA(embed_dim=self.token_dim, query_heads=8, kv_heads=2, dropout=0.1)

            # self.cross_attn = MultiheadGQA(embed_dim=self.token_dim, query_heads=8, kv_heads=2, dropout=0.1)

        elif args.attention_type == 'MQA':
            # self.fg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True,is_mqa=True)
            # self.bg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True,is_mqa=True)
            raise NotImplementedError 
            


        # self.fg_proto_reducer = nn.Sequential(
        #     nn.Linear(self.token_dim, 256),
        #     nn.LayerNorm(256)
        # )
        
        # 3. init side-adapter of mask encoder, and output the gemoetric feature
        # self.adapter_of_mask_encoder = SideAdapter2D(vlm_dim=self.token_dim,sparse_dim=256,dense_dim=256)
        
        # self.prompt_alignment = PromptAlignment(semantic_dim=1024, geometric_dim=256, query_dim=512)


        self.da_prompt_enhance  = da_prompt_enhance(semantic_dim=sam_dim, geometric_dim=256, query_dim=512)

        # self.da_prompt_reducer = nn.Sequential(
        #     nn.Linear(2*self.token_dim, self.token_dim//16),
        #     nn.GELU(),
        #     nn.Linear(self.token_dim//16, sam_dim),
        # )

        # self.da_prompt_reducer = nn.Sequential(
        #     nn.Linear(2*self.sam_dim , self.token_dim//16),
        #     nn.GELU(),
        #     nn.Linear(self.token_dim//16, sam_dim),
        # )


        # self.da_prompt_reducer = nn.Linear(2*sam_dim, sam_dim)
        self.da_prompt_reducer = nn.Sequential(
            nn.Linear(2*sam_dim, sam_dim//8),
            nn.GELU(),
            nn.Linear(sam_dim//8, sam_dim),
        )

        # self.sam_dim_increase = nn.Sequential(
        #     nn.Linear(sam_dim, sam_dim//2),
        #     nn.GELU(),
        #     nn.Linear(sam_dim//2, self.token_dim)
        # )

        # self.vlm_dim_decrease = nn.Sequential(
        #     nn.Linear(self.token_dim, self.token_dim//2),
        #     nn.GELU(),
        #     nn.Linear(sam_dim//2, self.token_dim)
        # )
        # self.vlm_dim_decrease = nn.Linear(self.token_dim, sam_dim)
        self.vlm_dim_decrease = nn.Sequential(
            nn.Linear(self.token_dim, self.token_dim//8),
            nn.GELU(),
            nn.Linear(self.token_dim//8, sam_dim)
        )

        self.kshot_fgsim_fusion = HybridFusion(channels=256)
        self.kshot_weight = nn.Parameter(torch.tensor(1.0))

        self.init_weights()



    def init_weights(self):
        ## nn.conv2d, nn.linear
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear, nn.Conv3d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.LayerNorm, LayerNorm2d)):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            # elif isinstance(m, nn.MultiheadAttention):
            #     nn.init.constant_(m.in_proj_weight, 0)
            #     nn.init.constant_(m.in_proj_bias, 0)
            #     nn.init.constant_(m.out_proj.weight, 0)
            #     nn.init.constant_(m.out_proj.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)
    
    # def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
    #     bs = fg_mask.shape[0]
    #     fg_mask = einops.rearrange(fg_mask,'b k h w -> (b k) 1 h w')
    #     fg_mask = torch.nn.functional.interpolate(fg_mask, size=(256,256), mode='bilinear', align_corners=False)
    #     sparse_embeddings, dense_embeddings = sam_prompt_encoder(points=None, masks=fg_mask, boxes=None, protos=None)
    #     sparse_embeddings = sparse_embeddings[:bs]
    #     sparse_embeddings = list(torch.split(sparse_embeddings, 1, dim=0))
    #     dense_embeddings = self.kshot_fgsim_fusion(einops.rearrange(dense_embeddings,'(b l) c h w -> b l c h w',b=bs))
    #     return sparse_embeddings, dense_embeddings


    # def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
    #     bs = fg_mask.shape[0]
    #     fg_mask = einops.rearrange(fg_mask,'b k h w -> (b k) 1 h w')
    #     fg_mask = torch.nn.functional.interpolate(fg_mask, size=(256,256), mode='bilinear', align_corners=False)
    #     sparse_embeddings, dense_embeddings = sam_prompt_encoder(points=None, masks=fg_mask, boxes=None, protos=None)
    #     sparse_embeddings = sparse_embeddings[:bs]
    #     sparse_embeddings = list(torch.split(sparse_embeddings, 1, dim=0))
    #     dense_embeddings = self.kshot_fgsim_fusion(einops.rearrange(dense_embeddings,'(b l) c h w -> b l c h w',b=bs))
    #     return sparse_embeddings, dense_embeddings

    # def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
    #     sparse_embeddings, dense_embeddings = [], []
    #     fg_mean = fg_mask.mean(dim=1, keepdim=True)
    #     for item in fg_mean:
    #         # item 1 32 32
    #         points,labels = similarity_map_to_points(item, (1024,1024), t=0.9, down_sample= int(item.shape[-1]/16))
    #         coords_torch = torch.as_tensor(points, dtype=torch.float, device=fg_mask.device)
    #         labels_torch = torch.as_tensor(np.asarray(labels), dtype=torch.int, device=fg_mask.device)
    #         coords_torch, labels_torch = coords_torch[None, :, :], labels_torch[None, :]
    #         mask_input = torch.nn.functional.interpolate(item.unsqueeze(0), size=(256,256), mode='bilinear', align_corners=False)
    #         sparse_embedding, dense_embedding = sam_prompt_encoder(points=(coords_torch, labels_torch), masks=mask_input, boxes=None, protos=None)
    #         # sparse_embedding, dense_embedding = sam_prompt_encoder(points=None, masks=mask_input, boxes=None, protos=None)
    #         sparse_embeddings.append(sparse_embedding)
    #         dense_embeddings.append(dense_embedding)
    #     dense_embeddings = torch.cat(dense_embeddings, dim=0)

    #     print(sparse_embeddings[0].shape,dense_embeddings.shape)
    #     exit()
            
    # #     return sparse_embeddings, dense_embeddings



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
        dense_embeddings =  dense_embeddings[:,0,:,:]+ self.kshot_weight * self.kshot_fgsim_fusion(dense_embeddings)
        sparse_embeddings = [item[0] for item in sparse_embeddings]
        
        return sparse_embeddings, dense_embeddings





        # fg_mean = fg_mask.mean(dim=1, keepdim=True)

        # for item in fg_mean:
        #     points,labels = similarity_map_to_points(item, (1024,1024), t=0.8, down_sample= int(item.shape[-1]/16))
            

            # img = torch.nn.functional.interpolate(item.unsqueeze(0), size=(1024,1024), mode='bilinear', align_corners=False)
            # img = img.squeeze().detach().cpu().numpy()
            # img = np.asarray(img*255, dtype=np.uint8)
            # img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            # print(img.shape)

            # _num = len(p)//2

            # for point in p[:_num]:
            #     cv2.circle(img, (point[0],point[1]), 5, (255,0,0), -1)
            # save_path = 'logs/vis/clip_sm_point_fg.png'
            # cv2.imwrite(save_path, img)
            # print('save to', save_path)


            # for point in p[_num:]:
            #     cv2.circle(img, (point[0],point[1]), 5, (0,0,255), -1)
            # save_path = 'logs/vis/clip_sm_point_bg.png'
            # cv2.imwrite(save_path, img)
            # print('save to', save_path)
            # exit()






    def forward(self, fg_proto, fg_mask, bg_proto, bg_mask, query_feat,sam_prompt_encoder,proto,proto_pseudo):
        # 1. concat the  fg_token, fg_proto, learnable_token, then perform the foreground self-attention module
        bs = fg_proto.shape[0]

        # support_proto_SAM = proto[0]
        support_proto_fg_SAM,support_proto_bg_SAM = proto
        query_pseudo_fg_prototype_SAM,query_pseudo_bg_prototype_SAM = proto_pseudo


        fg_proto = self.vlm_dim_decrease(fg_proto)
        bg_proto = self.vlm_dim_decrease(bg_proto)

        # query_pseudo_prototype_SAM_fg = einops.rearrange(self.sam_dim_increase(einops.rearrange(query_pseudo_prototype_SAM[0],'b n d -> (b n) d')), '(b n) d -> b n d',b=bs)
        # query_pseudo_prototype_SAM_bg = einops.rearrange(self.sam_dim_increase(einops.rearrange(query_pseudo_prototype_SAM[1],'b n d -> (b n) d')), '(b n) d -> b n d',b=bs)

        # support_proto_SAM_fg = einops.rearrange(self.sam_dim_increase(einops.rearrange(support_proto_SAM,'b n d -> (b n) d')), '(b n) d -> b n d',b=bs)
        # support_proto_SAM_bg = einops.rearrange(self.sam_dim_increase(einops.rearrange(support_proto_SAM[1],'b n d -> (b n) d')), '(b n) d -> b n d',b=bs)


        # _fg = torch.cat([self.fg_token.expand(bs, -1, -1), support_proto_SAM,fg_proto, self.fg_learnable_token.expand(bs, -1, -1)], dim=1)
        _fg = torch.cat([self.fg_token.expand(bs, -1, -1), support_proto_fg_SAM,query_pseudo_fg_prototype_SAM,fg_proto, self.fg_learnable_token.expand(bs, -1, -1)], dim=1)

       
        # _fg = self.fg_self_attn(_fg,_fg,_fg,need_weights=False)[0][:, 0]
        _fg = self.fg_self_attn(_fg,_fg,_fg,need_weights=False)[0]
        fg_len = _fg.shape[1]
        _fg = _fg[:, 0]


    
        # 2. concat the bg_token, bg_proto, learnable_token, then perform the background self-attention module
        _bg = torch.cat([self.bg_token.expand(bs, -1, -1),support_proto_bg_SAM, query_pseudo_bg_prototype_SAM,bg_proto, self.bg_learnable_token.expand(bs, -1, -1)], dim=1)
        # _bg = self.bg_self_attn(_bg,_bg,_bg,need_weights=False)[0][:, 0]
        # _bg = self.bg_self_attn(_bg,_bg,_bg,need_weights=False)[0]
        _bg = self.fg_self_attn(_bg,_bg,_bg,need_weights=False)[0]

        bg_len = _bg.shape[1]
        _bg = _bg[:, 0]


        # ## 3. cross attention
        # fg_bg = torch.cat([_fg, _bg], dim=1) # b 11 512, b 30 512
        # out = self.cross_attn(fg_bg, fg_bg, fg_bg, need_weights=False)[0]

        # _fg = out[:, 0]
        # _bg = out[:, fg_len]

        da_prompt = self.da_prompt_reducer(torch.cat([_fg, _bg], dim=1)) # 4 256



        sparse_embeddings, dense_embeddings = self.similarity_2_points_2_sparse_dense(fg_mask,sam_prompt_encoder)
        sparse_embeddings, dense_embeddings = self.da_prompt_enhance(sparse_embeddings, dense_embeddings,fg_mask, bg_mask, da_prompt, query_feat)
        


        # for sparse_embedding in sparse_embeddings:
        #     print(sparse_embedding.shape)
        # print('----------------')
        # print(dense_embeddings.shape)


        # # torch.Size([1, 49, 256])
        # # torch.Size([1, 31, 256])
        # # ----------------
        # # torch.Size([2, 256, 64, 64])


        return sparse_embeddings, dense_embeddings, da_prompt


        
        
        





        # sparse_embeddings, dense_embeddings = 
        
        
        # 2. get the prompt feature, and the point prompt feature
        sparse_prompt = self.sm_2_points_2_sparse(fg_mask,sam_point_encoder)



        ## 是否要for 循环单独处理每个点


        
        
        # 3. get the geometric feature
        geometric_prompt = self.adapter_of_mask_encoder(fg_mask, bg_mask, sam_mask_encoder) # TODO 4 256 64 64
        
        
        # sparse_prompt = 

        # 4. get the propmt alignment feature
        
        dense_prompt = self.prompt_alignment(geometric_prompt,_semantic, query_feat)

        return sparse_prompt, dense_prompt