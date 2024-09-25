import torch
import torch.nn as nn
import torch.nn.functional as F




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








class SideAdapter2D(nn.Module):
    def __init__(self, vlm_dim=512,sparse_dim=256,dense_dim=256):
        super().__init__()

        ## clip dim, 512, sparse_dim 256, dense_dim 256

        self.adapter_inner_dim = 64
        self.dense_dim = dense_dim
        self.sparse_dim = sparse_dim
        
        
        self.fg_mean_conv = nn.Sequential(
            nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU()
        )

        self.fg_variance_conv = nn.Sequential(
            nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU()
        )
        self.bg_variance_conv = nn.Sequential(
            nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU()
        )
        self.bg_mean_conv = nn.Sequential(
            nn.Conv2d(1, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU()
        )

        self.adapter = nn.Sequential(
            nn.Conv2d(self.adapter_inner_dim*4, self.adapter_inner_dim, kernel_size=3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(self.adapter_inner_dim, self.dense_dim , kernel_size=3, padding=1, bias=False),
        )
        
        self.alpha = nn.Parameter(torch.tensor(0.0))

    

    def forward(self, fg_masks, bg_masks, sam_mask_encoder):

        fg_mean = fg_masks.mean(dim=1, keepdim=True)
        fg_mean = torch.nn.functional.interpolate(fg_mean, size=(256,256), mode='bilinear', align_corners=False)

        with torch.no_grad():
            out = sam_mask_encoder(fg_mean)

        fg_variance = fg_masks.var(dim=1, keepdim=True)
        bg_mean = bg_masks.mean(dim=1, keepdim=True)
        bg_variance = bg_masks.var(dim=1, keepdim=True)

        fg_mean = torch.nn.functional.interpolate(fg_mean, size=(64,64), mode='bilinear', align_corners=False)
        fg_variance = torch.nn.functional.interpolate(fg_variance, size=(64,64), mode='bilinear', align_corners=False)
        bg_mean = torch.nn.functional.interpolate(bg_mean, size=(64,64), mode='bilinear', align_corners=False)
        bg_variance = torch.nn.functional.interpolate(bg_variance, size=(64,64), mode='bilinear', align_corners=False)

        fg_mean = self.fg_mean_conv(fg_mean)
        fg_variance = self.fg_variance_conv(fg_variance)
        bg_variance = self.bg_variance_conv(bg_variance)
        bg_mean = self.bg_mean_conv(bg_mean)
        
        out = out + self.adapter(torch.cat([fg_mean, fg_variance, bg_variance, bg_mean], dim=1))*self.alpha

        return out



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
        self.norm_layer = nn.GroupNorm(num_channels=f_channels, num_groups=32, eps=1e-6, affine=True)
        self.conv_y = nn.Conv2d(zq_channels, f_channels, kernel_size=3, stride=1, padding=1)
        self.conv_b = nn.Conv2d(zq_channels, f_channels, kernel_size=3, stride=1, padding=1)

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
        self.fcs = nn.Sequential(
            nn.SiLU(),
            nn.Linear(y_dim, 2 * x_dim, bias=True)
        )
    def forward(self, x, y):
        shift, scale = self.fcs(y).chunk(2, dim=1)
        return modulate(x, shift, scale)



class PromptAlignment(nn.Module):
    def __init__(self,semantic_dim, geometric_dim, query_dim):
        super().__init__()
        self.adain = AdaIN(query_dim, semantic_dim)
        self.spatial_norm = SpatialNorm(geometric_dim,query_dim)
        self.sparse_mlp = MLP(query_dim*2, query_dim//2, geometric_dim)
        self.dense_conv = nn.Conv2d(geometric_dim, geometric_dim, kernel_size=3, stride=1, padding=1)
        self.alpha = nn.Parameter(torch.tensor(0.0))


    def forward(self, geometric_prompt, semantic_prompt, query_feat):
        query_feat = torch.nn.functional.interpolate(query_feat, size=(64,64), mode='bilinear', align_corners=False)
        adain_out = self.adain(query_feat, semantic_prompt) # 4 512 64 64
        sn_out = self.spatial_norm(geometric_prompt,adain_out) # 4 256 64 64
        sparse_prompt = self.sparse_mlp(semantic_prompt) # 4 256
        # dense_prompt = self.dense_conv(sn_out)+geometric_prompt # 4 256 64 64
        dense_prompt = self.dense_conv(sn_out) * self.alpha + geometric_prompt # 4 256 64 64
        return sparse_prompt, dense_prompt

 
class CMP_module(nn.Module):
    def __init__(self, args):
        super(CMP_module, self).__init__()

        # 1. init fg_token, bg_token, learnable_token, according to args
        token_dim = {
            "ViT-B/16":512
        }
        self.token_dim = token_dim[args.vlm_backbone_type]
        self.fg_token = nn.Parameter(torch.randn(1, 1, self.token_dim))
        self.bg_token = nn.Parameter(torch.randn(1, 1, self.token_dim))
        self.learnable_token = nn.Parameter(torch.randn(1,args.num_learnable_token, self.token_dim))
        
        # 2. init foregorund self-attention module, background self-attention module, and cross-attention module
        self.fg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)
        self.bg_self_attn = nn.MultiheadAttention(embed_dim=self.token_dim, num_heads=8, dropout=0.1,batch_first=True)
        
        # 3. init side-adapter of mask encoder, and output the gemoetric feature
        self.adapter_of_mask_encoder = SideAdapter2D(vlm_dim=self.token_dim,sparse_dim=256,dense_dim=256)
        self.prompt_alignment = PromptAlignment(semantic_dim=1024, geometric_dim=256, query_dim=512)

        self.init_weights()



    def init_weights(self):
        ## nn.conv2d, nn.linear
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.LayerNorm, LayerNorm2d)):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.MultiheadAttention):
                nn.init.constant_(m.in_proj_weight, 0)
                nn.init.constant_(m.in_proj_bias, 0)
                nn.init.constant_(m.out_proj.weight, 0)
                nn.init.constant_(m.out_proj.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)
        

    def forward(self, fg_proto, fg_mask, bg_proto, bg_mask, query_feat,sam_mask_encoder):
        # 1. concat the  fg_token, fg_proto, learnable_token, then perform the foreground self-attention module
        bs = fg_proto.shape[0]
        _fg = torch.cat([self.fg_token.expand(bs, -1, -1), fg_proto, self.learnable_token.expand(bs, -1, -1)], dim=1)
        _fg = self.fg_self_attn(_fg,_fg,_fg,need_weights=False)[0][:, 0]
        
        # 2. concat the bg_token, bg_proto, learnable_token, then perform the background self-attention module
        _bg = torch.cat([self.bg_token.expand(bs, -1, -1), bg_proto, self.learnable_token.expand(bs, -1, -1)], dim=1)
        _bg = self.bg_self_attn(_bg,_bg,_bg,need_weights=False)[0][:, 0]
        
        _semantic = torch.cat([_fg, _bg], dim=1) # 4 1024
        
        
        # 2. get the prompt feature, and the point prompt feature
        
        
        # 3. get the geometric feature
        geometric_prompt = self.adapter_of_mask_encoder(fg_mask, bg_mask, sam_mask_encoder) # TODO 4 256 64 64
        
        
        # 4. get the propmt alignment feature
        
        sparse_prompt, dense_prompt = self.prompt_alignment(geometric_prompt,_semantic, query_feat)

        return sparse_prompt, dense_prompt