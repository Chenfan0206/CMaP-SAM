import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from efficientnet_pytorch import EfficientNet
import einops

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)


class LayerNorm2d(nn.Module):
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



class BridgeSideTuning(nn.Module):
    def __init__(self,args):
        super().__init__()

        ## clip dim, 512, sparse_dim 256, dense_dim 256

        self.args = args

        if args.bst_backbone_type == "EB0":
            self.domain_branch = EfficientNet.from_pretrained('efficientnet-b0')
            dims = [32, 24, 40, 80]
        
        if args.bst_backbone_type == "RN18":
            self.domain_branch = torchvision.models.resnet18(pretrained=True)
            del self.domain_branch.fc 
            del self.domain_branch.avgpool
            dims = [64, 128, 256, 512]
        if args.bst_backbone_type == "MBV4m":
            import timm
            self.domain_branch = timm.create_model('mobilenetv4_hybrid_medium.e200_r256_in12k_ft_in1k',pretrained=True,num_classes=0,features_only=True)  # remove classifier nn.Linear)
            dims = [32, 48, 80, 160]


        for p in self.domain_branch.parameters(): 
            p.requires_grad = False
        self.domain_branch.eval()

        dims1 = [256, 256, 256, 256] # sam
        dims2 = [768, 768, 768, 768] # clip
        da_dim = 1024
        


        self.necks = nn.ModuleList()
        self.adains = nn.ModuleList()
        for i, (dim, dim1, dim2) in enumerate(zip(dims, dims1, dims2)):
            self.necks.append(
                nn.Sequential(
                    nn.Conv2d(dim+dim1+dim2, dim, kernel_size=3, padding=1, bias=True),
                    LayerNorm2d(dim)
            ))
            self.adains.append(AdaIN(dim, da_dim))

        self.final_conv = nn.Conv2d(sum(dims), 256, kernel_size=3, padding=1, bias=True,groups=8)
        # self.alpha = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.zeros(dims1[-1]))

    

    def forward_EB0(self, x, feats1, feat2, da_prompt): # feats1 4个4 256 64 64   feat2   4 512 7 7
        intermediate = []
        with torch.no_grad():
            # Stem
            x = self.domain_branch._swish(self.domain_branch._bn0(self.domain_branch._conv_stem(x))) # 1/2 size
            prev_x = x
            # print(x.shape)

            _all = []
            _all.append(x)
            intermediate.append(x)

        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[0], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[0], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[0](x)
        x = self.adains[0](x, da_prompt)

        # Blocks
        neck_idx = 1
        for idx, block in enumerate(self.domain_branch._blocks):
            drop_connect_rate = self.domain_branch._global_params.drop_connect_rate
            if drop_connect_rate:
                drop_connect_rate *= float(idx) / len(self.domain_branch._blocks)  # scale drop connect_rate
            with torch.no_grad():
                x = block(x, drop_connect_rate=drop_connect_rate)
            if prev_x.size(2) > x.size(2):
                if x.size(2) >= 256:
                    intermediate.append(x)
                _all.append(x)
                x_shape = x.shape[-2:]
                # print(neck_idx, x.shape[1],feats1[neck_idx].shape[1],feat2[neck_idx].shape[1],x_shape)
                x = torch.cat([x, F.interpolate(feats1[neck_idx], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[neck_idx], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
                x = self.necks[neck_idx](x)
                x = self.adains[neck_idx](x, da_prompt)
                neck_idx += 1
                prev_x = x
            if neck_idx == 4:
                break
        
        sam_shape = feats1[0].shape[-2:]
        _all = [F.interpolate(x, size=sam_shape, mode='bilinear', align_corners=False) for x in _all]
        _all = torch.cat(_all, dim=1)
        # _all = feats1[-1]+ self.alpha * self.final_conv(_all)
        _all = feats1[-1]+ self.alpha[None,:,None,None] * self.final_conv(_all)

        return _all, intermediate




    def forward_RN18(self, x, feats1, feat2, da_prompt): # feats1 4个4 256 64 64   feat2   4 512 7 7
        with torch.no_grad():
            x = self.domain_branch.conv1(x)
            x = self.domain_branch.bn1(x)
            x = self.domain_branch.relu(x)
            x = self.domain_branch.maxpool(x)
            x = self.domain_branch.layer1(x) # 4 128 64 64
            _x = x
        
        _all = []
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[0], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[0], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[0](x)
        x = self.adains[0](x, da_prompt)
        
        x = self.domain_branch.layer2(x)
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[1], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[1], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[1](x)
        x = self.adains[1](x, da_prompt)

        x = self.domain_branch.layer3(x)
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[2], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[2], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[2](x)
        x = self.adains[2](x, da_prompt)

        x = self.domain_branch.layer4(x)
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[3], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[3], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[3](x)
        x = self.adains[3](x, da_prompt)
        
        sam_shape = feats1[0].shape[-2:]
        _all = [F.interpolate(x, size=sam_shape, mode='bilinear', align_corners=False) for x in _all]
        _all = torch.cat(_all, dim=1)
        

        # return feats1[-1]+ self.alpha * self.final_conv(_all), [_x]
        return feats1[-1]+ self.alpha[None,:,None,None] * self.final_conv(_all), [_x]

        


    def forward_MBV4m(self, x, feats1, feat2, da_prompt): # feats1 4个4 256 64 64   feat2   4 512 7 7

        # print("MBV4m")
        # output = self.domain_branch(x)
        # for o in output:
        #     print(o.shape)
        

        with torch.no_grad():
            x = self.domain_branch.conv_stem(x)
            x = self.domain_branch.bn1(x)
            
            _all = []
            _all.append(x)
            intermediate = []
            intermediate.append(x)
        
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[0], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[0], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[0](x)
        x = self.adains[0](x, da_prompt)

        neck_idx = 1
        for idx, block in enumerate(self.domain_branch.blocks):
            with torch.no_grad():
                x = block(x)
            if x.size(2) >= 256:
                intermediate.append(x)
            _all.append(x)
            x_shape = x.shape[-2:]
            x = torch.cat([x, F.interpolate(feats1[neck_idx], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[neck_idx], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
            x = self.necks[neck_idx](x)
            x = self.adains[neck_idx](x, da_prompt)
            neck_idx += 1
            if neck_idx == 4:
                break
        sam_shape = feats1[0].shape[-2:]
        _all = [F.interpolate(x, size=sam_shape, mode='bilinear', align_corners=False) for x in _all]
        _all = torch.cat(_all, dim=1)
        # _all = feats1[-1]+ self.alpha * self.final_conv(_all)
        _all = feats1[-1]+ self.alpha[None,:,None,None] * self.final_conv(_all)

        return _all, intermediate


    def forward(self, x, feats1, feat2, sparse_embeddings): # feats1 4个4 256 64 64   feat2   4 512 7 7

        for idx in range(len(feat2)):
            side = int(feat2[idx][:, 1:, :].shape[1] ** 0.5)
            feat2[idx] = einops.rearrange(feat2[idx][:, 1:, :], 'b (h w) c -> b c h w',h=side)
        
        if self.args.bst_backbone_type == "EB0":
            return self.forward_EB0(x, feats1, feat2, sparse_embeddings)
        
        if self.args.bst_backbone_type == "RN18":
            return self.forward_RN18(x, feats1, feat2, sparse_embeddings)
        
        if self.args.bst_backbone_type == "MBV4m":
            return self.forward_MBV4m(x, feats1, feat2, sparse_embeddings)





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



class Refiner(nn.Module):
    def __init__(self, low_channels=64, inter_channels=16):
        super().__init__()
        # self.low_channels = low_channels
        # self.inter_channels = inter_channels
        # self.low_conv = nn.Conv2d(low_channels, inter_channels, kernel_size=3, padding=1, bias=True,groups=4)
        # self.logits_conv = nn.Conv2d(1, self.inter_channels, kernel_size=3, padding=1, bias=True)
        # self.final_conv = nn.Conv2d(inter_channels*2+1, 1, kernel_size=3, padding=1, bias=True)
        self.increase_dim = nn.Conv2d(1, inter_channels, kernel_size=3, padding=1, bias=True)
        self.norm_layer = nn.GroupNorm(num_channels=inter_channels, num_groups=4, eps=1e-6, affine=True)
        self.conv_y = nn.Conv2d(low_channels, inter_channels, kernel_size=3, padding=1, bias=True)
        self.conv_b = nn.Conv2d(low_channels, inter_channels, kernel_size=3, padding=1, bias=True)
        self.reduce_dim = nn.Conv2d(inter_channels+1, 1, kernel_size=3, padding=1, bias=True)
    
    def forward(self, x, low_features):
        feature_shape = low_features.shape[-2:]
        x = F.interpolate(x, size=feature_shape, mode='bilinear', align_corners=False)
        _x = self.increase_dim(x)
        _x = self.norm_layer(_x)
        _x = _x * self.conv_y(low_features) + self.conv_b(low_features)
        _x = torch.cat([_x, x], dim=1)
        _x = self.reduce_dim(_x)
        return _x

class Refiner_multistage(nn.Module):
    def __init__(self, low_channels=[24,32], inter_channels=16):
        super().__init__()
        self.refiners = nn.ModuleList()
        for low_channel in low_channels:
            self.refiners.append(Refiner(low_channel, inter_channels))
    
    def forward(self, x, low_features):
        intermediate = []
        # for refiner, low_feat in zip(self.refiners, low_features.reverse()):
        #     x = refiner(x, low_feat)
        #     intermediate.append(x)
        for i in range(len(self.refiners)):
            x = self.refiners[i](x, low_features[-i-1])
            intermediate.append(x)
        return intermediate