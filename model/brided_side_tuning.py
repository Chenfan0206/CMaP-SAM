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
    def __init__(self, ):
        super().__init__()

        ## clip dim, 512, sparse_dim 256, dense_dim 256

        # self.domain_branch = EfficientNet.from_pretrained('efficientnet-b0')

        self.domain_branch = torchvision.models.resnet18(pretrained=True)
        del self.domain_branch.fc 
        del self.domain_branch.avgpool
        for p in self.domain_branch.parameters(): 
            p.requires_grad = False
        self.domain_branch.eval()

        dims = [64, 128, 256, 512]
        dims1 = [256, 256, 256, 256]
        # dims2 = [512, 512, 512, 512]
        dims2 = [768, 768, 768, 768]
        


        self.necks = nn.ModuleList()
        self.adains = nn.ModuleList()
        for i, (dim, dim1, dim2) in enumerate(zip(dims, dims1, dims2)):
            self.necks.append(
                nn.Sequential(
                    nn.Conv2d(dim+dim1+dim2, dim, kernel_size=3, padding=1, bias=True),
                    LayerNorm2d(dim)
            ))
            # self.adains.append(AdaIN(dim, 2*dims1[0]))
            self.adains.append(AdaIN(dim, dims1[0]))

        
        self.final_conv = nn.Conv2d(sum(dims), 256, kernel_size=3, padding=1, bias=True)
        self.alpha = nn.Parameter(torch.tensor(0.0))

    

    def forward(self, x, feats1, feat2, sparse_embeddings): # feats1 4个4 256 64 64   feat2   4 512 7 7
        with torch.no_grad():
            x = self.domain_branch.conv1(x)
            x = self.domain_branch.bn1(x)
            x = self.domain_branch.relu(x)
            x = self.domain_branch.maxpool(x)
            x = self.domain_branch.layer1(x) # 4 128 64 64
            _x = x
            

        _all = []
        _all.append(x)

        for idx in range(len(feat2)):
            side = int(feat2[idx][:, 1:, :].shape[1] ** 0.5)
            feat2[idx] = einops.rearrange(feat2[idx][:, 1:, :], 'b (h w) c -> b c h w',h=side)

        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[0], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[0], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[0](x)
        x = self.adains[0](x, sparse_embeddings)
        
        x = self.domain_branch.layer2(x)
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[1], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[1], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[1](x)
        x = self.adains[1](x, sparse_embeddings)

        x = self.domain_branch.layer3(x)
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[2], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[2], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[2](x)
        x = self.adains[2](x, sparse_embeddings)

        x = self.domain_branch.layer4(x)
        _all.append(x)
        x_shape = x.shape[-2:]
        x = torch.cat([x, F.interpolate(feats1[3], size=x_shape, mode='bilinear', align_corners=False), F.interpolate(feat2[3], size=x_shape, mode='bilinear', align_corners=False)], dim=1)
        x = self.necks[3](x)
        x = self.adains[3](x, sparse_embeddings)
        
        sam_shape = feats1[0].shape[-2:]
        _all = [F.interpolate(x, size=sam_shape, mode='bilinear', align_corners=False) for x in _all]
        _all = torch.cat(_all, dim=1)
        

        return feats1[-1]+ self.alpha * self.final_conv(_all), _x



class Refiner(nn.Module):
    def __init__(self, low_channels=64, inter_channels=16):
        super().__init__()
        self.low_channels = low_channels
        self.inter_channels = inter_channels
        self.low_conv = nn.Conv2d(low_channels, inter_channels, kernel_size=3, padding=1, bias=True,groups=low_channels//4)
        self.logits_conv = nn.Conv2d(1, self.inter_channels, kernel_size=3, padding=1, bias=True)
        self.final_conv = nn.Conv2d(inter_channels*2+1, 1, kernel_size=3, padding=1, bias=True)
    
    def forward(self, x, low_features):
        _x = self.logits_conv(x)
        low_features = self.low_conv(low_features)
        _x = torch.cat([x,_x, low_features], dim=1)
        _x = self.final_conv(_x)
        return _x