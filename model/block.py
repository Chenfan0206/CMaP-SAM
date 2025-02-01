import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# def modulate(x, shift, scale):
#     return x * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)

def modulate(x, shift, scale):
    return x * (1 + scale) + shift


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


class SpatialNorm(nn.Module):
    def __init__(
        self,
        f_channels,
        zq_channels,
    ):
        super().__init__()
        self.norm_layer = nn.GroupNorm(num_channels=f_channels, num_groups=16, eps=1e-6, affine=True)
        self.fcs = nn.Sequential(
                nn.Linear(zq_channels, zq_channels//4 ,bias=True),
                nn.SiLU(),
                nn.Linear(zq_channels//4, 2 * f_channels, bias=True)
                )


    def forward(self, f, zq):
        shift, scale = self.fcs(zq).chunk(2, dim=1)
        norm_f = self.norm_layer(f)
        new_f = norm_f * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)
        return new_f
    
    
    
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





# def unnorm(img,mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]):
#     device = img.device
#     img = img * torch.tensor(std).view(1,3,1,1).to(device) + torch.tensor(mean).view(1,3,1,1).to(device)
#     return img

def unnorm(img,mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    device = img.device
    img = img * torch.tensor(std).view(1,3,1,1).to(device) + torch.tensor(mean).view(1,3,1,1).to(device)
    return img



def renorm(img, old_mean=[0.48145466, 0.4578275, 0.40821073], old_std=[0.26862954, 0.26130258, 0.27577711], new_mean= [0.485, 0.456, 0.406], new_std=[0.229, 0.224, 0.225]):
    device = img.device
    unnorm_img = unnorm(img, old_mean, old_std)
    img = (unnorm_img - torch.tensor(new_mean).view(1,3,1,1).to(device)) / torch.tensor(new_std).view(1,3,1,1).to(device)
    return img




def fix_bn(m):
    classname = m.__class__.__name__
    if classname.find('BatchNorm') != -1:
        m.eval()

def Weighted_GAP(supp_feat, mask):
    supp_feat = supp_feat * mask
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3])) * feat_h * feat_w + 0.0005
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area
    return supp_feat


def Weighted_GAP_Nway(supp_feat, mask):
    # supp_feat: B N C H W
    # mask: B N H W
    B, N, C, H, W = supp_feat.shape
    supp_feat = supp_feat.view(B * N, C, H, W)
    mask = mask.view(B * N, 1, H, W)
    supp_feat = supp_feat * mask
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (feat_h, feat_w)) * feat_h * feat_w+ 0.0005
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=(feat_h, feat_w))* feat_h* feat_w/ area
    supp_feat = supp_feat.view(B, N, C)
    return supp_feat












class AdaptiveMaskFusion(nn.Module):
    """自适应权重版本"""
    def __init__(self):
        super().__init__()
        
        # 空间增强
        self.spatial_enhance = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 4, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 自适应权重生成网络
        self.weight_net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),  # 3个先验channels
            nn.BatchNorm2d(8),
            nn.ReLU(inplace=True),
            nn.Conv2d(8, 3, kernel_size=1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x):
        # 1. 生成三种先验
        avg_prior = torch.mean(x, dim=1, keepdim=True)
        max_prior = torch.max(x, dim=1, keepdim=True)[0]
        
        x_enhanced = x * self.spatial_enhance(x)
        dynamic_prior = torch.mean(x_enhanced, dim=1, keepdim=True)
        
        # 2. 拼接所有先验
        priors = torch.cat([avg_prior, max_prior, dynamic_prior], dim=1)
        
        # 3. 生成自适应权重
        weights = self.weight_net(priors)
        
        # 4. 加权融合
        out = (priors * weights).sum(dim=1, keepdim=True)
        
        return out