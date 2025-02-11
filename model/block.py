import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import numpy as np
import os
import time
import cv2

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
    
# def find_proposals(feat1, feat2, proposals, threshold=0.35):
#     # feat1: b num c, feat2: b c, proposals: b num h w
#     normed_f1 = F.normalize(feat1, p=2, dim=-1)
#     normed_f2 = F.normalize(feat2, p=2, dim=-1)
#     similarity = torch.einsum('b n c, b c -> b n', normed_f1, normed_f2)

#     batch_size = similarity.shape[0]
#     h, w = proposals.shape[-2:]
#     final_proposals = torch.zeros((batch_size, h, w), device=proposals.device)

#     for b in range(batch_size):
#         # Find indices where similarity > threshold
#         positive_ids = torch.where(similarity[b] > threshold)[0]
        
#         if len(positive_ids) == 0:
#             # If no proposals above threshold, take the one with max similarity
#             positive_ids = torch.argmax(similarity[b]).unsqueeze(0)
            
#         # Get corresponding proposals and merge them
#         selected_proposals = proposals[b, positive_ids]  # num_positive x h x w
#         merged_proposal = torch.any(selected_proposals, dim=0).float()
#         final_proposals[b] = merged_proposal

#     return final_proposals

def find_proposals(feat1, feat2, proposals, threshold=0.35):
    # feat1: b num c, feat2: b c, proposals: b num h w (h=w=64)
    normed_f1 = F.normalize(feat1, p=2, dim=-1)
    normed_f2 = F.normalize(feat2, p=2, dim=-1)
    similarity = torch.einsum('b n c, b c -> b n', normed_f1, normed_f2)
    # Get top 8 most similar proposals
    _, topk_indices = torch.topk(similarity, k=8, dim=1)  # b 8
    topk_proposals = torch.gather(proposals, dim=1, index=topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, proposals.shape[2], proposals.shape[3]))  # b 8 h w


    batch_size = similarity.shape[0]
    h, w = proposals.shape[-2:]  # 64, 64
    final_proposals = torch.zeros((batch_size, h, w), device=proposals.device)
    batch_points = [[] for _ in range(batch_size)]
    
    # 使用3*3的腐蚀核
    kernel = torch.ones(3, 3, device=proposals.device)

    def get_points_from_mask(mask, num_points=2):
        y_coords, x_coords = torch.where(mask)
        if len(y_coords) == 0:
            return []
        
        num_points = min(num_points, len(y_coords))
        indices = torch.randperm(len(y_coords))[:num_points]
        return [(y_coords[idx].item(), x_coords[idx].item()) for idx in indices]

    def erode_and_sample(proposal, initial_erode_times, proposal_idx):
        binary_proposal = proposal > 0.5
        original_area = torch.sum(binary_proposal)
        
        for erode_times in range(initial_erode_times, -1, -1):
            eroded = binary_proposal.clone()
            
            if erode_times > 0:
                for step in range(erode_times):
                    prev_area = torch.sum(eroded)
                    eroded = torch.nn.functional.conv2d(
                        eroded.float().unsqueeze(0).unsqueeze(0),
                        kernel.unsqueeze(0).unsqueeze(0),
                        padding=1
                    ).squeeze() == 9
                    
                    current_area = torch.sum(eroded)
                    # 如果单次腐蚀后面积减少太多（比如减少超过50%），提前停止腐蚀
                    if current_area < prev_area * 0.5:
                        break
            
            points = get_points_from_mask(eroded)
            if points:
                # print(f"Proposal {proposal_idx}: Original area={original_area}, "
                    #   f"Final area={torch.sum(eroded)}, Erode times={step if erode_times > 0 else 0}")
                return points
        
        # 如果腐蚀后找不到点，直接从原始proposal中采样
        # print(f"Proposal {proposal_idx}: Using original proposal, area={original_area}")
        return get_points_from_mask(binary_proposal)

    for b in range(batch_size):
        positive_ids = torch.where(similarity[b] > threshold)[0]
        
        if len(positive_ids) == 0:
            positive_ids = torch.argmax(similarity[b]).unsqueeze(0)
            
        selected_proposals = proposals[b, positive_ids]
        
        for prop_idx in range(len(positive_ids)):
            proposal = selected_proposals[prop_idx]
            
            # 调整腐蚀次数计算
            area = torch.sum(proposal > 0.5)
            # 对于64*64的零散mask，使用更保守的腐蚀次数
            # 每500个像素点腐蚀1次，最多腐蚀4次
            initial_erode_times = min(max(1, int(area // 500)), 4)
            
            points = erode_and_sample(proposal, initial_erode_times, prop_idx)
            batch_points[b].extend(points)
        
        merged_proposal = torch.any(selected_proposals > 0.5, dim=0).float()
        final_proposals[b] = merged_proposal
    # visualize_proposals_with_points(final_proposals, batch_points, save_dir='mine/ignore/proposals_with_points')

    return final_proposals, batch_points,topk_proposals


def reorder_vectors_efficient(tmp, class_ids):
    # tmp shape: [batch, 20, 768]
    # # class_ids shape: [batch]
    # batch_size = tmp.shape[0]
    # device = tmp.device
    # indices = torch.arange(20, device=device).repeat(batch_size, 1)  # [batch, 20]
    # mask = indices == class_ids.unsqueeze(1)  # [batch, 20]
    # new_indices = torch.where(mask, 
    #                         torch.zeros_like(indices), 
    #                         indices + 1)
    # result = torch.gather(tmp, 1, new_indices.unsqueeze(-1).expand(-1, -1, tmp.shape[-1]))
    
    # return result
        # tmp shape: [batch, 20, 768]
    # class_ids shape: [batch]
    batch_size = tmp.shape[0]
    device = tmp.device
    
    # 创建一个新的tensor来存储重排后的结果
    result = torch.zeros_like(tmp)
    
    # 对每个batch样本进行处理
    for i in range(batch_size):
        selected_idx = class_ids[i]
        
        # 获取需要移动到第一位的向量
        selected_vector = tmp[i, selected_idx:selected_idx+1]  # 保持维度 [1, 768]
        
        # 获取其他向量并保持顺序
        other_vectors = torch.cat([
            tmp[i, :selected_idx],
            tmp[i, selected_idx+1:]
        ], dim=0)
        
        # 组合结果
        result[i] = torch.cat([selected_vector, other_vectors], dim=0)
    
    return result



def find_proposals_audio(feat1, feat2, proposals, threshold=0.5):
    similarity = torch.softmax(torch.einsum('b n c, b t c -> b n t', feat1, feat2), dim=-1)[:,:,0]
    _ids = similarity > threshold
    _ids = _ids.unsqueeze(-1).unsqueeze(-1)
    masked_proposals = proposals * _ids
    combined_mask = (masked_proposals > 0).any(dim=1)
    # Get top 8 most similar proposals
    _, topk_indices = torch.topk(similarity, k=8, dim=1)  # b 8
    topk_proposals = torch.gather(proposals, dim=1, index=topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, proposals.shape[2], proposals.shape[3]))  # b 8 h w


    batch_size = similarity.shape[0]
    h, w = proposals.shape[-2:]  # 64, 64
    final_proposals = torch.zeros((batch_size, h, w), device=proposals.device)
    batch_points = [[] for _ in range(batch_size)]
    
    # 使用3*3的腐蚀核
    kernel = torch.ones(3, 3, device=proposals.device)

    def get_points_from_mask(mask, num_points=2):
        y_coords, x_coords = torch.where(mask)
        if len(y_coords) == 0:
            return []
        
        num_points = min(num_points, len(y_coords))
        indices = torch.randperm(len(y_coords))[:num_points]
        return [(y_coords[idx].item(), x_coords[idx].item()) for idx in indices]

    def erode_and_sample(proposal, initial_erode_times, proposal_idx):
        binary_proposal = proposal > 0.5
        original_area = torch.sum(binary_proposal)
        
        for erode_times in range(initial_erode_times, -1, -1):
            eroded = binary_proposal.clone()
            
            if erode_times > 0:
                for step in range(erode_times):
                    prev_area = torch.sum(eroded)
                    eroded = torch.nn.functional.conv2d(
                        eroded.float().unsqueeze(0).unsqueeze(0),
                        kernel.unsqueeze(0).unsqueeze(0),
                        padding=1
                    ).squeeze() == 9
                    
                    current_area = torch.sum(eroded)
                    # 如果单次腐蚀后面积减少太多（比如减少超过50%），提前停止腐蚀
                    if current_area < prev_area * 0.5:
                        break
            
            points = get_points_from_mask(eroded)
            if points:
                # print(f"Proposal {proposal_idx}: Original area={original_area}, "
                    #   f"Final area={torch.sum(eroded)}, Erode times={step if erode_times > 0 else 0}")
                return points
        
        # 如果腐蚀后找不到点，直接从原始proposal中采样
        # print(f"Proposal {proposal_idx}: Using original proposal, area={original_area}")
        return get_points_from_mask(binary_proposal)

    for b in range(batch_size):
        positive_ids = torch.where(similarity[b] > threshold)[0]
        
        if len(positive_ids) == 0:
            positive_ids = torch.argmax(similarity[b]).unsqueeze(0)
            
        selected_proposals = proposals[b, positive_ids]
        
        for prop_idx in range(len(positive_ids)):
            proposal = selected_proposals[prop_idx]
            
            # 调整腐蚀次数计算
            area = torch.sum(proposal > 0.5)
            # 对于64*64的零散mask，使用更保守的腐蚀次数
            # 每500个像素点腐蚀1次，最多腐蚀4次
            initial_erode_times = min(max(1, int(area // 500)), 4)
            
            points = erode_and_sample(proposal, initial_erode_times, prop_idx)
            batch_points[b].extend(points)
        
        merged_proposal = torch.any(selected_proposals > 0.5, dim=0).float()
        final_proposals[b] = merged_proposal
    return combined_mask, batch_points,topk_proposals







def find_proposals_v2(feat1, feat2, proposals, threshold=0.5):
    similarity = torch.softmax(torch.einsum('b n c, b t c -> b n t', feat1, feat2), dim=-1)[:,:,0]
    _ids = similarity > threshold
    _ids = _ids.unsqueeze(-1).unsqueeze(-1)
    masked_proposals = proposals * _ids
    combined_mask = (masked_proposals > 0).any(dim=1)
    # Get top 8 most similar proposals
    _, topk_indices = torch.topk(similarity, k=8, dim=1)  # b 8
    topk_proposals = torch.gather(proposals, dim=1, index=topk_indices.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, proposals.shape[2], proposals.shape[3]))  # b 8 h w


    batch_size = similarity.shape[0]
    h, w = proposals.shape[-2:]  # 64, 64
    final_proposals = torch.zeros((batch_size, h, w), device=proposals.device)
    batch_points = [[] for _ in range(batch_size)]
    
    # 使用3*3的腐蚀核
    kernel = torch.ones(3, 3, device=proposals.device)

    def get_points_from_mask(mask, num_points=2):
        y_coords, x_coords = torch.where(mask)
        if len(y_coords) == 0:
            return []
        
        num_points = min(num_points, len(y_coords))
        indices = torch.randperm(len(y_coords))[:num_points]
        return [(y_coords[idx].item(), x_coords[idx].item()) for idx in indices]

    def erode_and_sample(proposal, initial_erode_times, proposal_idx):
        binary_proposal = proposal > 0.5
        original_area = torch.sum(binary_proposal)
        
        for erode_times in range(initial_erode_times, -1, -1):
            eroded = binary_proposal.clone()
            
            if erode_times > 0:
                for step in range(erode_times):
                    prev_area = torch.sum(eroded)
                    eroded = torch.nn.functional.conv2d(
                        eroded.float().unsqueeze(0).unsqueeze(0),
                        kernel.unsqueeze(0).unsqueeze(0),
                        padding=1
                    ).squeeze() == 9
                    
                    current_area = torch.sum(eroded)
                    # 如果单次腐蚀后面积减少太多（比如减少超过50%），提前停止腐蚀
                    if current_area < prev_area * 0.5:
                        break
            
            points = get_points_from_mask(eroded)
            if points:
                # print(f"Proposal {proposal_idx}: Original area={original_area}, "
                    #   f"Final area={torch.sum(eroded)}, Erode times={step if erode_times > 0 else 0}")
                return points
        
        # 如果腐蚀后找不到点，直接从原始proposal中采样
        # print(f"Proposal {proposal_idx}: Using original proposal, area={original_area}")
        return get_points_from_mask(binary_proposal)

    for b in range(batch_size):
        positive_ids = torch.where(similarity[b] > threshold)[0]
        
        if len(positive_ids) == 0:
            positive_ids = torch.argmax(similarity[b]).unsqueeze(0)
            
        selected_proposals = proposals[b, positive_ids]
        
        for prop_idx in range(len(positive_ids)):
            proposal = selected_proposals[prop_idx]
            
            # 调整腐蚀次数计算
            area = torch.sum(proposal > 0.5)
            # 对于64*64的零散mask，使用更保守的腐蚀次数
            # 每500个像素点腐蚀1次，最多腐蚀4次
            initial_erode_times = min(max(1, int(area // 500)), 4)
            
            points = erode_and_sample(proposal, initial_erode_times, prop_idx)
            batch_points[b].extend(points)
        
        merged_proposal = torch.any(selected_proposals > 0.5, dim=0).float()
        final_proposals[b] = merged_proposal
    return combined_mask.float(), batch_points,topk_proposals







def find_proposals_text(feat1, feat2, proposals, threshold=0.35):
    # feat1: b num c, feat2: b c, proposals: b num h w (h=w=64)
    normed_f1 = F.normalize(feat1, p=2, dim=-1)
    normed_f2 = F.normalize(feat2, p=2, dim=-1)
    similarity = torch.einsum('b n c, b c -> b n', normed_f1, normed_f2)

    batch_size = similarity.shape[0]
    h, w = proposals.shape[-2:]  # 64, 64
    final_proposals = torch.zeros((batch_size, h, w), device=proposals.device)
    batch_points = [[] for _ in range(batch_size)]
    
    # 使用3*3的腐蚀核
    kernel = torch.ones(3, 3, device=proposals.device)

    def get_points_from_mask(mask, num_points=2):
        y_coords, x_coords = torch.where(mask)
        if len(y_coords) == 0:
            return []
        
        num_points = min(num_points, len(y_coords))
        indices = torch.randperm(len(y_coords))[:num_points]
        return [(y_coords[idx].item(), x_coords[idx].item()) for idx in indices]

    def erode_and_sample(proposal, initial_erode_times, proposal_idx):
        binary_proposal = proposal > 0.5
        original_area = torch.sum(binary_proposal)
        
        for erode_times in range(initial_erode_times, -1, -1):
            eroded = binary_proposal.clone()
            
            if erode_times > 0:
                for step in range(erode_times):
                    prev_area = torch.sum(eroded)
                    eroded = torch.nn.functional.conv2d(
                        eroded.float().unsqueeze(0).unsqueeze(0),
                        kernel.unsqueeze(0).unsqueeze(0),
                        padding=1
                    ).squeeze() == 9
                    
                    current_area = torch.sum(eroded)
                    # 如果单次腐蚀后面积减少太多（比如减少超过50%），提前停止腐蚀
                    if current_area < prev_area * 0.5:
                        break
            
            points = get_points_from_mask(eroded)
            if points:
                print(f"Proposal {proposal_idx}: Original area={original_area}, "
                      f"Final area={torch.sum(eroded)}, Erode times={step if erode_times > 0 else 0}")
                return points
        
        # 如果腐蚀后找不到点，直接从原始proposal中采样
        print(f"Proposal {proposal_idx}: Using original proposal, area={original_area}")
        return get_points_from_mask(binary_proposal)

    for b in range(batch_size):
        positive_ids = torch.where(similarity[b] > threshold)[0]
        
        if len(positive_ids) == 0:
            positive_ids = torch.argmax(similarity[b]).unsqueeze(0)
            
        selected_proposals = proposals[b, positive_ids]
        
        for prop_idx in range(len(positive_ids)):
            proposal = selected_proposals[prop_idx]
            
            # 调整腐蚀次数计算
            area = torch.sum(proposal > 0.5)
            # 对于64*64的零散mask，使用更保守的腐蚀次数
            # 每500个像素点腐蚀1次，最多腐蚀4次
            initial_erode_times = min(max(1, int(area // 500)), 4)
            
            points = erode_and_sample(proposal, initial_erode_times, prop_idx)
            batch_points[b].extend(points)
        
        merged_proposal = torch.any(selected_proposals > 0.5, dim=0).float()
        final_proposals[b] = merged_proposal
        visualize_proposals_with_points(final_proposals, batch_points, save_dir='mine/ignore/text/proposals_with_points')

    return final_proposals, batch_points









def visualize_proposals_with_points(final_proposals, batch_points, save_dir=None):
    """
    可视化每个batch的mask和采样点
    
    Args:
        final_proposals: torch.Tensor of shape (B, H, W)
        batch_points: list of lists, 每个子列表包含(y, x)坐标元组
        save_dir: 如果提供，将图片保存到指定目录
    """
    batch_size = final_proposals.shape[0]
    
    # 将tensor转移到CPU并转换为numpy数组
    if torch.is_tensor(final_proposals):
        final_proposals = final_proposals.cpu().numpy()
    
    # 创建图像网格
    n_cols = min(batch_size, 4)  # 每行最多4张图
    n_rows = (batch_size + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    # 设置颜色映射
    colors = ['r', 'g', 'b', 'y', 'c', 'm']  # 不同点使用不同颜色
    
    for idx in range(batch_size):
        ax = axes[idx]
        
        # 显示mask
        ax.imshow(final_proposals[idx], cmap='gray')
        
        # 在mask上标注点
        points = batch_points[idx]
        for i, (y, x) in enumerate(points):
            color = colors[i % len(colors)]
            ax.scatter(x, y, c=color, s=100, marker='*')
            # 在点旁边添加编号
            ax.text(x+2, y+2, str(i+1), color=color, fontsize=12)
            
        ax.set_title(f'Batch {idx}')
        ax.axis('on')  # 显示坐标轴
        
    # 隐藏多余的子图
    for idx in range(batch_size, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # 如果提供了保存路径，保存图像
    if save_dir is not None:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        ymdhs = time.strftime("%Y%m%d%H%M%S", time.localtime())
        save_path= os.path.join(save_dir, f'proposals_with_points_{ymdhs}.png')
        plt.savefig(save_path)
        print(f"Saved to {save_path}")
        plt.close()
    else:
        plt.show()





# def visualize_proposals_with_points_batch(final_proposals, batch_points, batch, save_dir=None):
#     """
#     可视化每个batch的mask和采样点
    
#     Args:
#         final_proposals: torch.Tensor of shape (B, H, W)
#         batch_points: list of lists, 每个子列表包含(y, x)坐标元组
#         save_dir: 如果提供，将图片保存到指定目录
#     """

#     query_gt_mask = batch['query_mask']
#     query_gt_mask = torch.nn.functional.interpolate(query_gt_mask.unsqueeze(1), (64, 64), mode='nearest').squeeze(1)
#     if torch.is_tensor(query_gt_mask):
#         query_gt_mask = query_gt_mask.cpu().numpy()

#     batch_size = final_proposals.shape[0]
    
#     # 将tensor转移到CPU并转换为numpy数组
#     if torch.is_tensor(final_proposals):
#         final_proposals = final_proposals.cpu().numpy()
    
#     # 创建图像网格
#     n_cols = min(batch_size, 5)  # 每行最多5张图，因为每个batch要显示2张
#     n_rows = (batch_size + n_cols - 1) // n_cols * 2  # 每个batch要2行
#     fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
#     if n_rows == 1 and n_cols == 1:
#         axes = np.array([axes])
#     axes = axes.reshape(n_rows, n_cols)
    
#     # 设置颜色映射
#     colors = ['r', 'g', 'b', 'y', 'c', 'm']  # 不同点使用不同颜色
    
#     for idx in range(batch_size):
#         row = (idx // n_cols) * 2
#         col = idx % n_cols
        
#         # 显示proposal mask
#         ax = axes[row, col]
#         ax.imshow(final_proposals[idx], cmap='gray')
        
#         # 在mask上标注点
#         points = batch_points[idx]
#         for i, (y, x) in enumerate(points):
#             color = colors[i % len(colors)]
#             ax.scatter(x, y, c=color, s=100, marker='*')
#             # 在点旁边添加编号
#             ax.text(x+2, y+2, str(i+1), color=color, fontsize=12)
            
#         ax.set_title(f'Proposal {idx}')
#         ax.axis('on')  # 显示坐标轴

#         # 显示ground truth mask
#         ax = axes[row+1, col]
#         ax.imshow(query_gt_mask[idx], cmap='gray')
#         ax.set_title(f'GT {idx}')
#         ax.axis('on')
        
#     # 隐藏多余的子图
#     for row in range(n_rows):
#         for col in range(batch_size % n_cols if row == n_rows-1 else n_cols, n_cols):
#             axes[row, col].axis('off')
    
#     plt.tight_layout()
    
#     # 如果提供了保存路径，保存图像
#     if save_dir is not None:
#         if not os.path.exists(save_dir):
#             os.makedirs(save_dir)
#         ymdhs = time.strftime("%Y%m%d%H%M%S", time.localtime())
#         save_path= os.path.join(save_dir, f'proposals_with_points_{ymdhs}.png')
#         plt.savefig(save_path)
#         print(f"Saved to {save_path}")
#         plt.close()
#     else:
#         plt.show()


def visualize_proposals_with_points_batch(final_proposals, batch_points, batch, save_dir=None):
    """
    可视化每个batch的mask、采样点和原始图像
    
    Args:
        final_proposals: torch.Tensor of shape (B, H, W)
        batch_points: list of lists, 每个子列表包含(y, x)坐标元组
        batch: 包含query_mask和query_path的字典
        save_dir: 如果提供，将图片保存到指定目录
    """
    
    query_gt_mask = batch['query_mask']
    query_gt_mask = torch.nn.functional.interpolate(query_gt_mask.unsqueeze(1), (64, 64), mode='nearest').squeeze(1)
    if torch.is_tensor(query_gt_mask):
        query_gt_mask = query_gt_mask.cpu().numpy()
        
    # 读取并处理原始图像
    imgs = [cv2.imread(img_path) for img_path in batch['query_path']]
    imgs = [cv2.resize(img, (64, 64), interpolation=cv2.INTER_NEAREST) for img in imgs]
    imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2RGB) for img in imgs]  # 转换为RGB格式
    
    batch_size = final_proposals.shape[0]
    
    # 将tensor转移到CPU并转换为numpy数组
    if torch.is_tensor(final_proposals):
        final_proposals = final_proposals.cpu().numpy()
    
    # 创建图像网格，现在每个batch需要3行
    n_cols = min(batch_size, 5)  # 每行最多5张图
    n_rows = (batch_size + n_cols - 1) // n_cols * 3  # 每个batch要3行
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([axes])
    axes = axes.reshape(n_rows, n_cols)
    
    # 设置颜色映射
    colors = ['r', 'g', 'b', 'y', 'c', 'm']  # 不同点使用不同颜色
    
    for idx in range(batch_size):
        row = (idx // n_cols) * 3  # 现在是3的倍数
        col = idx % n_cols
        
        # 显示proposal mask
        ax = axes[row, col]
        ax.imshow(final_proposals[idx], cmap='gray')
        
        # 在mask上标注点
        points = batch_points[idx]
        for i, (y, x) in enumerate(points):
            color = colors[i % len(colors)]
            ax.scatter(x, y, c=color, s=100, marker='*')
            # 在点旁边添加编号
            ax.text(x+2, y+2, str(i+1), color=color, fontsize=12)
            
        ax.set_title(f'Proposal {idx}')
        ax.axis('on')

        # 显示ground truth mask
        ax = axes[row+1, col]
        ax.imshow(query_gt_mask[idx], cmap='gray')
        ax.set_title(f'GT {idx}')
        ax.axis('on')
        
        # 显示原始图像
        ax = axes[row+2, col]
        ax.imshow(imgs[idx])
        ax.set_title(f'Image {idx}')
        ax.axis('on')
        
    # 隐藏多余的子图
    for row in range(n_rows):
        for col in range(batch_size % n_cols if row == n_rows-1 else n_cols, n_cols):
            axes[row, col].axis('off')
    
    plt.tight_layout()
    
    # 如果提供了保存路径，保存图像
    if save_dir is not None:
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)
        ymdhs = time.strftime("%Y%m%d%H%M%S", time.localtime())
        save_path = os.path.join(save_dir, f'proposals_with_points_{ymdhs}.png')
        plt.savefig(save_path)
        print(f"Saved to {save_path}")
        plt.close()
    else:
        plt.show()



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
    
    
class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, 
                      dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        size = x.shape[-2:]  # 获取输入特征图的高和宽
        x = super().forward(x)  # 执行池化和卷积操作
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, atrous_rates=[6, 12, 18, 24, 32], out_channels=256):
        super().__init__()
        
        modules = []
        # 1x1 卷积分支
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))

        # 多个空洞卷积分支
        rates = tuple(atrous_rates)
        for rate in rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        # 全局池化分支
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)

        # 最后的1x1卷积，用于融合特征
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = []
        for conv in self.convs:
            res.append(conv(x))
        res = torch.cat(res, dim=1)
        return self.project(res)

# 测试代码
if __name__ == '__main__':
    # 创建一个测试输入
    x = torch.randn(2, 2048, 32, 32)  # [B, C, H, W]
    
    # 创建ASPP模块
    aspp = ASPP(in_channels=2048)
    
    # 前向传播
    output = aspp(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")