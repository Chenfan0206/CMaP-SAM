import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from efficientnet_pytorch import EfficientNet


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



class RefinerSingleStage(nn.Module):
    
    def __init__(self, sam_channel=768, vlm_channel=768, inner_channel=64,stage_idx=0):
        super().__init__()
        self.size = 32 * 2**stage_idx
        self.sam_text_conv = nn.Sequential(
            nn.Conv2d(in_channels=2, out_channels=inner_channel, kernel_size=3, padding=1),
            nn.GroupNorm(num_channels=inner_channel, num_groups=4, eps=1e-6, affine=True), 
            nn.SiLU()
        )
        self.bg_conv = nn.Sequential(
            nn.Conv2d(in_channels=20, out_channels=inner_channel, kernel_size=3, padding=1),
            nn.GroupNorm(num_channels=inner_channel, num_groups=4, eps=1e-6, affine=True), 
            nn.SiLU()
        )
        side_in_channel = {
            0: 112,
            1: 40,
            2: 24,
            3: 16
        }
        self.side_branch = nn.Conv2d(in_channels=side_in_channel[stage_idx], out_channels=inner_channel, kernel_size=3, padding=1)
        self.kshot_increase = nn.Conv2d(in_channels=1, out_channels=inner_channel, kernel_size=3, padding=1)
        self.kshot_prior_fusion = HybridFusion(inner_channel)
        self.feat_reduce = nn.Sequential(
            nn.Conv2d(in_channels=sam_channel+vlm_channel, out_channels=inner_channel, kernel_size=3, padding=1,groups=inner_channel),
            nn.GroupNorm(num_channels=inner_channel, num_groups=4, eps=1e-6, affine=True), 
            nn.Conv2d(in_channels=inner_channel, out_channels=inner_channel, kernel_size=1, padding=0),
            nn.SiLU()
        )
        final_in_channel  = {
            0: inner_channel*5,
            1: inner_channel*6,
            2: inner_channel*6,
            3: inner_channel*7
        }
        self.final_fusion1 = nn.Sequential(
            nn.Conv2d(in_channels=final_in_channel[stage_idx], out_channels=inner_channel, kernel_size=3, padding=1,groups=inner_channel),
            nn.GroupNorm(num_channels=inner_channel, num_groups=4, eps=1e-6, affine=True), 
        )
        self.final_fusion2 = nn.Sequential(
            nn.Conv2d(in_channels=inner_channel+2, out_channels=inner_channel, kernel_size=1, padding=0),
            nn.SiLU())
    
    def check_size(self, x):
        if x is not None:
            if x.shape[-1] != self.size:
                x = F.interpolate(x, size=(self.size, self.size), mode='bilinear', align_corners=False)
        return x

    def forward(self, sam_logit, text_prior,sam_feat, kshot_prior,vlm_feat, edge_feat=None, previous_feat=None,side_feat=None,bg_prior=None):
        b = sam_logit.shape[0]

        sam_logit,text_prior,sam_feat,kshot_prior,vlm_feat,previous_feat,edge_feat,side_feat,bg_prior = map(self.check_size, [sam_logit,text_prior,sam_feat,kshot_prior,vlm_feat,previous_feat,edge_feat,side_feat,bg_prior])

        sam_text = self.sam_text_conv(torch.cat([sam_logit, text_prior], dim=1))
        feat = self.feat_reduce(torch.cat([sam_feat, vlm_feat], dim=1))
        side_feat = self.side_branch(side_feat)
        bg_prior = self.bg_conv(bg_prior)

        kshot_prior = kshot_prior.unsqueeze(2).view(-1, 1, self.size, self.size)
        kshot_prior = einops.rearrange(self.kshot_increase(kshot_prior), '(B k) C H W -> B k C H W', B=b)
        kshot_prior = self.kshot_prior_fusion(kshot_prior)

        feat = [sam_text, kshot_prior, bg_prior,feat, side_feat]
        if previous_feat is not None:
            feat.append(previous_feat)
        if edge_feat is not None:
            feat.append(edge_feat)

        feat = self.final_fusion1(torch.cat(feat, dim=1))
        feat = self.final_fusion2(torch.cat([feat, sam_logit, text_prior], dim=1))

        return feat
        

class Refiner(nn.Module):

    def __init__(self, sam_channel=768, vlm_channel=768,inner_channel=64):
        super().__init__()

        edge_channel = 3
        self.edge_process = nn.Sequential(
            nn.Conv2d(in_channels=edge_channel , out_channels=inner_channel, kernel_size=3, padding=1),
            nn.GroupNorm(num_channels=inner_channel, num_groups=4, eps=1e-6, affine=True), 
            nn.SiLU()
        )
        for i in range(4):
            setattr(self, f'refiner_{i}', RefinerSingleStage(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel,stage_idx=i))
        self.final_conv = nn.Conv2d(in_channels=inner_channel+2, out_channels=1, kernel_size=3, padding=1)
        self.init_weights()

        self.side_branch = EfficientNet.from_pretrained('efficientnet-b0')
        for p in self.side_branch.parameters():
            p.requires_grad = False
        self.side_branch.eval()


    def forward_EB0(self, x): 
        intermediate = []
        with torch.no_grad():
            # Stem
            x = self.side_branch._swish(self.side_branch._bn0(self.side_branch._conv_stem(x))) # 1/2 size
            prev_x = x
            # Blocks
            for idx, block in enumerate(self.side_branch._blocks):
                drop_connect_rate = self.side_branch._global_params.drop_connect_rate
                if drop_connect_rate:
                    drop_connect_rate *= float(idx) / len(self.side_branch._blocks)  # scale drop connect_rate
                x = block(x, drop_connect_rate=drop_connect_rate)
                if prev_x.size(2) > x.size(2):
                    intermediate.append(prev_x)
                elif idx == len(self.side_branch._blocks) - 1:
                    intermediate.append(x)
                prev_x = x
                if len(intermediate)==4:
                    break
            # for item in intermediate:
            #     print(item.shape)
            # exit()
            # torch.Size([2, 16, 256, 256])
            # torch.Size([2, 24, 128, 128])
            # torch.Size([2, 40, 64, 64])
            # torch.Size([2, 112, 32, 32])

            return intermediate


    def forward(self, sam_logit, text_prior,sam_feats, kshot_prior,vlm_feats, edge,x,bg_prior):
        sam_logit = torch.sigmoid(sam_logit)
        previous_feat,edge_feat = None, None
        side_feats = self.forward_EB0(x)
        for i in range(4):
            # if i !=3:
            #     previous_feat = getattr(self, f'refiner_{i}')(sam_logit, text_prior, sam_feats[i], kshot_prior[i], vlm_feats[i], edge_feat, previous_feat)
            # if i == 3:
            #     edge_feat = self.edge_process(edge)
            #     previous_feat = getattr(self, f'refiner_{i}')(sam_logit, text_prior, sam_feats[i], kshot_prior[i], vlm_feats[i], edge_feat, previous_feat)
            if i !=3:
                previous_feat = getattr(self, f'refiner_{i}')(sam_logit, text_prior, sam_feats[3-i], kshot_prior[3-i], vlm_feats[3-i], edge_feat, previous_feat,side_feats[3-i],bg_prior)
            if i == 3:
                edge_feat = self.edge_process(edge)
                previous_feat = getattr(self, f'refiner_{i}')(sam_logit, text_prior, sam_feats[3-i], kshot_prior[3-i], vlm_feats[3-i], edge_feat, previous_feat,side_feats[3-i],bg_prior)
        
        sam_logit = F.interpolate(sam_logit, size=(previous_feat.shape[-2], previous_feat.shape[-1]), mode='bilinear', align_corners=False)
        text_prior = F.interpolate(text_prior, size=(previous_feat.shape[-2], previous_feat.shape[-1]), mode='bilinear', align_corners=False)
        previous_feat = self.final_conv(torch.cat([sam_logit, text_prior, previous_feat], dim=1))
        return previous_feat
    

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.GroupNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)



if __name__ == '__main__':
    batch = 4
    sam_logit = torch.randn(batch, 1, 256, 256)
    text_prior = torch.randn(batch, 1, 32, 32)
    k_shot = 5
    num_layer = 4
    sam_channel = 768
    vlm_channel = 768
    inner_channel = 128
    sam_feats = torch.randn(num_layer, batch, sam_channel, 32, 32)
    kshot_prior = torch.randn(num_layer, batch, k_shot, 32, 32)
    vlm_feats = torch.randn(num_layer, batch, vlm_channel, 32, 32)
    edge = torch.randn(batch, 3, 256, 256)


    # refiner_single = RefinerSingleStage(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel,stage_idx=0)
    # ## print 参数数量
    # num = sum([p.numel() for p in refiner_single.parameters()])
    # print(num)
    # out = refiner_single(sam_logit=sam_logit, text_prior=text_prior, sam_feat=sam_feats[0], kshot_prior=kshot_prior[0], vlm_feat=vlm_feats[0])
    # print(out.shape)

    # refiner_single = RefinerSingleStage(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel,stage_idx=1)
    # num = sum([p.numel() for p in refiner_single.parameters()])
    # print(num)
    # out = refiner_single(sam_logit=sam_logit, text_prior=text_prior, sam_feat=sam_feats[0], kshot_prior=kshot_prior[0], vlm_feat=vlm_feats[0],previous_feat=out)
    # print(out.shape)

    # refiner_single = RefinerSingleStage(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel,stage_idx=2)
    # num = sum([p.numel() for p in refiner_single.parameters()])
    # print(num)
    # out = refiner_single(sam_logit=sam_logit, text_prior=text_prior, sam_feat=sam_feats[0], kshot_prior=kshot_prior[0], vlm_feat=vlm_feats[0],previous_feat=out)
    # print(out.shape)

    # refiner_single = RefinerSingleStage(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel,stage_idx=3)
    # num = sum([p.numel() for p in refiner_single.parameters()])
    # print(num)
    # out = refiner_single(sam_logit=sam_logit, text_prior=text_prior, sam_feat=sam_feats[0], kshot_prior=kshot_prior[0], vlm_feat=vlm_feats[0],previous_feat=out,edge_feat=torch.randn(batch, inner_channel, 32, 32))
    # print(out.shape)
    refiner = Refiner(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel)
    print(sum([p.numel() for p in refiner.parameters()]))
    out = refiner(sam_logit=sam_logit, text_prior=text_prior, sam_feats=sam_feats, kshot_prior=kshot_prior, vlm_feats=vlm_feats, edge=edge)
    print(out.shape)



    