import torch
import torch.nn as nn
import torch.nn.functional as F
import einops




class MemoryLayer(nn.Module):
    def __init__(self,num_memory_slots, embed_dim):
        super().__init__()

        self.register_buffer('mean', torch.randn(num_memory_slots, embed_dim))
        self.register_buffer('variance', torch.ones(num_memory_slots, embed_dim))
    
    def forward(self, x, is_training=True):
        # if is_training:
        #     self.update_memory(x)
        #     x= self.source_enhance(x)
        # else:
        #     x = self.target_enhance(x)
        # return x

        if is_training:
            self.update_memory(x)
        x = self.target_enhance(x)
        return x


    def update_memory(self,x):
        # x: B C H W
        mean = x.mean(dim=(2,3)) # B C
        variance = x.var(dim=(2,3)) # B C
        

        sim_mean_meta = torch.nn.functional.cosine_similarity(mean[:, None, :], self.mean[None, :, :], dim=-1)
        sim_mean_meta = sim_mean_meta /sim_mean_meta.sum(dim=0, keepdim=True)

        sim_variance_meta = torch.nn.functional.cosine_similarity(variance[:, None, :], self.variance[None, :, :], dim=-1)
        sim_variance_meta = sim_variance_meta /sim_variance_meta.sum(dim=0, keepdim=True)
        _lambda = 0.99

        ## update memory bank
        self.mean = _lambda * self.mean + (1 - _lambda) *sim_mean_meta.T @ mean
        self.variance = _lambda * self.variance + (1 - _lambda) *sim_variance_meta.T @ variance

    # def source_enhance(self,x):
    #     ## update 
    #     x_mean = x.mean(dim=(2,3))
    #     x_variance = x.var(dim=(2,3))
    #     x_norm = (x - x_mean[:,:, None, None]) / (x_variance[:,:, None, None] + 1e-5)

    #     _alpha = 0.1
    #     sim_mean_meta = torch.nn.functional.cosine_similarity(x_mean[:, None, :], self.mean[None, :, :], dim=-1)
    #     lowest_meta_mean_id = torch.argmin(sim_mean_meta, dim=-1)
    #     mix_mean = _alpha * x_mean + (1 - _alpha) * self.mean[lowest_meta_mean_id]

    #     sim_variance_meta = torch.nn.functional.cosine_similarity(x_variance[:, None, :], self.variance[None, :, :], dim=-1)
    #     lowest_meta_variance_id = torch.argmin(sim_variance_meta, dim=-1)
    #     mix_variance = _alpha * x_variance + (1 - _alpha) * self.variance[lowest_meta_variance_id]

    #     x = x_norm * mix_variance[:,:, None, None] + mix_mean[:,:, None, None]

    #     return x
    
    def target_enhance(self,x):
        x_mean = x.mean(dim=(2,3))
        x_variance = x.var(dim=(2,3))
        x_norm = (x - x_mean[:,:, None, None]) / (x_variance[:,:, None, None] + 1e-5)

        _alpha = 0.99
        sim_mean_meta = torch.nn.functional.cosine_similarity(x_mean[:, None, :], self.mean[None, :, :], dim=-1)
        highest_meta_mean_id = torch.argmax(sim_mean_meta, dim=-1)
        mix_mean = _alpha * x_mean + (1 - _alpha) * self.mean[highest_meta_mean_id]

        sim_variance_meta = torch.nn.functional.cosine_similarity(x_variance[:, None, :], self.variance[None, :, :], dim=-1)
        highest_meta_variance_id = torch.argmax(sim_variance_meta, dim=-1)
        mix_variance = _alpha * x_variance + (1 - _alpha) * self.variance[highest_meta_variance_id]

        x = x_norm * mix_variance[:,:,None, None] + mix_mean[:,:, None, None]

        return x





class SpatialNorm(nn.Module):
    """
    Spatially conditioned normalization as defined in https://arxiv.org/abs/2209.09002
    """

    def __init__(
        self,
        x_channel,
        c_channel,
    ):
        super().__init__()
        block_num = 16

        ## norm x with c
        self.norm_layer_x = nn.GroupNorm(num_channels=x_channel, num_groups=32, eps=1e-6, affine=True)
        self.conv_y_x = nn.Sequential(
            nn.Conv2d(c_channel, c_channel//block_num, 3, 1, 1, groups=c_channel//block_num),
            nn.SiLU(),nn.Conv2d(c_channel//block_num, x_channel, 1)
            )
        self.conv_b_x = nn.Sequential(
            nn.Conv2d(c_channel, c_channel//block_num, 3, 1, 1, groups=c_channel//block_num),
            nn.SiLU(),nn.Conv2d(c_channel//block_num, x_channel, 1)
            )
    
        ## norm c with x
        self.norm_layer_c = nn.GroupNorm(num_channels=c_channel, num_groups=32, eps=1e-6, affine=True)
        self.conv_y_c = nn.Sequential(
            nn.Conv2d(x_channel, x_channel//block_num, 3, 1, 1, groups=x_channel//block_num),
            nn.SiLU(),nn.Conv2d(x_channel//block_num, c_channel, 1)
            )
        self.conv_b_c = nn.Sequential(
            nn.Conv2d(x_channel, x_channel//block_num, 3, 1, 1, groups=x_channel//block_num),
            nn.SiLU(),nn.Conv2d(x_channel//block_num, c_channel, 1)
            )

        self.x_weight = nn.Parameter(torch.zeros(x_channel))
        self.c_weight = nn.Parameter(torch.zeros(c_channel))

        self.memory_layer = MemoryLayer(num_memory_slots=8, embed_dim=x_channel)
        self.x_weight_memory = nn.Parameter(torch.zeros(x_channel))
        self.c_weight_memory = nn.Parameter(torch.zeros(c_channel))


    def forward(self, x, c, is_training=False):

        original_x = x
        original_c = c

        b,shot_x, ch, h, w = x.shape
        shot_c = c.shape[1]
        shot = max(shot_x, shot_c)

        x = einops.rearrange(x, 'b k ch h w -> (b k) ch h w')
        c = einops.rearrange(c, 'b k ch h w -> (b k) ch h w')

        x = x + self.memory_layer(x, is_training=is_training)*self.x_weight_memory.view(1, -1, 1, 1)
        c = c + self.memory_layer(c, is_training=is_training)*self.c_weight_memory.view(1, -1, 1, 1)

        x = einops.rearrange(x, '(b k) ch h w -> b k ch h w', b=b)
        c = einops.rearrange(c, '(b k) ch h w -> b k ch h w', b=b)  

        x= x.repeat(1, shot//shot_x, 1, 1, 1)
        c = c.repeat(1, shot//shot_c, 1, 1, 1)
        x = einops.rearrange(x, 'b k ch h w -> (b k) ch h w')
        c = einops.rearrange(c, 'b k ch h w -> (b k) ch h w')

        norm_x = self.norm_layer_x(x)
        norm_x = norm_x * self.conv_y_x(c) + self.conv_b_x(c)
        norm_x  = einops.rearrange(norm_x, '(b k) ch h w -> b k ch h w', b=b)
        norm_x  = torch.mean(norm_x, dim=1, keepdim=True)
        norm_x= self.x_weight.view(1,1, -1, 1, 1) * norm_x

        norm_c = self.norm_layer_c(c)
        norm_c = norm_c * self.conv_y_c(x) + self.conv_b_c(x)
        norm_c  = einops.rearrange(norm_c, '(b k) ch h w -> b k ch h w', b=b)
        norm_c  = torch.mean(norm_c, dim=1, keepdim=True)

        # return torch.relu(norm_x), torch.relu(norm_c)
        return torch.relu(original_x+norm_x), torch.relu(original_c+norm_c)


# class SwishGLU_amp(nn.Module):
#     def __init__(self, in_channel, out_channel):
#         super(SwishGLU_amp, self).__init__()
#         block_num = 16
#         # self.conv_x = nn.Conv2d(in_channel, out_channel, 3, 1, 1)
#         # self.conv_c = nn.Conv2d(in_channel, out_channel, 3, 1, 1)
#         self.conv_x = nn.Sequential(
#             nn.Conv2d(in_channel, in_channel//block_num, 3, 1, 1, groups=in_channel//block_num),
#             nn.SiLU(),
#             nn.Conv2d(in_channel//block_num, out_channel, 1)
#         )
#         self.conv_c = nn.Sequential(
#             nn.Conv2d(in_channel, in_channel//block_num, 3, 1, 1, groups=in_channel//block_num),
#             nn.SiLU(),
#             nn.Conv2d(in_channel//block_num, out_channel, 1)
#         )
#         self.x_weight = nn.Parameter(torch.zeros(out_channel))
#         self.c_weight = nn.Parameter(torch.zeros(out_channel))

#     def swish(self, x):
#         return x * torch.sigmoid(x)

#     def forward(self, x, c): # x 是query, c 是support
#         original_x = x
#         original_c = c

 
#         b,shot_x, ch, h, w = x.shape
#         shot_c = c.shape[1]
#         shot = max(shot_x, shot_c)
#         x= x.repeat(1, shot//shot_x, 1, 1, 1)
#         c = c.repeat(1, shot//shot_c, 1, 1, 1)
#         x = einops.rearrange(x, 'b k ch h w -> (b k) ch h w')
#         c = einops.rearrange(c, 'b k ch h w -> (b k) ch h w')


#         x = self.conv_x(x)
#         c = self.conv_c(c)
#         _x = self.swish(x) * torch.sigmoid(c)
#         _c = self.swish(c) * torch.sigmoid(x)
#         _x = einops.rearrange(_x, '(b k) ch h w -> b k ch h w', b=b)
#         _x  = torch.mean(_x, dim=1, keepdim=True)
#         _c = einops.rearrange(_c, '(b k) ch h w -> b k ch h w', b=b)

#         _x= self.x_weight.view(1,1, -1, 1, 1) * _x
#         _c= self.c_weight.view(1,1, -1, 1, 1) * _c

#         return torch.relu(original_x+_x), torch.relu(original_c+_c)



# class SwishGLU_phase(nn.Module):
#     def __init__(self, in_channel, out_channel):
#         super(SwishGLU_phase, self).__init__()
#         block_num = 16
#         # self.conv_x = nn.Conv2d(in_channel, out_channel, 3, 1, 1)
#         # self.conv_c = nn.Conv2d(in_channel, out_channel, 3, 1, 1)
#         # 方法1: 使用深度可分离卷积 (参数减少最多)
#         self.conv_x = nn.Sequential(
#             nn.Conv2d(in_channel, in_channel//block_num, 3, 1, 1, groups=in_channel//block_num),
#             nn.SiLU(),
#             nn.Conv2d(in_channel//block_num, out_channel, 1)
#         )
#         self.conv_c = nn.Sequential(
#             nn.Conv2d(in_channel, in_channel//block_num, 3, 1, 1, groups=in_channel//block_num),
#             nn.SiLU(),
#             nn.Conv2d(in_channel//block_num, out_channel, 1)
#         )

#         # 方法2: 增加分组数 (如果想要更简单的实现)
#         # self.conv_x = nn.Conv2d(in_channel, out_channel, 3, 1, 1, groups=32)
#         # self.conv_c = nn.Conv2d(in_channel, out_channel, 3, 1, 1, groups=32)
#         self.x_weight = nn.Parameter(torch.zeros(out_channel))
#         self.c_weight = nn.Parameter(torch.zeros(out_channel))

#     def swish(self, x):
#         return x * torch.sigmoid(x)

#     def forward(self, x, c): # x 是query, c 是support
#         original_x = x
#         original_c = c

 
#         b,shot_x, ch, h, w = x.shape
#         shot_c = c.shape[1]
#         shot = max(shot_x, shot_c)
#         x= x.repeat(1, shot//shot_x, 1, 1, 1)
#         c = c.repeat(1, shot//shot_c, 1, 1, 1)
#         x = einops.rearrange(x, 'b k ch h w -> (b k) ch h w')
#         c = einops.rearrange(c, 'b k ch h w -> (b k) ch h w')


#         x = self.conv_x(x)
#         c = self.conv_c(c)
#         _x = self.swish(x) * torch.sigmoid(c)
#         _c = self.swish(c) * torch.sigmoid(x)
#         _x = einops.rearrange(_x, '(b k) ch h w -> b k ch h w', b=b)
#         _x  = torch.mean(_x, dim=1, keepdim=True)
#         _c = einops.rearrange(_c, '(b k) ch h w -> b k ch h w', b=b)

#         _x= self.x_weight.view(1,1, -1, 1, 1) * _x
#         _c= self.c_weight.view(1,1, -1, 1, 1) * _c

#         return torch.tanh(original_x+_x)*torch.pi,  torch.tanh(original_c+_c)*torch.pi


class FreqFusion(nn.Module):
    # 输入是两个list：分别是support_list 和query_list的特征，support是k-shot的，query只有一个
    # support_list: List[torch.Tensor]  长度为 l_layer   每一个tensor的shape是: [batch_size, k_shot, 768, 64, 64]
    # query_list: List[torch.Tensor]    长度为 l_layer   每一个tensor的shape是 [batch_size, 1,  768, 64, 64]， 
    
    # 这个FreqFusion类的作用是计算support和query的特征在频域中的幅值和相位（FFT）.然后使用SwishGLU_c的方式对support和query的特征进行融合，分别以对方作为条件，最后返回融合后的特征(Ifft), 对于support_list中的每个tensor，使用query_list中的每个tensor作为条件，进行融合，最后返回融合后的特征(Ifft). 对于query_list中的每个tensor，使用support_list中的每个tensor作为条件，进行融合，最后返回融合后的特征(Ifft).
    def __init__(self, l_layer=4,channel=1):
        super(FreqFusion, self).__init__()

        # 有多少个l_layer, 就有多少个SwishGLU_c
        self.l_layer = l_layer
        

        # self.swish_glu_amp_list = nn.ModuleList([SwishGLU_amp(channel, channel) for _ in range(l_layer)])
        # self.swish_glu_amp_list = nn.ModuleList([SpatialNorm(channel, channel) for _ in range(l_layer)])
        self.interaction_amp_list = nn.ModuleList([SpatialNorm(channel, channel) for _ in range(l_layer)])


        # self.swish_glu_phase_list = nn.ModuleList([SwishGLU_phase(channel, channel) for _ in range(l_layer)])
        


    def forward(self, support_list, query_list, is_training=False):

        # support_list: List[torch.Tensor]  长度为 l_layer   每一个tensor的shape是: [batch_size, k_shot, 768, 64, 64]
        # query_list: List[torch.Tensor]    长度为 l_layer   每一个tensor的shape是 [batch_size, 1,  768, 64, 64]，

        # 计算support_list和query_list的特征在频域中的幅值和相位（FFT）.
        support_list_fft = [torch.fft.fftshift(torch.fft.fftn(_tensor.contiguous(), dim=(-2, -1))) for _tensor in support_list]
        query_list_fft = [torch.fft.fftshift(torch.fft.fftn(_tensor.contiguous(), dim=(-2, -1))) for _tensor in query_list]

        support_list_amp = [torch.abs(_tensor) for _tensor in support_list_fft]
        query_list_amp = [torch.abs(_tensor) for _tensor in query_list_fft]
        support_list_phase = [torch.angle(_tensor) for _tensor in support_list_fft]
        query_list_phase = [torch.angle(_tensor) for _tensor in query_list_fft]


        # 对于support 的 amp 和 phase 分别使用query_list的amp和phase作为条件，进行融合，最后返回融合后的特征(Ifft).
        # amp_fusion = [self.swish_glu_amp_list[_i](query_list_amp[_i],support_list_amp[_i]) for _i in range(self.l_layer)]
        # phase_fusion = [self.swish_glu_phase_list[_i](query_list_phase[_i],support_list_phase[_i]) for _i in range(self.l_layer)]

        amp_fusion = [self.interaction_amp_list[_i](query_list_amp[_i],support_list_amp[_i], is_training=is_training) for _i in range(self.l_layer)]

        # for item in amp_fusion:
        #     query_amp, support_amp = item
        #     print(query_amp.shape,query_amp.min(),query_amp.max())
        #     print(support_amp.shape,support_amp.min(),support_amp.max())
        # # exit()
        # print('phase')
        # for item in phase_fusion:
        #     query_phase, support_phase = item
        #     print(query_phase.shape,query_phase.min(),query_phase.max())
        #     print(support_phase.shape,support_phase.min(),support_phase.max())
        # exit()

        support_list_amp, query_list_amp = [item[1] for item in amp_fusion], [item[0] for item in amp_fusion]
        # support_list_phase, query_list_phase = [item[1] for item in phase_fusion], [item[0] for item in phase_fusion]

        query_fren_list = [torch.polar(query_list_amp[i], query_list_phase[i]) for i in range(self.l_layer)]
        query_list = [torch.fft.ifft2(torch.fft.ifftshift(query_fren_list[i])).real for i in range(self.l_layer)]


        support_fren_list = [torch.polar(support_list_amp[i], support_list_phase[i]) for i in range(self.l_layer)]
        support_list = [torch.fft.ifft2(torch.fft.ifftshift(support_fren_list[i])).real for i in range(self.l_layer)]

        return support_list, query_list



class FreqFusion_v2(nn.Module):
    # 输入是两个list：分别是support_list 和query_list的特征，support是k-shot的，query只有一个
    # support_list: List[torch.Tensor]  长度为 l_layer   每一个tensor的shape是: [batch_size, k_shot, 768, 64, 64]
    # query_list: List[torch.Tensor]    长度为 l_layer   每一个tensor的shape是 [batch_size, 1,  768, 64, 64]， 
    
    # 这个FreqFusion类的作用是计算support和query的特征在频域中的幅值和相位（FFT）.然后使用SwishGLU_c的方式对support和query的特征进行融合，分别以对方作为条件，最后返回融合后的特征(Ifft), 对于support_list中的每个tensor，使用query_list中的每个tensor作为条件，进行融合，最后返回融合后的特征(Ifft). 对于query_list中的每个tensor，使用support_list中的每个tensor作为条件，进行融合，最后返回融合后的特征(Ifft).
    def __init__(self, l_layer=4,channel=1):
        super(FreqFusion_v2, self).__init__()

        # 有多少个l_layer, 就有多少个SwishGLU_c
        self.l_layer = l_layer
        

        # self.swish_glu_amp_list = nn.ModuleList([SwishGLU_amp(channel, channel) for _ in range(l_layer)])
        # self.swish_glu_amp_list = nn.ModuleList([SpatialNorm(channel, channel) for _ in range(l_layer)])
        self.interaction_amp_list = nn.ModuleList([SpatialNorm(channel, channel) for _ in range(l_layer)])

        # self.swish_glu_phase_list = nn.ModuleList([SwishGLU_phase(channel, channel) for _ in range(l_layer)])
        


    def forward(self, support_list, query_list, is_training=False):

        # support_list: List[torch.Tensor]  长度为 l_layer   每一个tensor的shape是: [batch_size, k_shot, 768, 64, 64]
        # query_list: List[torch.Tensor]    长度为 l_layer   每一个tensor的shape是 [batch_size, 1,  768, 64, 64]，

        # 计算support_list和query_list的特征在频域中的幅值和相位（FFT）.
        support_list_fft = [torch.fft.fftshift(torch.fft.fftn(_tensor.contiguous(), dim=(-2, -1))) for _tensor in support_list]
        query_list_fft = [torch.fft.fftshift(torch.fft.fftn(_tensor.contiguous(), dim=(-2, -1))) for _tensor in query_list]

        support_list_amp = [torch.abs(_tensor) for _tensor in support_list_fft]
        query_list_amp = [torch.abs(_tensor) for _tensor in query_list_fft]
        support_list_phase = [torch.angle(_tensor) for _tensor in support_list_fft]
        query_list_phase = [torch.angle(_tensor) for _tensor in query_list_fft]


        # 对于support 的 amp 和 phase 分别使用query_list的amp和phase作为条件，进行融合，最后返回融合后的特征(Ifft).
        # amp_fusion = [self.swish_glu_amp_list[_i](query_list_amp[_i],support_list_amp[_i]) for _i in range(self.l_layer)]
        # phase_fusion = [self.swish_glu_phase_list[_i](query_list_phase[_i],support_list_phase[_i]) for _i in range(self.l_layer)]

        amp_fusion = [self.interaction_amp_list[_i](query_list_amp[_i],support_list_amp[_i], is_training=is_training) for _i in range(self.l_layer)]

        # for item in amp_fusion:
        #     query_amp, support_amp = item
        #     print(query_amp.shape,query_amp.min(),query_amp.max())
        #     print(support_amp.shape,support_amp.min(),support_amp.max())
        # # exit()
        # print('phase')
        # for item in phase_fusion:
        #     query_phase, support_phase = item
        #     print(query_phase.shape,query_phase.min(),query_phase.max())
        #     print(support_phase.shape,support_phase.min(),support_phase.max())
        # exit()

        support_list_amp, query_list_amp = [item[1] for item in amp_fusion], [item[0] for item in amp_fusion]
        # support_list_phase, query_list_phase = [item[1] for item in phase_fusion], [item[0] for item in phase_fusion]

        query_fren_list = [torch.polar(query_list_amp[i], query_list_phase[i]) for i in range(self.l_layer)]
        query_list = [torch.fft.ifft2(torch.fft.ifftshift(query_fren_list[i])).real for i in range(self.l_layer)]


        # support_fren_list = [torch.polar(support_list_amp[i], support_list_phase[i]) for i in range(self.l_layer)]
        # support_list = [torch.fft.ifft2(torch.fft.ifftshift(support_fren_list[i])).real for i in range(self.l_layer)]

        # return support_list, query_list
        return query_list
    





if __name__ == '__main__':
    _len = 4
    support_list = [torch.randn(2, 5, 768, 64, 64) for _ in range(_len)]
    query_list = [torch.randn(2, 1, 768, 64, 64) for _ in range(_len)]

    for item in support_list:
        print(item.shape,item.min(),item.max())
    for item in query_list:
        print(item.shape,item.min(),item.max())
    print('----------------')
    support_list_fusion, query_list_fusion = FreqFusion(l_layer=4, channel=768)(support_list, query_list)
    for item in support_list_fusion:
        print(item.shape,item.min(),item.max())
    for item in query_list_fusion:
        print(item.shape,item.min(),item.max())


    