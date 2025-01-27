r""" DFR: A Decompose-Fuse-Reconstruct Framework for Multi-Modal Few-Shot Segmentation
 """
# from functools import reduce
# from operator import add
# import random
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import einops
# import cv2
# import os
# import numpy as np
# from segment_anything import sam_model_registry
# import json
# from typing import Dict, Tuple, List
# from segment_anything.modeling.mask_decoderHQ import MaskDecoderHQ
# # from .freq import FreqFusion, FreqFusion_v2
# # from .contrastive_fusion import ContrastiveFusionModule
# from .contrastive_fusion_3 import ContrastiveFusionModule
# from .refinerv3 import Refiner
# from mmpretrain import get_model
# from .block import modulate, AdaIN, SpatialNorm, similarity_map_to_points,renorm, unnorm,fix_bn, Weighted_GAP, Weighted_GAP_Nway

import sys
sys.path.append("..")

import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
from typing import Dict, Tuple, List
from .dfr_modules.decompose import Decompose
from .dfr_modules.fuse import Fuse
from .dfr_modules.reconstruct import Reconstruct



class DFR(nn.Module):
    def __init__(self, args, vlm_backbone_type, sam_type):
        super(DFR, self).__init__()

        sam_dim = 256
        lb_dim = 768
        dino_dim = 768
        
        self.Decompose = Decompose(sam_type, vlm_backbone_type)
        self.Fuse = Fuse(sam_dim, lb_dim)
        self.Reconstruct = Reconstruct(sam_dim, dino_dim)


        


    def set_train_mode(self):
        self.Decompose.set_train_mode()
        self.Fuse.set_train_mode()
        self.Reconstruct.set_train_mode()

    

    def set_val_mode(self):
        for module in self.children():
            module.eval()
        


    def get_visual_prototype_and_similarity(self, query_feat, support_feats, support_masks):
        _fg = []
        # _bg = []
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
        Aqq, Aqs = self.get_affinit(query_feat_norm, support_feats, fg_support_masks)

        
        fg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), fg_support_masks).squeeze(-1).squeeze(-1)
        fg_support_proto_norm = fg_support_proto / fg_support_proto.norm(dim=2, keepdim=True)
        
        fg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, fg_support_proto_norm)
        _max = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='min')
        fg_sm = (fg_sm - _min) / (_max - _min + 1e-8)
        fg_sm = torch.where(torch.isnan(fg_sm.float()), torch.zeros_like(fg_sm), fg_sm)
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

        _fg.append(fg_sm)
        # _bg.append(bg_sm)
        for i in range(1):
            fg_sm = self.affinity_enhance(Aqq, fg_sm)
            _fg.append(fg_sm)
            # bg_sm = self.affinity_enhance(Aqq, bg_sm)
            # _bg.append(bg_sm)
        
        tmp = self.affinity_enhance_qs(Aqs, fg_support_masks)
        _fg.append(tmp)
        _fg.append(self.affinity_enhance(Aqq, tmp))

        # tmp = self.affinity_enhance_qs(Aqs, bg_support_masks)
        # _bg.append(tmp)
        # _bg.append(self.affinity_enhance(Aqq, tmp))

        # return fg_support_proto, bg_support_proto, fg_sm, bg_sm, Aqq
        # return fg_support_proto, bg_support_proto, fg_sm_qs, bg_sm_qs, Aqq

        # return fg_support_proto, bg_support_proto, torch.cat(_fg,dim=1), torch.cat(_bg,dim=1),Aqq
        return fg_support_proto, torch.cat(_fg,dim=1)
    

        
    @staticmethod
    def postprocess(output_masks: torch.Tensor, ori_img_size: Tuple):
        # rescale the mask size back to original image size
        output_mask_size = (output_masks.size(-2), output_masks.size(-1))
        if output_mask_size != ori_img_size:
            if len(output_masks.shape) == 3:
                output_masks = output_masks.unsqueeze(1)
            # bilinear will produce non-deterministic gradients during training. For exact reproduction, please
            # change the mode from bilinear to nearest
            output_masks = F.interpolate(
                output_masks, ori_img_size, mode="bilinear", align_corners=False,
            )
        return output_masks

    def forward_mask_decoder(self, query_feats, q_sparse_em, q_dense_em, interm_embeddings,hq_token_weight, ori_size=(512,512)):

        ## 将 q_sparse_em, q_dense_em转化为[]的形式， 在batch维度上拆分
        # batch_size = q_sparse_em.shape[0]
        batch_size = query_feats.shape[0]


        # sparse_embeddings_list = q_sparse_em.split(1, dim=0)
        sparse_embeddings_list = q_sparse_em
        dense_embeddings_list = q_dense_em.split(1, dim=0)


        masks_sam, masks_hq = self.sam_model.mask_decoder(
            image_embeddings=query_feats, # 4 256 64 64
            image_pe=[self.sam_model.prompt_encoder.get_dense_pe() for _ in range(batch_size)],
            sparse_prompt_embeddings=sparse_embeddings_list,
            dense_prompt_embeddings=dense_embeddings_list, 
            multimask_output=False,
            interm_embeddings=interm_embeddings, # 4 个 torch.Size([1, 64, 64, 1024])
            hq_token_weight=hq_token_weight, # None
            return_all_hq_masks=  False
        ) # [2 1 256 256] [2 1 256 256]


        # postprocess_masks_hq = [m_hq.clone() for m_hq in masks_hq]
        # for i in range(len(postprocess_masks_hq)):
        #     # postprocess_masks_hq[i]= self.postprocess(output_masks=postprocess_masks_hq[i], ori_img_size=ori_img_size[i])
        #     postprocess_masks_hq[i]= self.postprocess(output_masks=postprocess_masks_hq[i], ori_img_size=ori_size)

        # return postprocess_masks_hq

        return masks_hq



        # low_res_masks, iou_predictions = self.sam_model.mask_decoder(
        #         image_embeddings=query_feats,
        #         image_pe=self.sam_model.prompt_encoder.get_dense_pe(),
        #         sparse_prompt_embeddings=q_sparse_em,
        #         dense_prompt_embeddings=q_dense_em,
        #         multimask_output=False)
        # low_masks = F.interpolate(low_res_masks, size=ori_size, mode='bilinear', align_corners=True)
            

        # binary_mask = torch.where(low_masks > 0, 1, 0)
        # return low_masks, binary_mask

        # return  low_masks

    

    def forward(self, batch, training, benchmark="pascal_all"):
        # print(benchmark)
        bs = batch["query_img"].shape[0]
        img_size = batch["query_img"].shape[-2:]

        with torch.no_grad():
            query_sam_feat_low0, query_sam_feat_last, query_dino, support_sam_feat_last, support_dino, visual_fg_prototype, visual_fg_similarity = self.Decompose(batch)



            
            _sprase, _dense = self.similarity_2_points_2_sparse_dense(fg_mask=visual_fg_similarity, sam_prompt_encoder=self.sam_model.prompt_encoder)

            
            
            
            
            
            
            # print(visual_fg_prototype.shape,  visual_fg_similarity.shape, Aqq.shape)
            # self.visualize_similarity_maps(batch["query_img"], visual_fg_similarity, saved_dir='logs/dfr/20250127-vis', prefix='dino')
            # exit()

            
            
        support_languagebind_feats_each_proposal = self.lb_dim_reduce_vision(batch["support_languagebind_feats_each_proposal"])
        text_embedding = self.lb_dim_reduce_text(batch["text_embedding"])
        voice_embedding = self.lb_dim_reduce_audio(batch["voice_embedding"])
        
        support_sam_bl_fusion_each_proposal = self.sam_bl_fusion(batch["support_sam_feat_each_proposal"], support_languagebind_feats_each_proposal)

        resized_support_masks = F.interpolate(batch["support_masks"], size=support_sam_feats_last.shape[-2:], mode='bilinear', align_corners=False)

        support_mask_feat = Weighted_GAP_Nway(support_sam_feats_last, resized_support_masks).squeeze(-1).squeeze(-1)
        support_mask_feat = einops.rearrange(support_mask_feat, 'b n c -> (b n) c')


        hq_token, sparse_embedding_list, constrastive_loss = self.contrastive_fusion(
                proposals_feats= support_sam_bl_fusion_each_proposal, 
                support_mask_feat = support_mask_feat, 
                positive_indices = batch["support_mask_proposal_correspondence"].squeeze(1),
                padding_mask = batch["support_sam_proposal_is_padding"].squeeze(1),
                training=True)
        
        all_sparse_embedding_list = []
        for i in range(bs):
            tmp = [_sprase[i], sparse_embedding_list[i]]
            all_sparse_embedding_list.append(torch.cat(tmp, dim=1))
            
        sparse_embedding_list = all_sparse_embedding_list
        

        dense_embeddings = self.sn(query_sam_feat_last, hq_token)
        dense_embeddings = self.dense_embedding_fusion(torch.cat([_dense, dense_embeddings], dim=1))
        
        
        interm_embeddings = query_sam_feats_low0
        interm_embeddings = einops.rearrange(interm_embeddings, 'b c h w -> b h w c')

        logits = self.forward_mask_decoder(query_feats=query_sam_feat_last , q_sparse_em=sparse_embedding_list,q_dense_em= dense_embeddings,interm_embeddings=interm_embeddings , ori_size=(512, 512), hq_token_weight = hq_token)# 2 个 [1 1 256 256]


        logits = F.interpolate(torch.cat(logits, dim=0), size=img_size, mode="bilinear", align_corners=False)
        # logits_refine = self.refiner(sam_logit=logits, sam_feats=query_sam_feat_last,dino_feats = query_sam_feat_last, edge=batch["edge"], proposal = batch["query_sam_proposal"].float())



        logits_refine = self.refiner(sam_logit=logits, coarse_prior=visual_fg_similarity,sam_feats=query_sam_feat_last,dino_feats = query_dino, edge=batch["edge"], proposal = batch["query_sam_proposal"].float())   
                                    
        # logits_refine = self.refiner(
        #     sam_logit=logits, 
        #     text_prior=vlm_text_similarity[:,0:1], 
        #     # sam_feats= torch.stack(query_sam_feats_25811, dim=0),
        #     sam_feats= torch.stack(query_sam_feats_1234, dim=0),
        #     kshot_prior=torch.stack(previous_visual_fg_similarity, dim=0),
        #     vlm_feats=torch.stack(query_feat_stages_vlm, dim=0), 
        #     edge=batch["edge"], 
        #     x=renorm(batch["query_img"]),
        #     bg_prior=vlm_text_similarity[:,1:])
        # logits_refine = F.interpolate(logits_refine, img_size, mode="bilinear", align_corners=False)

        # return logits
        # return [logits, logits_refine]
        # return [logits, logits], constrastive_loss
        return [logits, logits_refine], constrastive_loss
    
    
    

    # def refine(self, logits,text_prior, query_feat_stages_vlm,query_sam_feats_25811,kshot_prior,edge,x):
    #     query_feat_stages_vlm = torch.stack(query_feat_stages_vlm, dim=0)
    #     query_sam_feats_25811 = torch.stack(query_sam_feats_25811, dim=0)
    #     kshot_prior = torch.stack(kshot_prior, dim=0)

    #     out = self.refiner(sam_logit=logits, text_prior=text_prior, sam_feats=query_sam_feats_25811, kshot_prior=kshot_prior, vlm_feats=query_feat_stages_vlm, edge=edge, x=x)
    #     return out

        # batch = 4
        # sam_logit = torch.randn(batch, 1, 256, 256)  yes
        # text_prior = torch.randn(batch, 1, 32, 32)   yes
        # k_shot = 5
        # num_layer = 4
        # sam_channel = 768
        # vlm_channel = 768
        # inner_channel = 128
        # sam_feats = torch.randn(num_layer, batch, sam_channel, 32, 32)  yes
        # kshot_prior = torch.randn(num_layer, batch, k_shot, 32, 32)    yes
        # vlm_feats = torch.randn(num_layer, batch, vlm_channel, 32, 32)  yes
        # edge = torch.randn(batch, 3, 256, 256)

        # refiner = Refiner(sam_channel=sam_channel, vlm_channel=vlm_channel, inner_channel=inner_channel)
        # print(sum([p.numel() for p in refiner.parameters()]))
        # out = refiner(sam_logit=sam_logit, text_prior=text_prior, sam_feats=sam_feats, kshot_prior=kshot_prior, vlm_feats=vlm_feats, edge=edge)
        # print(out.shape)



        # print(logits.shape)
        # exit()

        # logits_refine = self.refiner(logits,low_feat) # 4 1 256 256
        # logits_refine = [F.interpolate(logit, size=img_size, mode="bilinear", align_corners=False) for logit in logits_refine]

        # logits =F.interpolate(logits, img_size, mode="bilinear", align_corners=False)

        # tmp = []
        # tmp.append(logits)
        # tmp.extend(logits_refine)

        # return tmp




            
    

        
        ## support的视觉原型
        
        
        ## 分别计算相似谱
        
        
        # self.use_original_imgsize = use_original_imgsize
        # if backbone == 'vgg16':
        #     vgg_models.BatchNorm = BatchNorm
        #     vgg16 = vgg_models.vgg16_bn(pretrained=True)
        #     print(vgg16)
        #     self.layer0, self.layer1, self.layer2, \
        #         self.layer3, self.layer4 = get_vgg16_layer(vgg16)
        # elif backbone == 'resnet50':
        #     resnet = models.resnet50(pretrained=True)
        #     self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu1, resnet.conv2, resnet.bn2, resnet.relu2, resnet.conv3, resnet.bn3, resnet.relu3, resnet.maxpool)
        #     self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        # elif backbone == 'resnet101':
        #     resnet = models.resnet101(pretrained=True)
        #     self.layer0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu1, resnet.conv2, resnet.bn2, resnet.relu2, resnet.conv3, resnet.bn3, resnet.relu3, resnet.maxpool)
        #     self.layer1, self.layer2, self.layer3, self.layer4 = resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4
        # else:
        #     raise Exception('Unavailable backbone: %s' % backbone)
        # self.layer0.eval(), self.layer1.eval(), self.layer2.eval(), self.layer3.eval(), self.layer4.eval()
        # if backbone == 'vgg16':
        #     fea_dim = 512 + 256
        # else:
        #     fea_dim = 1024 + 512 
        # hidden_dim = 256
        # self.downsample_query = nn.Sequential(
        #     nn.Conv2d(fea_dim, hidden_dim, kernel_size=1, padding=0, bias=False),
        #     nn.ReLU(inplace=True),
        #     nn.Dropout2d(p=0.5))
        
        # self.merge_1 = nn.Sequential(
        #     nn.Conv2d(hidden_dim*2+1, hidden_dim, kernel_size=1, padding=0, bias=False),
        #     nn.ReLU(inplace=True),
        # )
        
        # self.num_query = args.num_query

        # self.transformer_decoder = transformer_decoder(args, args.num_query, hidden_dim, hidden_dim*2)



    # def forward(self, condition, query_img, support_img, support_mask, training):

    #     # if training:
    #     #     condition = random.Random().choices(['scribble', 'point', 'box', 'mask'], weights=[0.25,0.25,0.25,0.25], k=1)[0]  
    #     # else:
    #     #     condition = condition

    #     if condition == 'scribble':
    #         support_mask_ori = get_scribble_mask(support_mask,training) # scribble_mask
    #     elif condition == 'point':
    #         support_mask_ori = get_point_mask(support_mask,training) # point_mask
    #     elif condition == 'box':
    #         boxes, support_mask_ori = get_bounding_boxes(support_mask) # box_mask 
    #     elif condition == 'mask':
    #         support_mask_ori = support_mask

    #     with torch.no_grad():
    #         query_feat_0 = self.layer0(query_img)
    #         query_feat_1 = self.layer1(query_feat_0)
    #         query_feat_2 = self.layer2(query_feat_1)
    #         query_feat_3 = self.layer3(query_feat_2)
    #         query_feat_4 = self.layer4(query_feat_3)
    #         if self.backbone_type == 'vgg16':
    #             query_feat_2 = F.interpolate(query_feat_2, size=(query_feat_3.size(2),query_feat_3.size(3)), mode='bilinear', align_corners=True)
    #         query_feat = torch.cat([query_feat_2, query_feat_3], 1) 

    #         supp_feat_0 = self.layer0(support_img)
    #         supp_feat_1 = self.layer1(supp_feat_0)
    #         supp_feat_2 = self.layer2(supp_feat_1)
    #         supp_feat_3 = self.layer3(supp_feat_2)
    #         support_mask = F.interpolate(support_mask_ori.unsqueeze(1).float(), size=(supp_feat_3.size(2), supp_feat_3.size(3)), mode='nearest')
    #         supp_feat_4 = self.layer4(supp_feat_3*support_mask)
    #         if self.backbone_type == 'vgg16':
    #             supp_feat_2 = F.interpolate(supp_feat_2, size=(supp_feat_3.size(2),query_feat_3.size(3)), mode='bilinear', align_corners=True)
    #         supp_feat = torch.cat([supp_feat_2, supp_feat_3], 1)
    #         pseudo_mask = self.get_pseudo_mask(supp_feat_4, query_feat_4, support_mask)
        
    #     query_feat = self.downsample_query(query_feat)
    #     supp_feat = self.downsample_query(supp_feat)
    #     prototype = self.mask_feature(supp_feat, support_mask)
    #     supp_feat_bin = prototype.repeat(1, 1, query_feat.shape[2], query_feat.shape[3])
    #     supp_feat_1 = self.merge_1(torch.cat([supp_feat, supp_feat_bin, support_mask*10], 1))                                                                                    
    #     query_feat_1 = self.merge_1(torch.cat([query_feat, supp_feat_bin, pseudo_mask*10], 1))

    #     protos = self.transformer_decoder(query_feat_1, supp_feat_1, support_mask)
    #     return protos, support_mask_ori




    def mask_feature(self, features, support_mask):
        mask = support_mask
        supp_feat = features * mask
        feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
        area = F.avg_pool2d(mask, (supp_feat.size()[2], supp_feat.size()[3])) * feat_h * feat_w + 0.0005
        supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=supp_feat.shape[-2:]) * feat_h * feat_w / area
        return supp_feat

    def predict_mask_nshot(self, args, batch, sam_model, nshot, input_point=None):

        # Perform multiple prediction given (nshot) number of different support sets
        logit_mask_agg = 0
        protos_set = []
        for s_idx in range(nshot):
            protos_sub, support_mask = self(args.condition, batch['query_img'], batch['support_imgs'][:, s_idx], batch['support_masks'][:, s_idx], False)
            protos_set.append(protos_sub)
        if nshot > 1:
            protos = torch.cat(protos_set, dim=1)
        else:
            protos = protos_sub

        low_masks, pred_mask = sam_model(batch['query_img'], batch['query_name'], protos,input_point)
        logit_mask = low_masks
        if self.use_original_imgsize:
            org_qry_imsize = tuple([batch['org_query_imsize'][1].item(), batch['org_query_imsize'][0].item()])
            logit_mask = F.interpolate(logit_mask, org_qry_imsize, mode='bilinear', align_corners=True)
        pred_mask = torch.sigmoid(logit_mask) >= 0.5

        pred_mask = pred_mask.float()
            
        logit_mask_agg += pred_mask.squeeze(1).clone()
        return logit_mask_agg, support_mask, logit_mask


        

    # def train_mode(self):
    #     self.train()
        # self.apply(fix_bn)
        # self.layer0.eval(), self.layer1.eval(), self.layer2.eval(), self.layer3.eval(), self.layer4.eval()

    def get_pseudo_mask(self, tmp_supp_feat, query_feat_4, mask):
        resize_size = tmp_supp_feat.size(2)
        tmp_mask = F.interpolate(mask, size=(resize_size, resize_size), mode='bilinear', align_corners=True)

        tmp_supp_feat_4 = tmp_supp_feat * tmp_mask
        q = query_feat_4
        s = tmp_supp_feat_4
        bsize, ch_sz, sp_sz, _ = q.size()[:]

        tmp_query = q
        tmp_query = tmp_query.reshape(bsize, ch_sz, -1)
        tmp_query_norm = torch.norm(tmp_query, 2, 1, True)

        tmp_supp = s               
        tmp_supp = tmp_supp.reshape(bsize, ch_sz, -1) 
        tmp_supp = tmp_supp.permute(0, 2, 1)
        tmp_supp_norm = torch.norm(tmp_supp, 2, 2, True) 

        cosine_eps = 1e-7
        similarity = torch.bmm(tmp_supp, tmp_query)/(torch.bmm(tmp_supp_norm, tmp_query_norm) + cosine_eps)   
        similarity = similarity.max(1)[0].reshape(bsize, sp_sz*sp_sz)
        corr_query = similarity.reshape(bsize, 1, sp_sz, sp_sz)
        return corr_query