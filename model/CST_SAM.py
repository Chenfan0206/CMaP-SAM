r""" Visual Prompt Encoder of VRP-SAM """
from functools import reduce
from operator import add
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import model.base.resnet as models
import model.base.vgg as vgg_models
from torch.nn import BatchNorm2d as BatchNorm
from common.utils import get_stroke_preset, get_random_points_from_mask, get_mask_by_input_strokes
from .base.transformer_decoder import transformer_decoder
from .clip import clip
import einops
import cv2
import os
import numpy as np
from segment_anything import sam_model_registry
import torchvision
from .cmp import CMP_module
from .brided_side_tuning import BridgeSideTuning, Refiner_multistage
import json
import tqdm
from typing import Dict, Tuple, List
import hashlib

from segment_anything.modeling.mask_decoderHQ import MaskDecoderHQ
from .freq import FreqFusion

def unnorm(img,mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]):
    device = img.device
    img = img * torch.tensor(std).view(1,3,1,1).to(device) + torch.tensor(mean).view(1,3,1,1).to(device)
    return img

def renorm(img, old_mean=[0.48145466, 0.4578275, 0.40821073], old_std=[0.26862954, 0.26130258, 0.27577711], new_mean= [0.485, 0.456, 0.406], new_std=[0.229, 0.224, 0.225]):
    device = img.device
    unnorm_img = unnorm(img, old_mean, old_std)
    img = (unnorm_img - torch.tensor(new_mean).view(1,3,1,1).to(device)) / torch.tensor(new_std).view(1,3,1,1).to(device)
    return img



def calculate_md5_file(file_path):
    md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            md5.update(chunk)
    return md5.hexdigest()


# copy from SEEM
def get_bounding_boxes(mask):
        """
        Returns:
            Boxes: tight bounding boxes around bitmasks.
            If a mask is empty, it's bounding box will be all zero.
        """
        boxes = torch.zeros(mask.shape[0], 4, dtype=torch.float32).to(mask.device)
        box_mask = torch.zeros_like(mask).to(mask.device)
        x_any = torch.any(mask, dim=1)
        y_any = torch.any(mask, dim=2)
        for idx in range(mask.shape[0]):
            x = torch.where(x_any[idx, :])[0].int()
            y = torch.where(y_any[idx, :])[0].int()
            if len(x) > 0 and len(y) > 0:
                boxes[idx, :] = torch.as_tensor(
                    [x[0], y[0], x[-1] + 1, y[-1] + 1], dtype=torch.float32
                )
                x1, y1, x2, y2 = x[0], y[0], x[-1] + 1, y[-1] + 1
        
                box_mask[idx, y1:y2, x1:x2]=1
        return boxes, box_mask

def get_point_mask(mask, training, max_points=20):
        """
        Returns:
            Point_mask: random 20 point for train and test.
            If a mask is empty, it's Point_mask will be all zero.
        """
        max_points = min(max_points, mask.sum().item())
        if training:
            num_points = random.Random().randint(1, max_points) # get a random number of points 
        else:
            num_points = max_points 
        b,h,w = mask.shape
        point_masks = []

        for idx in range(b):
            view_mask = mask[idx].view(-1)
            non_zero_idx = view_mask.nonzero()[:,0] # get non-zero index of mask
            selected_idx = torch.randperm(len(non_zero_idx))[:num_points] # select id
            non_zero_idx = non_zero_idx[selected_idx] # select non-zero index
            rand_mask = torch.zeros(view_mask.shape).to(mask.device) # init rand mask
            rand_mask[non_zero_idx] = 1 # get one place to zero
            point_masks.append(rand_mask.reshape(h, w).unsqueeze(0))
        return torch.cat(point_masks, 0)

def get_scribble_mask(mask, training, stroke_preset=['rand_curve', 'rand_curve_small'], stroke_prob=[0.5, 0.5]):
        """
        Returns:
            Scribble_mask: random 20 point for train and test.
            If a mask is empty, it's Scribble_mask will be all zero.
        """
        if training:
            stroke_preset_name = random.Random().choices(stroke_preset, weights=stroke_prob, k=1)[0]
            nStroke = random.Random().randint(1, min(20, mask.sum().item()))
        else:
            stroke_preset_name = random.Random(321).choices(stroke_preset, weights=stroke_prob, k=1)[0]
            nStroke = random.Random(321).randint(1, min(20, mask.sum().item()))
        preset = get_stroke_preset(stroke_preset_name)
        
        b,h,w = mask.shape
        
        scribble_masks = []
        for idx in range(b):
            points = get_random_points_from_mask(mask[idx].bool(), n=nStroke)  
            rand_mask = get_mask_by_input_strokes(init_points=points, imageWidth=w, imageHeight=h, nStroke=min(nStroke, len(points)), **preset)
            rand_mask = (~torch.from_numpy(rand_mask)) * mask[idx].bool().cpu()
            scribble_masks.append(rand_mask.float().unsqueeze(0))
        return torch.cat(scribble_masks, 0).to(mask.device)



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
    B, N, C, H, W = supp_feat.shape
    supp_feat = supp_feat.view(B * N, C, H, W)
    mask = mask.view(B * N, 1, H, W)
    supp_feat = supp_feat * mask
    feat_h, feat_w = supp_feat.shape[-2:][0], supp_feat.shape[-2:][1]
    area = F.avg_pool2d(mask, (feat_h, feat_w)) * feat_h * feat_w+ 0.0005
    supp_feat = F.avg_pool2d(input=supp_feat, kernel_size=(feat_h, feat_w))* feat_h* feat_w/ area
    supp_feat = supp_feat.view(B, N, C)
    return supp_feat





class CST_SAM(nn.Module):
    def __init__(self, args, vlm_backbone_type, sam_type):
        super(CST_SAM, self).__init__()

        # 1. vlm_backbone network
        self.vlm_backbone_type = vlm_backbone_type        
        self.vlm_backbone, _ = clip.load("CS-{}".format(vlm_backbone_type))
        for p in self.vlm_backbone.parameters():
            p.requires_grad = False
        self.vlm_backbone.eval()
        
        
        sam_ckpts = {"vit_h": "pretrained/sam_vit_h_4b8939.pth",
                    "vit_l": "pretrained/sam_vit_l_0b3195.pth",
                    "vit_b": "pretrained/sam_vit_b_01ec64.pth"}
        self.sam_model = sam_model_registry[args.sam_type](sam_ckpts[args.sam_type])
        for p in self.sam_model.parameters():## TODO check if this is necessary
            p.requires_grad = False
        self.sam_model.mask_decoder = MaskDecoderHQ(sam_type, self.sam_model.mask_decoder.state_dict()) # original mask decoder 的参数不训练，新增加的是可训练的
        
        self.cmp = CMP_module(args)
        self.bst = BridgeSideTuning(args=args)
        # self.refiner = Refiner(low_channels=64, inter_channels=16)
        if args.bst_backbone_type == "RN18":
            self.refiner = Refiner_multistage(low_channels=[64], inter_channels=16)
        if args.bst_backbone_type == "EB0":
            self.refiner = Refiner_multistage(low_channels=[24, 32], inter_channels=16)
        if args.bst_backbone_type == "MBV4m":
            self.refiner = Refiner_multistage(low_channels=[48, 32], inter_channels=16)


        
        self.text_features = {}

        md5 = calculate_md5_file(args.possible_bg_names_path)
        cached_text_features_path = args.possible_bg_names_path.replace('.json', f'_cached_{vlm_backbone_type.replace("/","_")}_{md5}.pth')
        if not os.path.exists(cached_text_features_path):
            print("caching text features...")
            text_features = self.cache_text_feature(args.possible_bg_names_path)
            torch.save(text_features, cached_text_features_path)
        else:
            text_features = torch.load(cached_text_features_path, map_location='cpu')
            print("text features loaded from cache: ", cached_text_features_path)
        self.text_features["pascal_all"] = text_features


        for benchmark in ['fss1000', "deepglobe", "lung", "isic"]:
            possible_bg_names_dir = os.path.dirname(args.possible_bg_names_path)
            possible_bg_names_path = os.path.join(possible_bg_names_dir, f"{benchmark}_possible_bg_names.json")
            assert os.path.exists(possible_bg_names_path), f"{possible_bg_names_path} does not exist"
            cached_text_features_path = possible_bg_names_path.replace('.json', f'_cached_{vlm_backbone_type.replace("/","_")}_{md5}.pth')
            if not os.path.exists(cached_text_features_path):
                print("caching text features...")
                text_features = self.cache_text_feature(possible_bg_names_path)
                torch.save(text_features, cached_text_features_path)
            else:
                text_features = torch.load(cached_text_features_path, map_location='cpu')
                print("text features loaded")
            self.text_features[benchmark] = text_features

        
        self.freq_fusion_768 = FreqFusion(l_layer=4, channel=768)
        self.freq_fusion_256 = FreqFusion(l_layer=4, channel=256)

        self.set_train_mode()


    def set_train_mode(self):
        self.vlm_backbone.eval()
        self.sam_model.eval()
        self.sam_model.mask_decoder.train(mode=True) # 新增加的参数是训练的
        self.cmp.train()
        self.bst.train()
        self.bst.domain_branch.eval()
        self.refiner.train()
        self.freq_fusion_256.train()
        self.freq_fusion_768.train()
        
    def set_train_mode_refiner(self):
        self.vlm_backbone.eval()
        self.sam_model.eval()
        self.sam_model.mask_decoder.train(mode=True) # 新增加的参数是训练的
        self.cmp.eval()
        self.bst.eval()
        self.bst.domain_branch.eval()
        self.freq_fusion_256.eval()
        self.freq_fusion_768.eval()
        self.refiner.train()
    

    def set_val_mode(self):
        for module in self.children():
            module.eval()
    
    def set_refiner_trainable(self):
        for p in self.parameters():
            p.requires_grad = False
        for p in self.refiner.parameters():
            p.requires_grad = True

    def get_visual_prototype_and_similarity(self, query_feat, support_feats, support_masks):
        # query_feat: [4 197 512] 
        # support_masks B N H W
        # 
        # side = int(sm.shape[1] ** 0.5) # square output
        side = int(query_feat.shape[1] ** 0.5)
        query_feat = einops.rearrange(query_feat, 'b (h w) c -> b c h w', h=side)
        query_feat = torch.relu(query_feat)
        query_feat_norm = query_feat / query_feat.norm(dim=1, keepdim=True)

        fg_support_masks = F.interpolate(support_masks,size=support_feats.shape[-2:],mode="bilinear",align_corners=False)
        fg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), fg_support_masks).squeeze(-1).squeeze(-1)
        fg_support_proto_norm = fg_support_proto / fg_support_proto.norm(dim=2, keepdim=True)
        
        fg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, fg_support_proto_norm)
        _max = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(fg_sm, 'b n h w -> b n () ()', reduction='min')
        fg_sm = (fg_sm - _min) / (_max - _min + 1e-8)
        fg_sm = torch.where(torch.isnan(fg_sm.float()), torch.zeros_like(fg_sm), fg_sm)

        bg_support_masks = 1 - fg_support_masks
        bg_support_proto = Weighted_GAP_Nway(torch.relu(support_feats), bg_support_masks).squeeze(-1).squeeze(-1)
        bg_support_proto_norm = bg_support_proto / bg_support_proto.norm(dim=2, keepdim=True)

        bg_sm = torch.einsum('b c h w, b n c -> b n h w', query_feat_norm, bg_support_proto_norm)
        bg_sm = bg_sm* (1-fg_sm)
        _max = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='min')
        bg_sm = (bg_sm - _min) / (_max - _min + 1e-8)
        bg_sm = torch.where(torch.isnan(bg_sm.float()), torch.zeros_like(bg_sm), bg_sm)

        bg_sm = bg_sm* (1-fg_sm)
        _max = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='max')
        _min = einops.reduce(bg_sm, 'b n h w -> b n () ()', reduction='min')
        bg_sm = (bg_sm - _min) / (_max - _min + 1e-8)
        bg_sm = torch.where(torch.isnan(bg_sm.float()), torch.zeros_like(bg_sm), bg_sm)

        return fg_support_proto, bg_support_proto, fg_sm, bg_sm


    
    # def forward_mask_decoder(self, query_feats, q_sparse_em, q_dense_em, ori_size=(512,512)):
    #     low_res_masks, iou_predictions = self.sam_model.mask_decoder(
    #             image_embeddings=query_feats,
    #             image_pe=self.sam_model.prompt_encoder.get_dense_pe(),
    #             sparse_prompt_embeddings=q_sparse_em,
    #             dense_prompt_embeddings=q_dense_em,
    #             multimask_output=False)
    #     low_masks = F.interpolate(low_res_masks, size=ori_size, mode='bilinear', align_corners=True)
            
    #     # from torch.nn.functional import threshold, normalize

    #     # binary_mask = normalize(threshold(low_masks, 0.0, 0))
    #     binary_mask = torch.where(low_masks > 0, 1, 0)
    #     return low_masks, binary_mask

    #     # return  low_masks
    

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





    def cache_text_feature(self, _json_path):
        with open(_json_path, 'r') as f:
            self.fg_bg_classes = json.load(f)
        text_features = {}
        for k,v in self.fg_bg_classes.items():
            print(f"cache {k}...")
            texts = []
            texts.append(k)
            texts.extend(v)
            text_features[k] = clip.encode_text_with_prompt_ensemble(model=self.vlm_backbone, texts=texts, device='cuda')  
        return text_features 

    def get_pseudo_query_prototype_clip(self, query_feat, fg_similarity, bg_similarity):
        side = int(query_feat.shape[1] ** 0.5)
        query_feat = einops.rearrange(query_feat, 'b (h w) c -> b c h w', h=side)
        query_feat = torch.relu(query_feat)

        fg_similarity = torch.mean(fg_similarity, dim=1, keepdim=True)
        fg_similarity = torch.nn.functional.interpolate(fg_similarity, size=query_feat.shape[-2:], mode='bilinear', align_corners=False)
        fg_proto =Weighted_GAP(query_feat, fg_similarity).squeeze(-1).squeeze(-1)

        bg_similarity = torch.mean(bg_similarity, dim=1, keepdim=True)
        bg_similarity = torch.nn.functional.interpolate(bg_similarity, size=query_feat.shape[-2:], mode='bilinear', align_corners=False)
        bg_proto = Weighted_GAP(query_feat, bg_similarity).squeeze(-1).squeeze(-1)

        return fg_proto.unsqueeze(1), bg_proto.unsqueeze(1)

    def get_pseudo_query_prototype_SAM(self, query_feat, fg_similarity, bg_similarity):
        fg_similarity = torch.mean(fg_similarity, dim=1, keepdim=True)
        fg_similarity = torch.nn.functional.interpolate(fg_similarity, size=query_feat.shape[-2:], mode='bilinear', align_corners=False)
        fg_proto =Weighted_GAP(query_feat, fg_similarity).squeeze(-1).squeeze(-1)

        bg_similarity = torch.mean(bg_similarity, dim=1, keepdim=True)
        bg_similarity = torch.nn.functional.interpolate(bg_similarity, size=query_feat.shape[-2:], mode='bilinear', align_corners=False)
        bg_proto = Weighted_GAP(query_feat, bg_similarity).squeeze(-1).squeeze(-1)


        return fg_proto.unsqueeze(1), bg_proto.unsqueeze(1)


    def get_support_prototype_SAM_Nway(self, support_feats, support_masks):
        support_masks = torch.nn.functional.interpolate(support_masks, size=support_feats.shape[-2:], mode='bilinear', align_corners=False)

        fg_support_proto = Weighted_GAP_Nway(support_feats, support_masks).squeeze(-1).squeeze(-1)
        bg_support_proto = Weighted_GAP_Nway(support_feats, 1 - support_masks).squeeze(-1).squeeze(-1)

        return fg_support_proto, bg_support_proto

    
    def freq_fusion(self, support_feats, query_feats,bs,support_masks=None):
        support_feats = [einops.rearrange(item, '(b k) c h w -> b k c h w', b=bs) for item in support_feats]
        query_feats = [item.unsqueeze(1) for item in query_feats]
        
        if support_masks is not None:
            support_masks = F.interpolate(support_masks, size=support_feats[0].shape[-2:], mode='bilinear', align_corners=False)
            support_feats = [item * support_masks.unsqueeze(2) for item in support_feats]
        if support_feats[0].shape[2] == 768:
            support_feats, query_feats = self.freq_fusion_768(support_feats, query_feats)
        else:
            support_feats, query_feats = self.freq_fusion_256(support_feats, query_feats)
        
        support_feats = [einops.rearrange(item, 'b k c h w -> (b k) c h w', b=bs) for item in support_feats]
        query_feats = [item.squeeze(1) for item in query_feats]

        # for item in support_feats:
        #     print(item.shape)
        # for item in query_feats:
        #     print(item.shape)
        # exit()

        return support_feats, query_feats    

    
    def forward(self, batch, training,benchmark="pascal_all"):
        # from torchvision.transforms import Compose, Resize, ToTensor, Normalize,InterpolationMode
        # from PIL import Image
        
        with torch.no_grad():
            ## 文本原型
            query_img = batch["query_img"]
            img_size = query_img.shape[-2:]
            
            # query_img = torch.nn.functional.interpolate(batch["query_img"], size=img_size, mode='bilinear', align_corners=False)

            # query_feats_all_stages = self.vlm_backbone.encode_image_all_stage(query_img)

            # query_feat = self.vlm_backbone.encode_image(query_img) # [4 197 512]
            # query_feat = self.vlm_backbone.encode_image_all_stage(query_img) # [4 197 512]
            query_feat, query_feat_stages_vlm  = self.vlm_backbone.encode_image_all_stage(query_img) # [4 197 512], list: [4 197 768]
              
            
            query_feat_norm = query_feat / query_feat.norm(dim=1, keepdim=True)
            bs = query_feat.shape[0]

            text_feature = []
            for i in range(bs):
                # text_feature.append(self.text_features[batch["fg_name"][i]])
                text_feature.append(self.text_features[benchmark][batch["fg_name"][i]])
            text_feature = torch.stack(text_feature,dim=0).to(query_feat.device) # b*21*512

                

            # # # Prompt ensemble for text features with normalization
            # bs = query_feat.shape[0]
            # possible_bg_names = [[] for i in range(bs)]
            # for item in batch["possible_bg_names"]:
            #     for i in range(bs):
            #         possible_bg_names[i].append(item[i])
            # all_texts = [[] for i in range(bs)]
            # for i in range(bs):
            #     all_texts[i].append(batch["fg_name"][i])
            #     all_texts[i].extend(possible_bg_names[i])
            
            # text_feature = [] # 21*512
            # for i in range(bs):
            #     text_feature.append(clip.encode_text_with_prompt_ensemble(model=self.vlm_backbone, texts=all_texts[i], device=query_feat.device))
            # text_feature = torch.stack(text_feature,dim=0) # 4*21*512

            # Apply feature surgery
            similarity = clip.clip_feature_surgery_batch(query_feat_norm, text_feature)
            similarity_map = clip.get_similarity_map(similarity[:, 1:, :], img_size) # b h w nt
            

            # ## 原图
            # original_unnorm_img = einops.repeat(unnorm(query_img), 'b c h w -> (b h) w c')  # rgb
            # original_unnorm_img = cv2.cvtColor((original_unnorm_img.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)


            # ## show similarity map and image in a figure
            # unnorm_img = einops.repeat(unnorm(query_img), 'b c h w -> b c h w nt', nt=similarity_map.shape[-1])  # rgb
            # unnorm_img_vis = einops.rearrange(unnorm_img, 'b c h w nt -> (b h) (nt w) c')
            # unnorm_img_vis = cv2.cvtColor((unnorm_img_vis.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)
            
            # similarity_map_vis = (einops.rearrange(similarity_map, 'b h w nt -> (b h) (nt w)').detach().cpu().numpy()*255).astype('uint8')
            # similarity_map_vis = cv2.applyColorMap(similarity_map_vis, cv2.COLORMAP_JET) # bgr
            
            # vis = 0.4*unnorm_img_vis + 0.6*similarity_map_vis
            # vis = np.concatenate([original_unnorm_img, vis], axis=1)


            # ## 总共有22个w, 第一个是原图，需要增加一个可视化，把标号写上去，标号是["image", "fg", "bg_1"...."bg-20"  ]
            # text = ["image"]
            # text.extend(["fg"])
            # text.extend([f"bg_{i}" for i in range(1,21)])
            # text_vis = np.zeros((img_size[0], img_size[1]*22, 3), dtype=np.uint8)
            # for i in range(22):
            #     text_size = cv2.getTextSize(text[i], cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)[0]
            #     text_x = (img_size[1] - text_size[0]) // 2 + i * img_size[1]
            #     text_y = (img_size[0] + text_size[1]) // 2
            #     cv2.putText(text_vis, text[i], (text_x,text_y), cv2.FONT_HERSHEY_SIMPLEX, 3, (255,255,255), 1, cv2.LINE_AA)

            # vis = np.concatenate([text_vis, vis], axis=0)

            
            # save_dir = 'logs/pascal/check_text_fg_bg/{}'.format(batch["fg_name"][0])
            # os.makedirs(save_dir,exist_ok=True)
            # # save_path = os.path.join(save_dir, f"CLIP_Surgery.jpg")

            # print(batch["query_name"])
            # print(batch["fg_name"])
            # # print(batch["possible_bg_names"])
            # save_path = os.path.join(save_dir, "{}_CLIP_Surgery.jpg".format(batch["query_name"][0]))
            # cv2.imwrite(save_path, vis, [int(cv2.IMWRITE_JPEG_QUALITY), 10])
            # print(save_path)
            # exit()
            
            

            ## support image
            support_imgs = torch.nn.functional.interpolate(einops.rearrange(batch["support_imgs"], 'b n c h w -> (b n) c h w'), size=img_size, mode='bilinear', align_corners=False)
            support_feats = self.vlm_backbone.encode_image(support_imgs) # [4 197 512]
            side = int(support_feats.shape[1] ** 0.5)
            support_feats = einops.rearrange(support_feats[:,1:], 'b (h w) c -> b c h w', b=bs, h=side)
            support_feats = torch.nn.functional.interpolate(support_feats, size=img_size, mode='bilinear', align_corners=False)
            support_feats =einops.rearrange(support_feats, '(b n) c h w -> b n c h w', b=bs)

            ## visual prototype and visual similarity
            visual_fg_prototype, visual_bg_prototype, visual_fg_similarity,visual_bg_similarity = self.get_visual_prototype_and_similarity(query_feat[:,1:], support_feats, batch["support_masks"])
            # print(visual_fg_prototype.shape, visual_bg_prototype.shape, visual_fg_similarity.shape, visual_bg_similarity.shape)
            # # torch.Size([4, 1, 512]) torch.Size([4, 1, 512]) torch.Size([4, 1, 14, 14]) torch.Size([4, 1, 14, 14])
            # ## vis support image, query image, fg_visual similarity， bg_visual similarity

 
            # saved_dir = '20240912-vis'
            # os.makedirs(saved_dir,exist_ok=True)

            # ## show similarity map and image in a figure
            # unnorm_img = unnorm(query_img) # rgb bchw
            # unnorm_img_vis = einops.rearrange(unnorm_img, 'b c h w -> (b h) w c')
            # unnorm_img_vis = cv2.cvtColor((unnorm_img_vis.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)
            
            # fg_similarity_map_vis = (einops.rearrange(visual_fg_similarity, 'b n h w -> (b h) (n w)').detach().cpu().numpy()*255).astype('uint8')
            # fg_similarity_map_vis = cv2.applyColorMap(fg_similarity_map_vis, cv2.COLORMAP_JET) # bgr bh nw c
            # fg_similarity_map_vis = cv2.resize(fg_similarity_map_vis, (unnorm_img_vis.shape[1],unnorm_img_vis.shape[0]))

            # bg_similarity_map_vis = (einops.rearrange(visual_bg_similarity, 'b n h w -> (b h) (n w)').detach().cpu().numpy()*255).astype('uint8')
            # bg_similarity_map_vis = cv2.applyColorMap(bg_similarity_map_vis, cv2.COLORMAP_JET) # bgr bh nw c
            # bg_similarity_map_vis = cv2.resize(bg_similarity_map_vis, (unnorm_img_vis.shape[1],unnorm_img_vis.shape[0]))

            # _vis = np.concatenate([unnorm_img_vis, fg_similarity_map_vis, bg_similarity_map_vis], axis=1)
            # save_path = os.path.join(saved_dir, f"visual_similarity.jpg")
            # cv2.imwrite(save_path, _vis)
            # print(save_path)
            # print("visual similarity vis done")

            ##
        
        
        ## fg_prototype, bg_prototype, fg_similarity, bg_similarity
        

                
        fg_similarity = torch.cat([einops.rearrange(similarity_map[:,:,:,0:1], 'b h w c -> b c h w'),F.interpolate(visual_fg_similarity, size=img_size, mode='bilinear', align_corners=False)],dim=1) # 4 2 224 224
        bg_similarity = torch.cat([einops.rearrange(similarity_map[:,:,:,1:], 'b h w c -> b c h w'),F.interpolate(visual_bg_similarity, size=img_size, mode='bilinear', align_corners=False)],dim=1) # 4 21 224 224


        ## 增加query， 用CLIP 的  fg_similarity, 的来的前景和背景原型
        query_pseudo_prototype_clip = self.get_pseudo_query_prototype_clip(query_feat[:,1:], fg_similarity, bg_similarity)

        with torch.no_grad():
            renorm_query_img = renorm(query_img) # 4 3 224 224
            renorm_query_img = torch.nn.functional.interpolate(renorm_query_img, size=(1024,1024), mode='bilinear', align_corners=False)
            # query_sam_feat = self.sam_model.image_encoder(renorm_query_img) # 4 256 64 64
            # query_sam_feats = self.sam_model.image_encoder.forward_all_stage(renorm_query_img) ## 2 5 8 11
            query_sam_feats_25811, query_sam_feats_1234 = self.sam_model.image_encoder.forward_all_stage(renorm_query_img) ## 2 5 8 11
            # print("query_sam_feats_25811","query_sam_feats_1234")
            # for item in query_sam_feats_25811:
            #     print(item.shape)
            # for item in query_sam_feats_1234:
            #     print(item.shape)
            # # exit()
        ## 增加query， 用SAM 的来的前景和背景原型
        # query_pseudo_prototype_SAM = self.get_pseudo_query_prototype_SAM(query_sam_feats_25811[-1], fg_similarity, bg_similarity)


        ## 增加support, 用SAM 的来的前景和背景原型
        with torch.no_grad():
            # support_imgs  = batch["support_imgs"]
            renorm_support_img = renorm(support_imgs) # 4 3 224 224
            renorm_support_img = torch.nn.functional.interpolate(renorm_support_img, size=(1024,1024), mode='bilinear', align_corners=False)
            support_sam_feats_25811, support_sam_feats_1234 = self.sam_model.image_encoder.forward_all_stage(renorm_support_img)
            # print("support_sam_feats_25811","support_sam_feats_1234")
            # for item in support_sam_feats_25811:
            #     print(item.shape)
            # for item in support_sam_feats_1234:
            #     print(item.shape)
            # exit() 
        # support_sam_feat = self.sam_model.image_encoder(renorm_support_img) # 4 256 64 64

        ## perform frequency interaction

        # print("support_sam_feats_25811")
        # for item in support_sam_feats_25811:
        #     print(item.shape)
        # print("query_sam_feats_25811")
        # for item in query_sam_feats_25811:
        #     print(item.shape)
        # print("support_sam_feats_1234")
        # for item in support_sam_feats_1234:
        #     print(item.shape)
        # print("query_sam_feats_1234")
        # for item in query_sam_feats_1234:
        #     print(item.shape)
        # exit()


        # support_sam_feats_25811, query_sam_feats_25811 = self.freq_fusion(support_sam_feats_25811, query_sam_feats_25811,bs)
        # support_sam_feats_1234, query_sam_feats_1234 = self.freq_fusion(support_sam_feats_1234, query_sam_feats_1234,bs)

        
        support_sam_feats_25811, query_sam_feats_25811 = self.freq_fusion(support_sam_feats_25811, query_sam_feats_25811,bs, batch["support_masks"])
        support_sam_feats_1234, query_sam_feats_1234 = self.freq_fusion(support_sam_feats_1234, query_sam_feats_1234,bs, batch["support_masks"])

        # # print("support_sam_feats_25811")
        # for item in support_sam_feats_25811:
        #     print(item.shape)
        # print("query_sam_feats_25811")
        # for item in query_sam_feats_25811:
        #     print(item.shape)
        # print("support_sam_feats_1234")
        # for item in support_sam_feats_1234:
        #     print(item.shape)
        # print("query_sam_feats_1234")
        # for item in query_sam_feats_1234:
        #     print(item.shape)
        # exit()


        query_pseudo_prototype_SAM = self.get_pseudo_query_prototype_SAM(query_sam_feats_25811[-1], fg_similarity, bg_similarity)



        support_sam_feat = support_sam_feats_25811[-1]
        support_sam_feats = einops.rearrange(support_sam_feat, '(b n) c h w -> b n c h w', b=bs) # 4 256 64 64
        # print(support_sam_feats.shape)
        # for item in support_sam_feats:
        #     print(item.shape)
        # exit()
        support_proto_SAM = self.get_support_prototype_SAM_Nway(support_sam_feats, batch["support_masks"])


        # fg_prototype = torch.cat([text_feature[:,0:1],visual_fg_prototype],dim=1) # 4 2 512
        # bg_prototype = torch.cat([text_feature[:,1:],visual_bg_prototype],dim=1) # 4 21 512

        fg_prototype = torch.cat([text_feature[:,0:1],visual_fg_prototype,query_pseudo_prototype_clip[0]],dim=1) # 4 3 512
        bg_prototype = torch.cat([text_feature[:,1:],visual_bg_prototype,query_pseudo_prototype_clip[1]],dim=1) # 4 22 512


        

        side = int(query_feat[:,1:].shape[1] ** 0.5)
        query_feat = einops.rearrange(query_feat[:,1:], 'b (h w) c -> b c h w', b=bs, h=side)

        # sparse_embeddings, dense_embeddings = self.cmp(fg_prototype, fg_similarity, bg_prototype, bg_similarity, query_feat, self.sam_model.prompt_encoder.mask_downscaling)


        # sparse_embeddings, dense_embeddings = self.cmp(fg_prototype, fg_similarity, bg_prototype, bg_similarity, query_feat, self.sam_model.prompt_encoder)

        sparse_embeddings, dense_embeddings, da_prompt = self.cmp(fg_prototype, fg_similarity, bg_prototype, bg_similarity, query_feat, self.sam_model.prompt_encoder,(query_pseudo_prototype_SAM,support_proto_SAM))


        # print(sparse_embeddings.shape, dense_embeddings.shape) # torch.Size([4, 256]) torch.Size([4, 256, 64, 64])
        
        


            

            # query_sam_feats 是一个list，里面有4个tensor，每个tensor的shape是[B, 256, 64, 64]


        # renorm_query_img = torch.nn.functional.interpolate(renorm_query_img, size=(256,256), mode='bilinear', align_corners=False)
        # renorm_query_img = torch.nn.functional.interpolate(renorm_query_img, size=img_size, mode='bilinear', align_corners=False)
        
        # feat = self.bst(renorm_query_img, query_sam_feats_25811, query_feat,sparse_embeddings) # torch.Size([4, 256, 64, 64])
        # feat, low_feat = self.bst(renorm_query_img, query_sam_feats_25811, query_feat_stages_vlm, sparse_embeddings) # torch.Size([4, 256, 64, 64])
        feat, low_feat = self.bst(renorm_query_img, query_sam_feats_25811, query_feat_stages_vlm, da_prompt) # torch.Size([4, 256, 64, 64])


        query_sam_feats_1234 = [einops.rearrange(query_sam_feat, 'n c h w -> n h w c') for query_sam_feat in query_sam_feats_1234]
        
        # logits = self.forward_mask_decoder(query_feats=feat, q_sparse_em=sparse_embeddings.unsqueeze(1),q_dense_em= dense_embeddings,interm_embeddings= query_sam_feats_1234, ori_size=(512, 512), hq_token_weight  = sparse_embeddings)# 4 个 [1 1 256 256]

        logits = self.forward_mask_decoder(query_feats=feat, q_sparse_em=sparse_embeddings,q_dense_em= dense_embeddings,interm_embeddings= query_sam_feats_1234, ori_size=(512, 512), hq_token_weight  = da_prompt)# 4 个 [1 1 256 256]

        logits = torch.cat(logits, dim=0)

        logits_refine = self.refiner(logits,low_feat) # 4 1 256 256
        logits_refine = [F.interpolate(logit, size=img_size, mode="bilinear", align_corners=False) for logit in logits_refine]

        logits =F.interpolate(logits, img_size, mode="bilinear", align_corners=False)

        tmp = []
        tmp.append(logits)
        tmp.extend(logits_refine)

        return tmp




            
    

        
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