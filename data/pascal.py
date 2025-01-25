r""" PASCAL-5i few-shot semantic segmentation dataset """
import os
import random
from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np
from multiprocessing import Pool
from tqdm import tqdm
import copy
import albumentations as A
import cv2
import json
import time
from pycocotools import mask as mask_utils
import sys
sys.path.append("/data1/chenshuai/projects_all/CSP_SAM")
from common.vis import Visualizer
visualizer = Visualizer()
visualizer.initialize(True)


def compute_proposal_match_matrix(seg_masks, proposals, ratio_threshold=0.5):
    proposal_h, proposal_w = proposals.shape[-2:]
    seg_masks = F.interpolate( seg_masks.unsqueeze(1).float(),size=(proposal_h, proposal_w),mode='nearest').squeeze(1)
    K, H, W = seg_masks.shape
    L = proposals.shape[1]
    seg_masks_flat = seg_masks.reshape(K, -1)  
    proposals_flat = proposals.float().reshape(K, L, -1)  # 转为float类型
    proposal_areas = proposals_flat.sum(dim=2)
    intersection = torch.bmm(seg_masks_flat.unsqueeze(1), proposals_flat.transpose(1, 2)).squeeze(1)
    relation_matrix = intersection / (proposal_areas + 1e-6)
    match_matrix = (relation_matrix > ratio_threshold)
    return match_matrix


class DatasetPASCAL(Dataset):
    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize,preload=False, support_type="natural",query_type="natural"):
        self.split = 'val' if split in ['val', 'test'] else 'trn'
        self.fold = fold
        self.nfolds = 4
        self.nclass = 20
        self.benchmark = 'pascal'
        self.support_type = support_type
        self.query_type = query_type
        assert self.support_type in ["natural","tir","random"]
        assert self.query_type in ["natural","tir","random"]

        if shot == "random":
            self.shot = 3
        else:
            self.shot = shot
        self.use_original_imgsize = use_original_imgsize

        self.img_path = os.path.join(datapath, 'VOC2012/JPEGImages/')
        self.ann_path = os.path.join(datapath, 'VOC2012/SegmentationClassAug/')
        self.transform = transform

        self.class_ids = self.build_class_ids()
        self.img_metadata = self.build_img_metadata()
        
        # chosen_id = 4
        # self.img_metadata = [item for item in self.img_metadata if item[1] == chosen_id]



        self.img_metadata_classwise = self.build_img_metadata_classwise()


        # self.if_predload = preload
        self.if_predload = False


        if self.if_predload:
            self.preload()

        self.load_base_clabel = False
        self.classes =  ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
        
        
        self.caching_feats()
        
        
    def caching_feats(self):
        print("caching feats...")
        start_time = time.time()
        text_embedding_path = "Datasets_HSN/VOC2012/text_feats_fg_bg_description.pkl"
        self.text_embedding = torch.load(text_embedding_path)
        
        audio_embedding_path = "Datasets_HSN/VOC2012/audio/audio_embedding.pth"
        self.audio_embedding = torch.load(audio_embedding_path)
        
        rgb_sam_proposal_proto_path = "Datasets_HSN/VOC2012/rgb_cache/proposal_prototype_npy/all_prototypes.npy"
        self.rgb_sam_proposal_proto = torch.from_numpy(np.load(rgb_sam_proposal_proto_path)).float()
        self.rgb_sam_proposal_proto_index_dict = np.load(rgb_sam_proposal_proto_path.replace("all_prototypes.npy","index_dict.npy"),allow_pickle=True).item()
        
        tir_sam_proposal_proto_path = "Datasets_HSN/VOC2012/tir_cache/proposal_prototype_npy/all_prototypes.npy"
        self.tir_sam_proposal_proto = torch.from_numpy(np.load(tir_sam_proposal_proto_path)).float()
        self.tir_sam_proposal_proto_index_dict = np.load(tir_sam_proposal_proto_path.replace("all_prototypes.npy","index_dict.npy"),allow_pickle=True).item()
        
        rgb_lb_proposal_proto_path = "Datasets_HSN/VOC2012/rgb_cache/proposals_lb_emb_npy/all_prototypes.npy"
        self.rgb_lb_proposal_proto = torch.from_numpy(np.load(rgb_lb_proposal_proto_path)).float()
        self.rgb_lb_proposal_proto_index_dict = np.load(rgb_lb_proposal_proto_path.replace("all_prototypes.npy","index_dict.npy"),allow_pickle=True).item()
        
        tir_lb_proposal_proto_path = "Datasets_HSN/VOC2012/tir_cache/proposals_lb_emb_npy/all_prototypes.npy"
        self.tir_lb_proposal_proto = torch.from_numpy(np.load(tir_lb_proposal_proto_path)).float()
        self.tir_lb_proposal_proto_index_dict = np.load(tir_lb_proposal_proto_path.replace("all_prototypes.npy","index_dict.npy"),allow_pickle=True).item()
        
        rgb_proposals_path = "Datasets_HSN/VOC2012/rgb_cache/sam_proposals_vit_h_npy/all_proposal.pth"
        self.rgb_proposals = torch.load(rgb_proposals_path)
        tir_proposals_path = "Datasets_HSN/VOC2012/tir_cache/sam_proposals_vit_h_npy/all_proposal.pth"
        self.tir_proposals = torch.load(tir_proposals_path)
        
        print("caching feats done in ", time.time() - start_time)    
        

    def get_img_path(self, img_name, img_type):
        if img_type == "natural":
            return os.path.join(self.img_path, img_name + '.jpg')
        elif img_type == "tir":
            return os.path.join(self.img_path.replace('JPEGImages', 'JPEGImages-tir_00'), img_name + '.jpg')
        elif img_type == "random":
            # Randomly choose between natural and TIR
            if random.random() < 0.5:
                return os.path.join(self.img_path, img_name + '.jpg')
            else:
                return os.path.join(self.img_path.replace('JPEGImages', 'JPEGImages-tir_00'), img_name + '.jpg')
        else:
            raise ValueError(f"Invalid image type: {img_type}")


    def preload_one(self, img_name):
        return {
            img_name: {
                "img": copy.deepcopy(self.read_img(img_name)),
                'mask': copy.deepcopy(self.read_mask(img_name)),
            }
        }

    def preload(self):
        print('Preloading images and masks...')
        self.preloadings = {}
        import time

        start = time.time()
        name_list = [item[0] for item in self.img_metadata]
        using_mp = False
        if using_mp:
            with Pool(32) as p:
                tmp = p.map(self.preload_one, name_list)
            self.preloadings.update(tmp)
        else:
            for img_name in tqdm(name_list):
                self.preloadings.update(self.preload_one(img_name))
        print('Preloading done in {:.2f}s'.format(time.time() - start))
        print('Preloaded {} images'.format(len(self.preloadings)))

    def __len__(self):
        return len(self.img_metadata) if self.split == 'trn' else 1000
        # return len(self.img_metadata)//100 if self.split == 'trn' else 100


    def disturb_mask(self,mask):
        # mask: numpy array, 1 is object, 0 is background
        # Returns: new mask with the same size as the input mask, but with 膨胀 and 腐蚀
        if mask.sum() == 0:
            return mask
        else:
            mask = mask.astype(np.uint8)

            ## perform the 膨胀 and 腐蚀
            
            ## 随机选取kernel size, 3,5,7
            # kernel_size = np.random.choice([3,5,7])
            # kernel_size = np.random.choice([3,5,7,9])
            kernel_size = np.random.choice([7,9,11,13])
            kernel = np.ones((kernel_size,kernel_size),np.uint8)

            ##  随机选取膨胀和腐蚀的次数
            # dilate_times = np.random.choice([2,3,4])
            # dilate_times = np.random.choice([2,3,4,5])
            dilate_times = np.random.choice([4,5,6,7])


            ## 随机选取膨胀和腐蚀的操作
            dilate_or_erode = np.random.choice([0,1])

            if dilate_or_erode == 0:
                tmp = cv2.dilate(mask,kernel,iterations = dilate_times)
            else:
                tmp = cv2.erode(mask,kernel,iterations = dilate_times)

            new_mask = tmp

            # ## save the mask and new_mask for debug
            # save_dir = 'logs/debug/mask2box/dilate_erode'
            # if not os.path.exists(save_dir):
            #     os.makedirs(save_dir)
            
            # random_name = str(np.random.randint(100000))

            # cv2.imwrite(os.path.join(save_dir,random_name+'_mask.png'),mask*255)
            # cv2.imwrite(os.path.join(save_dir,random_name+'_new_mask.png'),new_mask*255)
            # print('save mask and new_mask to {}'.format(save_dir))
            

            return new_mask

    def disturb_image(self,image):
        
        distrub_transform_2 = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=(-0.5, 0.5), contrast_limit=(-0.5, 0.5), p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.CLAHE(clip_limit=(1, 4), p=0.5),
            A.GaussNoise(var_limit=(40.0, 60.0), mean=0, p=0.5),
            A.MultiplicativeNoise(multiplier=(0.8, 1.2), elementwise=True, per_channel=True, p=0.5),
            ])
        
        distrub_transform_3 = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=(-0.5, 0.5), contrast_limit=(-0.5, 0.5), p=0.5),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.CLAHE(clip_limit=(1, 4), p=0.5),
            A.GaussNoise(var_limit=(40.0, 60.0), mean=0, p=0.5),
            A.MultiplicativeNoise(multiplier=(0.8, 1.2), elementwise=True, per_channel=True, p=0.5),
            A.RGBShift(r_shift_limit=15, g_shift_limit=15,b_shift_limit=15, p=0.2),
            A.ChannelShuffle(p=0.2),
            A.ChannelDropout(channel_drop_range=(1, 1), fill_value=0, p=0.2),
            A.InvertImg(p=0.2),
            A.ToGray(p=0.2),
            ])
        

        
        disturb_transform = distrub_transform_2
        # disturb_transform = distrub_transform_2_add_noise
        # disturb_transform = distrub_transform_3_de_noise
        # disturb_transform = distrub_transform_4
        new_image = disturb_transform(image=image)['image']

        # ## save the image and new_image for debug
        # save_dir = 'logs/debug/disturb_image_4'
        # if not os.path.exists(save_dir):
        #     os.makedirs(save_dir)
        # random_name = str(np.random.randint(100000))


        # # first convert the rgb to bgr
        # image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        # new_image = cv2.cvtColor(new_image, cv2.COLOR_RGB2BGR)
        # cv2.imwrite(os.path.join(save_dir,random_name+'_image.png'),image)
        # cv2.imwrite(os.path.join(save_dir,random_name+'_new_image.png'),new_image)

        # print('save image and new_image to {}'.format(save_dir))


        return new_image


    def get_gabor_response(self,image):
        frequency = 0.2
        theta = np.pi/5
        bandwidth = 2.5
        sigma = 8.0
        g_kernel = cv2.getGaborKernel((3, 3), sigma, theta, frequency, bandwidth)
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gabor_response = cv2.filter2D(gray_image, cv2.CV_64F, g_kernel)
        _min = gabor_response.min()
        _max = gabor_response.max()
        gabor_response = (gabor_response - _min)/(_max - _min)
        return gabor_response

    def get_scharr_response(self,image):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scharrx = cv2.Scharr(gray_image, cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(gray_image, cv2.CV_64F, 0, 1)
        absx = cv2.convertScaleAbs(scharrx)
        absy = cv2.convertScaleAbs(scharry)
        scharr_response = cv2.addWeighted(absx, 0.5, absy, 0.5, 0)
        return scharr_response
    
    def get_sobel_response(self,image):
        gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sobelx = cv2.Sobel(gray_image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray_image, cv2.CV_64F, 0, 1, ksize=3)
        absx = cv2.convertScaleAbs(sobelx)
        absy = cv2.convertScaleAbs(sobely)
        sobel_response = cv2.addWeighted(absx, 0.5, absy, 0.5, 0)
        return sobel_response


    def __getitem__(self, idx):
        what_image_to_disturb =[]
        # what_image_to_disturb = ['support']
        # what_image_to_disturb = ['query']
        # what_image_to_disturb = ['support','query']

        idx %= len(self.img_metadata)  # for testing, as n_images < 1000
        # query_name, support_names, class_sample = self.sample_episode(idx)
        # if self.split == 'trn':
        #     query_name, support_names, class_sample = self.sample_episode_random_shot(idx)
        # else: # val的时候，query和support是不同的样本
        #     query_name, support_names, class_sample = self.sample_episode(idx)
        
        query_name, support_names, class_sample = self.sample_episode(idx)
        
        
        
        # fg_bg_embeddings = self.fg_bg_embeddings[class_sample]
        text_embedding = self.text_embedding[class_sample]
        voice_embedding = self.audio_embedding[class_sample]
        
        # query_languagebind_feats = self.cache_feats[query_name].squeeze(0)
        # support_languagebind_feats = torch.cat([self.cache_feats[name] for name in support_names],dim=0)
        

        # (
        #     query_img,
        #     query_cmask,
        #     support_imgs,
        #     support_cmasks,
        #     org_qry_imsize,
        # ) = self.load_frame(query_name, support_names)
        
        # query_img, query_cmask, support_imgs, support_cmasks, org_qry_imsize, query_sam_proposal, support_sam_proposals, query_sam_feat, support_sam_feats = self.load_frame(query_name, support_names)
        # query_img, query_cmask, support_imgs, support_cmasks, org_qry_imsize, query_sam_proposal, support_sam_proposals, query_sam_feat, support_sam_feats, query_languagebind_feats, support_languagebind_feats = self.load_frame(query_name, support_names)
        
        
        # query_img, query_cmask, support_imgs, support_cmasks, org_qry_imsize, query_sam_proposal, query_sam_feat, support_sam_feats, query_sam_feat_each_proposal, support_sam_feat_each_proposal, query_languagebind_feats_each_proposal, support_languagebind_feats_each_proposal = self.load_frame(query_name, support_names)
        
        query_img, query_cmask, support_imgs, support_cmasks, org_qry_imsize, query_sam_proposal,support_sam_proposals, query_sam_feat_low0123, query_sam_feat_last, support_sam_feats_last, query_sam_feat_each_proposal,support_sam_feat_each_proposal, query_languagebind_feats_each_proposal, support_languagebind_feats_each_proposal, query_sam_proposal_is_padding, support_sam_proposal_is_padding  = self.load_frame(query_name, support_names)
      
        query_sam_proposal = torch.nn.functional.interpolate(query_sam_proposal.unsqueeze(0).float(),size=(128,128),mode='nearest').squeeze()

        if 'query' in what_image_to_disturb:
            query_img = self.disturb_image(query_img)
        if 'support' in what_image_to_disturb:
            support_imgs = [self.disturb_image(support_img) for support_img in support_imgs]


        # query_img = self.transform(query_img)
        _tmp = self.transform(image=query_img,mask=query_cmask)
        query_img = _tmp['image']




        _query_img = cv2.resize(cv2.cvtColor(visualizer.to_numpy(query_img,'img'), cv2.COLOR_RGB2BGR), (256, 256))
        _canny = np.asarray(cv2.Canny(_query_img, 100, 200), dtype=np.float32)/255
        _sobel = np.asarray(self.get_sobel_response(_query_img), dtype=np.float32)/255
        _gabor = np.asarray(self.get_gabor_response(_query_img), dtype=np.float32)
        edge = np.stack([_canny,_sobel,_gabor],axis=0)




        query_cmask = _tmp['mask']
        if not self.use_original_imgsize:
            query_cmask = F.interpolate(
                query_cmask.unsqueeze(0).unsqueeze(0).float(),
                query_img.size()[-2:],
                mode='nearest',
            ).squeeze()

        ## TODO: add the current image to the support set

        if self.load_base_clabel:
            query_mask_c_0_to_21_ignore_novel = self.convert_to_mask_c_0_to_21_ignore_novel(
                query_cmask.clone()
            )  # 是从语义分割标注中忽略的novel class，0-21，0是背景，1-20是base class， 和FSS的label不一样，区别在于+-1

        query_mask, query_ignore_idx = self.extract_ignore_idx(
            query_cmask.float(), class_sample
        )

        # support_imgs = torch.stack(
        #     [self.transform(support_img) for support_img in support_imgs]
        # )

        _tmp = [self.transform(image=support_img, mask=support_cmask) for support_img,
                support_cmask in zip(support_imgs, support_cmasks)]
        support_imgs = torch.stack([item['image'] for item in _tmp])
        support_cmasks = torch.stack([item['mask'] for item in _tmp])
        

        support_masks = []
        support_ignore_idxs = []
        support_masks_c_0_to_21_ignore_novel_lists = []
        for scmask in support_cmasks:
            scmask = F.interpolate(
                scmask.unsqueeze(0).unsqueeze(0).float(),
                support_imgs.size()[-2:],
                mode='nearest',
            ).squeeze()

            
            if self.load_base_clabel:
                support_mask_c_0_to_21_ignore_novel = (
                    self.convert_to_mask_c_0_to_21_ignore_novel(scmask.clone())
                )

                support_masks_c_0_to_21_ignore_novel_lists.append(
                    support_mask_c_0_to_21_ignore_novel
                )

            support_mask, support_ignore_idx = self.extract_ignore_idx(
                scmask, class_sample
            )


            ### here add noise to the support mask, or perform mask2box
            # support_mask = self.mask2box(support_mask.numpy())
            # support_mask = self.disturb_mask(support_mask.numpy())
            # support_mask = torch.from_numpy(support_mask).float()

            # support_mask = torch.ones_like(support_mask)


            support_masks.append(support_mask)
            support_ignore_idxs.append(support_ignore_idx)

        support_masks = torch.stack(support_masks)
        support_ignore_idxs = torch.stack(support_ignore_idxs)
        
        
        support_mask_proposal_correspondence = compute_proposal_match_matrix(support_masks, support_sam_proposals, ratio_threshold=0.5)
        
        if self.load_base_clabel:
            support_masks_c_0_to_21_ignore_novel = torch.stack(
                support_masks_c_0_to_21_ignore_novel_lists
            )

        # batch = {'query_img': query_img,
        #          'query_mask': query_mask,
        #          'query_name': query_name,
        #          'query_ignore_idx': query_ignore_idx,

        #          'org_query_imsize': org_qry_imsize,

        #          'support_imgs': support_imgs,
        #          'support_masks': support_masks,
        #          'support_names': support_names,
        #          'support_ignore_idxs': support_ignore_idxs,

        #          'class_id': torch.tensor(class_sample)}
        if self.load_base_clabel:
            batch = {
                'query_img': query_img,
                'query_mask': query_mask,
                'query_name': query_name,
                'query_ignore_idx': query_ignore_idx,
                'query_path': os.path.join(self.img_path, query_name) + '.jpg',
                'org_query_imsize': org_qry_imsize,
                'support_imgs': support_imgs,
                'support_masks': support_masks,
                'support_names': support_names,
                'support_ignore_idxs': support_ignore_idxs,
                'class_id': torch.tensor(class_sample),
                # 'ex_paths': ex_paths,
                # 'ex_images': ex_images,
                "query_mask_c_0_to_21_ignore_novel": query_mask_c_0_to_21_ignore_novel,
                "support_masks_c_0_to_21_ignore_novel": support_masks_c_0_to_21_ignore_novel,
            }
        else:
        
        
        #  query_sam_proposal, query_sam_feat_low0123, query_sam_feat_last, support_sam_feats_last
        
            batch = {
                'query_img': query_img,
                'query_mask': query_mask,
                'query_name': query_name,
                'query_ignore_idx': query_ignore_idx,
                'query_path': os.path.join(self.img_path, query_name) + '.jpg',
                'org_query_imsize': org_qry_imsize,
                'support_imgs': support_imgs,
                'support_masks': support_masks,
                'support_names': support_names,
                'support_paths': [os.path.join(self.img_path, name) + '.jpg' for name in support_names],
                'support_ignore_idxs': support_ignore_idxs,
                'class_id': torch.tensor(class_sample),
                # 'ex_paths': ex_paths,
                # 'ex_images': ex_images,
                # "fg_name": self.classes[class_sample],
                # "possible_bg_names": self.fg_bg_classes[self.classes[class_sample]],
                "edge": torch.tensor(edge),
                # "fg_bg_embeddings": fg_bg_embeddings,
                # "query_languagebind_feats": query_languagebind_feats,
                # "support_languagebind_feats": support_languagebind_feats,
                "text_embedding": text_embedding,
                # "query_sam_proposal": query_sam_proposal,
                # "support_sam_proposals": support_sam_proposals,
                # "query_sam_feat": query_sam_feat,
                # "support_sam_feats": support_sam_feats,
                "query_sam_proposal": query_sam_proposal,
                "query_sam_feat_low0123": query_sam_feat_low0123,
                "query_sam_feat_last": query_sam_feat_last,
                "support_sam_feats_last": support_sam_feats_last,
                "query_sam_feat_each_proposal": query_sam_feat_each_proposal,
                "support_sam_feat_each_proposal": support_sam_feat_each_proposal,
                "query_languagebind_feats_each_proposal": query_languagebind_feats_each_proposal,
                "support_languagebind_feats_each_proposal": support_languagebind_feats_each_proposal,
                "voice_embedding": voice_embedding,
                "query_sam_proposal_is_padding": query_sam_proposal_is_padding,
                "support_sam_proposal_is_padding": support_sam_proposal_is_padding,
                "support_mask_proposal_correspondence": support_mask_proposal_correspondence,
            }
            
            
            for k,v in batch.items():
                if isinstance(v,torch.Tensor):
                    if torch.isnan(v).any():
                        print("nan in ",k)
                        # print(v)
                        # exit()
            
            
            
            # print("fg", len(batch['fg_names']))
            # print(batch['fg_names'])
            # print("bg",len(batch['possible_bg_names']))
            # print(batch['possible_bg_names'])
        return batch

    def extract_ignore_idx(self, mask, class_id):
        boundary = (mask / 255).floor()
        mask[mask != class_id + 1] = 0
        mask[mask == class_id + 1] = 1

        return mask, boundary

    # def load_frame(self, query_name, support_names):

    #     if not self.if_predload:
    #         query_img = self.read_img(query_name)
    #         query_mask = self.read_mask(query_name)
    #         support_imgs = [self.read_img(name) for name in support_names]
    #         support_masks = [self.read_mask(name) for name in support_names]
    #     else:
    #         query_img = self.preloadings[query_name]['img']
    #         query_mask = self.preloadings[query_name]['mask']
    #         support_imgs = [self.preloadings[name]['img'] for name in support_names]
    #         support_masks = [self.preloadings[name]['mask'] for name in support_names]
    #     org_qry_imsize = query_img.size
    #     return query_img, query_mask, support_imgs, support_masks, org_qry_imsize




    # def load_frame(self, query_name, support_names):

    #     if not self.if_predload:
    #         # query_img = self.read_img(query_name)
    #         query_img = self.read_img(query_name, self.query_type)
            
    #         query_mask = self.read_mask(query_name)
    #         # support_imgs = [self.read_img(name) for name in support_names]
    #         support_imgs = [self.read_img(name, self.support_type) for name in support_names]
            
    #         support_masks = [self.read_mask(name) for name in support_names]
            
            
    #     else:
    #         query_img = self.preloadings[query_name]['img']
    #         query_mask = self.preloadings[query_name]['mask']
    #         support_imgs = [self.preloadings[name]['img'] for name in support_names]
    #         support_masks = [self.preloadings[name]['mask'] for name in support_names]
    #     org_qry_imsize = query_img.size
    #     return query_img, query_mask, support_imgs, support_masks, org_qry_imsize
    
    def pooling_sam_feats_with_sam_proposals(self, sam_feat, sam_proposal):
        if len(sam_proposal) == 0:
            pass
        else:
            for anno in sam_proposal:
                mask = mask_utils.decode(ann['segmentation'])
    
    
    

    def padding_with_attention_mask(self, item, goal_length):
        if item.size(0) > goal_length:
            # Truncate if longer than goal_length
            padded_item = item[:goal_length]
            attention_mask = torch.zeros(goal_length).bool()
        else:
            # Pad if shorter than goal_length
            padding_length = goal_length - item.size(0)
            padded_item = torch.cat([item, torch.zeros(padding_length, item.size(1))], dim=0)
            attention_mask = torch.cat([torch.zeros(item.size(0)), torch.ones(padding_length)], dim=0).bool()
        return padded_item, attention_mask
        
        return padded_item, attention_mask
    def load_frame(self, query_name, support_names):
        
        # print_time = True 
        print_time = False
        
        
        
        if self.query_type == "random":
            query_type = np.random.choice(["natural","tir"])
        else:
            query_type = self.query_type
        if self.support_type == "random":
            support_type = np.random.choice(["natural","tir"])
        else:
            support_type = self.support_type
        
        start_time = time.time()
        query_img = self.read_img(query_name, query_type)
        query_mask = self.read_mask(query_name)
        org_qry_imsize = query_img.shape[:2]
        
        support_imgs = [self.read_img(name, support_type) for name in support_names]
        support_masks = [self.read_mask(name) for name in support_names]
        if print_time:
            print("load image time: ", time.time() - start_time)
        
        start_time = time.time()
        query_sam_proposal, query_sam_proposal_is_padding = self.read_sam_proposal(query_name, query_type)
        tmp = [self.read_sam_proposal(name, support_type) for name in support_names]
        support_sam_proposals = torch.stack([item[0] for item in tmp])
        support_sam_proposal_is_padding = torch.stack([item[1] for item in tmp])
        if print_time:
            print("load sam proposal time: ", time.time() - start_time)
        
        
        
        start_time = time.time()
        query_sam_feat_last, query_sam_feat_low0123 = self.read_query_sam_feat(query_name, query_type)
        support_sam_feats_last = torch.stack([self.read_support_sam_feat(name, support_type)for name in support_names])
        if print_time:
            print("load sam feature time: ", time.time() - start_time)
    
     
        # padding or truncate to goal length
        start_time = time.time()
        goal_length = 64
        query_sam_feat_each_proposal = self.read_proposal_sam_feat(query_name, query_type)
        query_sam_feat_each_proposal, _ = self.padding_with_attention_mask(query_sam_feat_each_proposal, goal_length)
        

        support_sam_feat_each_proposal = [self.read_proposal_sam_feat(name, support_type) for name in support_names]
        tmp   = [self.padding_with_attention_mask(item, goal_length) for item in support_sam_feat_each_proposal]
        support_sam_feat_each_proposal = torch.stack([item[0] for item in tmp])
        # _ = torch.stack([item[1] for item in tmp])
        if print_time:
            print("load sam_feat_each_proposal time: ", time.time() - start_time)
        

        start_time = time.time()        
        query_languagebind_feats_each_proposal = self.read_proposal_lb_feat(query_name, query_type)
        query_languagebind_feats_each_proposal, _ = self.padding_with_attention_mask(query_languagebind_feats_each_proposal, goal_length)
        
        support_languagebind_feats_each_proposal = [self.read_proposal_lb_feat(name, support_type) for name in support_names]
        tmp = [self.padding_with_attention_mask(item, goal_length) for item in support_languagebind_feats_each_proposal]
        support_languagebind_feats_each_proposal = torch.stack([item[0] for item in tmp])
        # support_languagebind_feats_each_proposal_mask = torch.stack([item[1] for item in tmp])
        

        if print_time:
            print("load languagebind_feats_each_proposal time: ", time.time() - start_time)
        
        # exit()
         
                                
        
        return query_img, query_mask, support_imgs, support_masks, org_qry_imsize, query_sam_proposal, support_sam_proposals, query_sam_feat_low0123, query_sam_feat_last, support_sam_feats_last, query_sam_feat_each_proposal, support_sam_feat_each_proposal, query_languagebind_feats_each_proposal, support_languagebind_feats_each_proposal, query_sam_proposal_is_padding, support_sam_proposal_is_padding
    
    
    
    def read_sam_proposal(self, img_name, img_type):
        # if img_type == "natural":
        #     proposal_dirpath = self.img_path.replace('JPEGImages', 'rgb_cache/sam_proposals_vit_h')
        # elif img_type == "tir":
        #     proposal_dirpath = self.img_path.replace('JPEGImages', 'tir_cache/sam_proposals_vit_h')
        # _path = os.path.join(proposal_dirpath, img_name + '.json')
        # if not os.path.exists(_path):
        #     print("Warning: {} not exists".format(_path))
        #     print("Use the default proposal")
        #     _path = os.path.join(proposal_dirpath, os.listdir(proposal_dirpath)[0])

        # with open(_path, 'r') as f:
        #     sam_proposal = json.load(f)
            
        # # return sam_proposal
        # all_m = []
        # for ann in sorted(sam_proposal, key=(lambda x: x['area']), reverse=True):
        #     m = mask_utils.decode(ann['segmentation'])
        #     all_m.append(torch.tensor(m))
        
        # # padding or truncate to goal length
        # goal_length = 64
        # if len(all_m) > goal_length:
        #     all_m = all_m[:goal_length]
        #     padding_mask = torch.zeros(goal_length, dtype=torch.bool)
        # else:
        #     padding_length = goal_length - len(all_m)
        #     for i in range(padding_length):
        #         all_m.append(torch.zeros_like(all_m[0]))
        #     padding_mask = torch.cat([torch.zeros(len(all_m) - padding_length, dtype=torch.bool), 
        #                             torch.ones(padding_length, dtype=torch.bool)])
        # all_m = F.interpolate(torch.stack(all_m).unsqueeze(0).float(),size=(128,128),mode='nearest').squeeze(0)    
        # return all_m, padding_mask
        if img_type == "natural":
            all_m, padding_mask = self.rgb_proposals[img_name]
        elif img_type == "tir":
            all_m, padding_mask = self.tir_proposals[img_name]
        else:
            raise ValueError(f"Invalid image type: {img_type}")
        
        return all_m, padding_mask
        
        
        
            
    
    # def read_query_sam_feat(self, img_name, img_type):
    #     if img_type == "natural":
    #         feat_dirpath = self.img_path.replace('JPEGImages', 'rgb_cache/sam_feats_vit_h_feat_low4_last_npy')
    #     else:
    #         feat_dirpath = self.img_path.replace('JPEGImages', 'tir_cache/sam_feats_vit_h_feat_low4_last_npy')
    #     last_path = os.path.join(feat_dirpath, img_name + '_last.npy')
    #     low0123_path = os.path.join(feat_dirpath, img_name + '_low0123.npy')
    #     last = np.load(last_path)
    #     low0123 = np.load(low0123_path)
    #     return torch.from_numpy(last), torch.from_numpy(low0123)
        
        
 
    # def read_support_sam_feat(self, img_name, img_type):
    #     if img_type == "natural":
    #         feat_dirpath = self.img_path.replace('JPEGImages', 'rgb_cache/sam_feats_vit_h_feat_low4_last_npy')
    #     else:
    #         feat_dirpath = self.img_path.replace('JPEGImages', 'tir_cache/sam_feats_vit_h_feat_low4_last_npy')
    #     last_path = os.path.join(feat_dirpath, img_name + '_last.npy')
    #     # last = np.load(last_path)
    #     return torch.from_numpy(np.load(last_path))
    
    
    
    def read_sam_feat(self, img_name, img_type):
        if img_type == "natural":
            feat_dirpath = self.img_path.replace('JPEGImages', 'rgb_cache/sam_feats_vit_h_feat_low4_last')
        else:
            feat_dirpath = self.img_path.replace('JPEGImages', 'tir_cache/sam_feats_vit_h_feat_low4_last')
        _path = os.path.join(feat_dirpath, img_name + '.pth')
        # print(_path)
        sam_feat = torch.load(_path)
        return sam_feat
    
    
    
    def read_proposal_sam_feat(self, img_name, img_type):
        # if img_type == "natural":
        #     feat_dirpath = self.img_path.replace('JPEGImages', 'rgb_cache/proposal_prototype')
        # else:
        #     feat_dirpath = self.img_path.replace('JPEGImages', 'tir_cache/proposal_prototype')
        # _path = os.path.join(feat_dirpath, img_name + '.pth')
        # # print(_path)
        # proposal_sam_protype = torch.load(_path)
        # return proposal_sam_protype
        if img_type == "natural":
            _ids = self.rgb_sam_proposal_proto_index_dict[img_name]
            proposal_sam_protype = self.rgb_sam_proposal_proto[_ids]
        elif img_type == "tir":
            _ids = self.tir_sam_proposal_proto_index_dict[img_name]
            proposal_sam_protype = self.tir_sam_proposal_proto[_ids]
        else:
            raise ValueError(f"Invalid image type: {img_type}")
        return proposal_sam_protype

    
    
    def read_proposal_lb_feat(self, img_name, img_type):
        # if img_type == "natural":
        #     feat_dirpath = self.img_path.replace('JPEGImages', 'rgb_cache/proposals_lb_emb')
        # else:
        #     feat_dirpath = self.img_path.replace('JPEGImages', 'tir_cache/proposals_lb_emb')
        # _path = os.path.join(feat_dirpath, img_name + '.pth')
        # # print(_path)
        # item = torch.load(_path)
        # return item
        if img_type == "natural":
            _ids = self.rgb_lb_proposal_proto_index_dict[img_name]
            item = self.rgb_lb_proposal_proto[_ids]
        elif img_type == "tir":
            _ids = self.tir_lb_proposal_proto_index_dict[img_name]
            item = self.tir_lb_proposal_proto[_ids]
        else:
            raise ValueError(f"Invalid image type: {img_type}")
        return item


    # def read_mask(self, img_name):
    #     r"""Return segmentation mask in PIL Image"""
    #     mask = torch.tensor(
    #         np.array(Image.open(os.path.join(self.ann_path, img_name) + '.png'))
    #     )
    #     return mask

    def read_mask(self, img_name):
        r"""Return segmentation mask in PIL Image"""
        mask = np.array(Image.open(os.path.join(self.ann_path, img_name) + '.png'))
        return mask
    

    # def read_img(self, img_name):
    #     r"""Return RGB image in PIL Image"""
    #     return Image.open(os.path.join(self.img_path, img_name) + '.jpg')

    # def read_img(self, img_name):
    #     r"""Return RGB image in cv2"""
    #     # return np.asarray(Image.open(os.path.join(self.img_path, img_name) + '.jpg'))
    #     return cv2.cvtColor(cv2.imread(os.path.join(self.img_path, img_name) + '.jpg'), cv2.COLOR_BGR2RGB)

    def read_img(self, img_name, img_type):
        r"""Return RGB image in cv2"""
        # return np.asarray(Image.open(os.path.join(self.img_path, img_name) + '.jpg'))
        img_path = self.get_img_path(img_name, img_type)
        # print(img_path)
        return cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        # return cv2.cvtColor(cv2.imread(os.path.join(self.img_path, img_name) + '.jpg'), cv2.COLOR_BGR2RGB)



    def sample_episode_random_shot(self, idx):
        query_name, class_sample = self.img_metadata[idx]

        support_names = []
        # train_real_shot = random.randint(1,5)
        train_real_shot = np.random.choice([1,2,3],p=[0.4,0.3,0.3])
        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(
                self.img_metadata_classwise[class_sample], 1, replace=False
            )[0]
            # if query_name != support_name:
            support_names.append(support_name)
            if len(support_names) == train_real_shot:
                break

        # ## 填充到指定shot
        if len(support_names) < self.shot:
            repeat_support_name = random.choices(support_names,k=self.shot - len(support_names))
            support_names.extend(repeat_support_name)

        return query_name, support_names, class_sample

    def sample_episode(self, idx):
        query_name, class_sample = self.img_metadata[idx]

        support_names = []
        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(
                self.img_metadata_classwise[class_sample], 1, replace=False
            )[0]
            if query_name != support_name:
                support_names.append(support_name)
            if len(support_names) == self.shot:
                break

        return query_name, support_names, class_sample

    def build_class_ids(self):
        nclass_trn = self.nclass // self.nfolds
        class_ids_val = [self.fold * nclass_trn + i for i in range(nclass_trn)]
        class_ids_trn = [x for x in range(self.nclass) if x not in class_ids_val]

        if self.split == 'trn':
            return class_ids_trn
        else:
            return class_ids_val

    
    def build_img_metadata(self):
        def read_metadata(split, fold_id):
            fold_n_metadata = os.path.join(
                './data/splits/pascal/%s/fold%d.txt' % (split, fold_id)
            )
            with open(fold_n_metadata, 'r') as f:
                fold_n_metadata = f.read().split('\n')[:-1]
            fold_n_metadata = [
                [data.split('__')[0], int(data.split('__')[1]) - 1]
                for data in fold_n_metadata
            ]
            return fold_n_metadata

        img_metadata = []
        if (
            self.split == 'trn'
        ):  # For training, read image-metadata of "the other" folds
            for fold_id in range(self.nfolds):
                if fold_id == self.fold:  # Skip validation fold
                    continue
                img_metadata += read_metadata(self.split, fold_id)
        elif (
            self.split == 'val'
        ):  # For validation, read image-metadata of "current" fold
            img_metadata = read_metadata(self.split, self.fold)
        else:
            raise Exception('Undefined split %s: ' % self.split)

        print('Total (%s) images are : %d' % (self.split, len(img_metadata)))

        return img_metadata

    def build_img_metadata_classwise(self):
        img_metadata_classwise = {}
        for class_id in range(self.nclass):
            img_metadata_classwise[class_id] = []

        for img_name, img_class in self.img_metadata:
            img_metadata_classwise[img_class] += [img_name]
        return img_metadata_classwise


if __name__ == '__main__':
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    img_size= 512
    mean=[0.48145466, 0.4578275, 0.40821073]
    std=[0.26862954, 0.26130258, 0.27577711]
    transform = A.Compose([
            A.Resize(height=img_size, width=img_size, p=1.0),
            A.Normalize(mean=mean, std=std), # 输入的是255级别的，normalize用到的mean, std 会乘以max value (255)
            ToTensorV2(),
        ])
    # from torchvision import transforms
    # transform = transforms.Compose(
    #     [
    #         transforms.Resize(size=(512, 512)),
    #         transforms.ToTensor(),
    #         transforms.Normalize([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]),
    #     ]
    # )
    # dataset = DatasetPASCAL('Datasets_HSN', 0, transform, 'trn', 1)
    dataset = DatasetPASCAL(datapath='Datasets_HSN', fold=0, transform=transform, split='trn', shot=1, use_original_imgsize=False, preload=False, support_type="natural",query_type="natural")
    
    # dataset = DatasetPASCAL(datapath='Datasets_HSN', fold=0, transform=transform, split='trn', shot=1, use_original_imgsize=False, preload=False, support_type="natural",query_type="tir")
    
    # dataset = DatasetPASCAL(datapath='Datasets_HSN', fold=0, transform=transform, split='trn', shot=1, use_original_imgsize=False, preload=False, support_type="tir",query_type="natural")
    
    # dataset = DatasetPASCAL(datapath='Datasets_HSN', fold=0, transform=transform, split='trn', shot=1, use_original_imgsize=False, preload=False, support_type="random",query_type="random")
    
    print(len(dataset))
    print(dataset.classes)

    # exit()
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, num_workers=8, pin_memory=False,prefetch_factor=4)

    for batch in tqdm(dataloader):
        print("batch['query_img'].shape)",batch['query_img'].shape)
        print("batch['query_mask'].shape)",batch['query_mask'].shape)
        print("batch['query_name']",batch['query_name'])
        print("batch['support_imgs'].shape)",batch['support_imgs'].shape)
        print("batch['support_masks'].shape)",batch['support_masks'].shape)
        print("batch['support_names']",batch['support_names'])
        print("batch['class_id']",batch['class_id'])
        print("batch['query_path']",batch['query_path'])
        print("batch['support_paths']",batch['support_paths'])
        # print("batch['fg_name']",batch['fg_name'])
        # print("batch['possible_bg_names']",batch['possible_bg_names'])
        print("batch['edge'].shape",batch['edge'].shape)
        print("batch['text_embedding'].shape",batch['text_embedding'].shape)
        print("batch['voice_embedding'].shape",batch['voice_embedding'].shape)
        

        print("batch['query_sam_feat_last'].shape",batch['query_sam_feat_last'].shape)
        print("batch['query_sam_feat_low0123'].shape",batch['query_sam_feat_low0123'].shape)
        print("batch['support_sam_feats_last'].shape",batch['support_sam_feats_last'].shape)
        print("batch['query_sam_proposal'].shape",batch['query_sam_proposal'].shape)    
        

        print("batch['query_sam_feat_each_proposal'].shape",batch['query_sam_feat_each_proposal'].shape)
        print("batch['support_sam_feat_each_proposal'].shape",batch['support_sam_feat_each_proposal'].shape)
        print("batch['query_languagebind_feats_each_proposal'].shape",batch['query_languagebind_feats_each_proposal'].shape)
        print("batch['support_languagebind_feats_each_proposal'].shape",batch['support_languagebind_feats_each_proposal'].shape)
        exit()

