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
from common.vis import Visualizer
visualizer = Visualizer()
visualizer.initialize(True)


def compute_proposal_match_matrix(seg_masks, proposals, ratio_threshold=0.5):
    proposal_h, proposal_w = proposals.shape[-2:]
    seg_masks = F.interpolate( seg_masks.unsqueeze(1).float(),size=(proposal_h, proposal_w),mode='nearest').squeeze(1)
    K, H, W = seg_masks.shape
    L = proposals.shape[1]
    seg_masks_flat = seg_masks.reshape(K, -1)  
    proposals_flat = proposals.float().reshape(K, L, -1)  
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




        self.img_metadata_classwise = self.build_img_metadata_classwise()
        self.if_predload = False


        if self.if_predload:
            self.preload()

        self.load_base_clabel = False
        self.classes =  ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']
        

        

    def get_img_path(self, img_name, img_type):
        if img_type == "natural":
            return os.path.join(self.img_path, img_name + '.jpg')
        elif img_type == "tir":
            return os.path.join(self.img_path.replace('JPEGImages', 'JPEGImages-tir_00'), img_name + '.jpg')
        elif img_type == "random":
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
        idx %= len(self.img_metadata)  
        query_name, support_names, class_sample = self.sample_episode(idx)
        (
            query_img,
            query_cmask,
            support_imgs,
            support_cmasks,
            org_qry_imsize,
        ) = self.load_frame(query_name, support_names)
        
        _tmp = self.transform(image=query_img,mask=query_cmask)
        query_img = _tmp['image']


        edge = ()
        for scale in [64,128,256,512]:
            _query_img = cv2.resize(cv2.cvtColor(visualizer.to_numpy(query_img,'img'), cv2.COLOR_RGB2BGR), (scale, scale))
            _canny = np.asarray(cv2.Canny(_query_img, 100, 200), dtype=np.float32)/255
            _sobel = np.asarray(self.get_sobel_response(_query_img), dtype=np.float32)/255
            _gabor = np.asarray(self.get_gabor_response(_query_img), dtype=np.float32)
            tmp = np.stack([_canny,_sobel,_gabor],axis=0)
            edge += (tmp,)
        



        query_cmask = _tmp['mask']
        if not self.use_original_imgsize:
            query_cmask = F.interpolate(
                query_cmask.unsqueeze(0).unsqueeze(0).float(),
                query_img.size()[-2:],
                mode='nearest',
            ).squeeze()

        ## TODO: add the current image to the support set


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

            

            support_mask, support_ignore_idx = self.extract_ignore_idx(
                scmask, class_sample
            )



            support_masks.append(support_mask)
            support_ignore_idxs.append(support_ignore_idx)

        support_masks = torch.stack(support_masks)
        support_ignore_idxs = torch.stack(support_ignore_idxs)
        
        
        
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
            "edge_64": torch.tensor(edge[0]),
            "edge_128": torch.tensor(edge[1]),
            "edge_256": torch.tensor(edge[2]),
            "edge_512": torch.tensor(edge[3]),
            
            
            }
            
    
        return batch

    def extract_ignore_idx(self, mask, class_id):
        boundary = (mask / 255).floor()
        mask[mask != class_id + 1] = 0
        mask[mask == class_id + 1] = 1

        return mask, boundary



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
    
    
    def load_dino_feat(self, query_name, support_names):
        query_dino_path = "Datasets_HSN/VOC2012/rgb_dino_features/{}.pth".format(query_name)
        query_dino_feat = torch.load(query_dino_path)
        support_dino_paths = ["Datasets_HSN/VOC2012/rgb_dino_features/{}.pth".format(name) for name in support_names]
        support_dino_feats = [torch.load(path) for path in support_dino_paths]
        support_dino_feats = torch.stack(support_dino_feats)
        return query_dino_feat, support_dino_feats
        
   
    def load_frame(self, query_name, support_names):
                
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
        
        return query_img, query_mask, support_imgs, support_masks, org_qry_imsize
   

    def read_mask(self, img_name):
        r"""Return segmentation mask in PIL Image"""
        mask = np.array(Image.open(os.path.join(self.ann_path, img_name) + '.png'))
        return mask
    


    def read_img(self, img_name, img_type):
        r"""Return RGB image in cv2"""
        img_path = self.get_img_path(img_name, img_type)
        return cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)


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

