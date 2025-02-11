r""" COCO-20i few-shot semantic segmentation dataset """
import os
import pickle
import json
from torch.utils.data import Dataset
import torch.nn.functional as F
import torch
import PIL.Image as Image
import numpy as np
import cv2
import albumentations as A
import einops
from common.vis import Visualizer
visualizer = Visualizer()
visualizer.initialize(True)
import copy
import random


class DatasetCOCO(Dataset):
    def __init__(self, datapath, fold, transform, split, shot, use_original_imgsize,preload=False):
        self.split = 'val' if split in ['val', 'test'] else 'trn'
        self.fold = fold
        self.nfolds = 4
        self.nclass = 80
        self.benchmark = 'coco'
        if shot == "random":
            self.shot = 3
        else:
            self.shot = shot
        self.split_coco = split if split == 'val2014' else 'train2014'
        self.base_path = os.path.join(datapath, 'COCO2014')
        self.transform = transform
        self.use_original_imgsize = use_original_imgsize

        self.class_ids = self.build_class_ids()
        self.img_metadata_classwise = self.build_img_metadata_classwise()
        self.img_metadata = self.build_img_metadata()

        self.classes = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush', 'banner', 'blanket', 'branch', 'bridge', 'building', 'bush', 'cabinet', 'cage', 'cardboard', 'carpet', 'ceiling', 'tile ceiling', 'cloth', 'clothes', 'clouds', 'counter', 'cupboard', 'curtain', 'desk', 'dirt', 'door', 'fence', 'marble floor', 'floor', 'stone floor', 'tile floor', 'wood floor', 'flower', 'fog', 'food', 'fruit', 'furniture', 'grass', 'gravel', 'ground', 'hill', 'house', 'leaves', 'light', 'mat', 'metal', 'mirror', 'moss', 'mountain', 'mud', 'napkin', 'net', 'paper', 'pavement', 'pillow', 'plant', 'plastic', 'platform', 'playingfield', 'railing', 'railroad', 'river', 'road', 'rock', 'roof', 'rug', 'salad', 'sand', 'sea', 'shelf', 'sky', 'skyscraper', 'snow', 'solid', 'stairs', 'stone', 'straw', 'structural', 'table', 'tent', 'textile', 'towel', 'tree', 'vegetable', 'brick wall', 'concrete wall', 'wall', 'panel wall', 'stone wall', 'tile wall', 'wood wall', 'water', 'waterdrops', 'blind window', 'window', 'wood'][:80]
        
        # _json_path = "data/coco_possible_bg_names.json"
        # with open(_json_path, 'r') as f:
        #     self.fg_bg_classes = json.load(f)






    def __len__(self):
        return len(self.img_metadata) if self.split == 'trn' else 1000

    def mask2box(self, mask):
        # mask: numpy array, 1 is object, 0 is background
        # Returns: new mask with the same size as the input mask, but the bounding box of the object is 1, the rest is 0
        if mask.sum() == 0:
            return mask
        else:
            mask = mask.astype(np.uint8)

            ## perform the all max2box operation
            tmp = mask
            h_axis = np.sum(tmp, axis=1)
            h_ind = np.nonzero(h_axis)
            w_axis = np.sum(tmp, axis=0)
            w_ind = np.nonzero(w_axis)
            box = [h_ind[0][0], h_ind[0][-1], w_ind[0][0],
                   w_ind[0][-1]]  # height0.height1,width0,width1
            new_mask = np.zeros_like(mask)
            new_mask[box[0]:box[1], box[2]:box[3]] = 1

            # # perform the max2box operation for each object
            # contours, hierarchy = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            # new_mask = np.zeros_like(mask)
            # for i in range(len(contours)):
            #     x, y, w, h = cv2.boundingRect(contours[i])
            #     new_mask[y:y+h,x:x+w] = 1

            # ## save the mask and new_mask for debug
            # save_dir = 'logs/debug/mask2box/contours'
            # if not os.path.exists(save_dir):
            #     os.makedirs(save_dir)

            # random_name = str(np.random.randint(100000))

            # cv2.imwrite(os.path.join(save_dir,random_name+'_mask.png'),mask*255)
            # cv2.imwrite(os.path.join(save_dir,random_name+'_new_mask.png'),new_mask*255)
            # print('save mask and new_mask to {}'.format(save_dir))

            return new_mask

    def disturb_mask(self, mask):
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
            kernel_size = np.random.choice([7, 9, 11, 13])
            kernel = np.ones((kernel_size, kernel_size), np.uint8)

            ##  随机选取膨胀和腐蚀的次数
            # dilate_times = np.random.choice([2,3,4])
            # dilate_times = np.random.choice([2,3,4,5])
            dilate_times = np.random.choice([4, 5, 6, 7])

            ## 随机选取膨胀和腐蚀的操作
            dilate_or_erode = np.random.choice([0, 1])

            if dilate_or_erode == 0:
                tmp = cv2.dilate(mask, kernel, iterations=dilate_times)
            else:
                tmp = cv2.erode(mask, kernel, iterations=dilate_times)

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

    def disturb_image(self, image):

        distrub_transform_2 = A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=(-0.5, 0.5), contrast_limit=(-0.5, 0.5), p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.CLAHE(clip_limit=(1, 4), p=0.5),
            A.GaussNoise(var_limit=(40.0, 60.0), mean=0, p=0.5),
            A.MultiplicativeNoise(multiplier=(0.8, 1.2),
                                  elementwise=True, per_channel=True, p=0.5),
        ])

        distrub_transform_3 = A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=(-0.5, 0.5), contrast_limit=(-0.5, 0.5), p=0.5),
            A.HueSaturationValue(
                hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.5),
            A.RandomGamma(gamma_limit=(80, 120), p=0.5),
            A.CLAHE(clip_limit=(1, 4), p=0.5),
            A.GaussNoise(var_limit=(40.0, 60.0), mean=0, p=0.5),
            A.MultiplicativeNoise(multiplier=(0.8, 1.2),
                                  elementwise=True, per_channel=True, p=0.5),
            A.RGBShift(r_shift_limit=15, g_shift_limit=15,
                       b_shift_limit=15, p=0.2),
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


    # def get_coarse_mask(self,gt_mask):
    #     gt_mask_ = copy.deepcopy(gt_mask).astype(np.uint8)
    #     # print('probability_map',probability_map.shape,probability_map.max(),probability_map.min(),probability_map.dtype)
    #     # exit()
    #     coarse_masks = []
    #     for i in range(8):
    #         if random.random() < -0.2:
    #             probability_map = modify_boundary(gt_mask_,regional_sample_rate=0.1, sample_rate=0.1, move_rate=0.1, iou_target = 0.6)
    #         else:
    #             probability_map = gt_mask_

    #         if random.random() < 0.95:
    #             probability_map = generate_soft_probability_map(probability_map,erode_prob=0.3, dilate_prob=0.3, patch_drop_prob=0.2, patch_size_ratio=0.1)
    #         coarse_masks.append(probability_map)
        
        
    #     coarse_masks = np.stack(coarse_masks, axis=0)
    #     return coarse_masks


    def __getitem__(self, idx):

        what_image_to_disturb = []
        # what_image_to_disturb = ['support']
        # what_image_to_disturb = ['query']
        # what_image_to_disturb = ['support','query']

        # ignores idx during training & testing and perform uniform sampling over object classes to form an episode
        # (due to the large size of the COCO dataset)
        # query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize = self.load_frame()
        query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize = self.load_frame(idx)


        # if self.split == 'trn':
        #     query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize = self.load_frame_randomshot(idx)
        # else:
        #     query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize = self.load_frame(idx)




        if 'query' in what_image_to_disturb:
            query_img = self.disturb_image(query_img)
        if 'support' in what_image_to_disturb:
            support_imgs = [self.disturb_image(support_img) for support_img in support_imgs]

        # print("before padding",len(support_imgs))
        if len(support_imgs) < self.shot: ## 如果小于5个support，那么复制，直到5个。随机选择已有的进行复制
            repeat_times = self.shot - len(support_imgs)
            selected_idx = np.random.choice(range(len(support_imgs)),repeat_times)
            for _idx in selected_idx:
                support_imgs.append(support_imgs[_idx])
                # support_cmasks.append(support_cmasks[idx])
                support_masks.append(support_masks[_idx])
                support_names.append(support_names[_idx])
        # print("after padding",len(support_imgs))
        


        # query_img = self.transform(query_img)
        _tmp = self.transform(image=query_img, mask=query_mask)
        query_img = _tmp['image']

        # _query_img = cv2.resize(cv2.cvtColor(visualizer.to_numpy(query_img,'img'), cv2.COLOR_RGB2BGR), (256, 256))
        # _canny = np.asarray(cv2.Canny(_query_img, 100, 200), dtype=np.float32)/255
        # _sobel = np.asarray(self.get_sobel_response(_query_img), dtype=np.float32)/255
        # _gabor = np.asarray(self.get_gabor_response(_query_img), dtype=np.float32)
        # edge = np.stack([_canny,_sobel,_gabor],axis=0)


        edge = ()
        # for scale in [512,256,128,64]:
        for scale in [64,128,256,512]:
            _query_img = cv2.resize(cv2.cvtColor(visualizer.to_numpy(query_img,'img'), cv2.COLOR_RGB2BGR), (scale, scale))
            _canny = np.asarray(cv2.Canny(_query_img, 100, 200), dtype=np.float32)/255
            _sobel = np.asarray(self.get_sobel_response(_query_img), dtype=np.float32)/255
            _gabor = np.asarray(self.get_gabor_response(_query_img), dtype=np.float32)
            tmp = np.stack([_canny,_sobel,_gabor],axis=0)
            edge += (tmp,)


        query_mask = _tmp['mask']

        query_mask = query_mask.float()
        if not self.use_original_imgsize:
            query_mask = F.interpolate(query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode='nearest').squeeze()


        # support_imgs = torch.stack([self.transform(support_img) for support_img in support_imgs])
        _tmp = [self.transform(image=support_img, mask=support_mask) for support_img,
                support_mask in zip(support_imgs, support_masks)]
        support_imgs = torch.stack([item['image'] for item in _tmp])
        support_masks = [item['mask'] for item in _tmp]
        
        for midx, smask in enumerate(support_masks):
            support_masks[midx] = F.interpolate(smask.unsqueeze(0).unsqueeze(0).float(), support_imgs.size()[-2:], mode='nearest').squeeze()


            # support_masks[midx] = self.mask2box(support_masks[midx].numpy())
            # support_masks[midx] = self.disturb_mask(support_masks[midx].numpy())
            # support_masks[midx] = torch.from_numpy(support_masks[midx]).float()
            # support_masks[midx] = torch.ones_like(support_masks[midx])
            # support_masks[midx] = torch.zeros_like(support_masks[midx])


        support_masks = torch.stack(support_masks)

        batch = {'query_img': query_img,
                 'query_mask': query_mask,
                 'query_name': query_name,
                 'query_path': os.path.join(self.base_path, query_name),

                 'org_query_imsize': org_qry_imsize,

                 'support_imgs': support_imgs,
                 'support_masks': support_masks,
                 'support_names': support_names,
                 'support_paths': [os.path.join(self.base_path, name) for name in support_names],
                 'class_id': torch.tensor(class_sample),

                #  'fg_name': self.classes[class_sample],
                #  'possible_bg_names': self.fg_bg_classes[self.classes[class_sample]],
                # "edge": torch.tensor(edge),
                    "edge_64": torch.tensor(edge[0]),
                    "edge_128": torch.tensor(edge[1]),
                    "edge_256": torch.tensor(edge[2]),
                    "edge_512": torch.tensor(edge[3]),
                    "query_ignore_idx":torch.zeros_like(query_mask),
                 }


        return batch

    def build_class_ids(self):
        nclass_trn = self.nclass // self.nfolds
        class_ids_val = [self.fold + self.nfolds * v for v in range(nclass_trn)]
        class_ids_trn = [x for x in range(self.nclass) if x not in class_ids_val]
        class_ids = class_ids_trn if self.split == 'trn' else class_ids_val

        return class_ids

    def build_img_metadata_classwise(self):
        with open('./data/splits/coco/%s/fold%d.pkl' % (self.split, self.fold), 'rb') as f:
            img_metadata_classwise = pickle.load(f)
        return img_metadata_classwise

    def build_img_metadata(self):
        img_metadata = []
        for k in self.img_metadata_classwise.keys():
            img_metadata += self.img_metadata_classwise[k]
        return sorted(list(set(img_metadata)))

    # def read_mask(self, name):
    #     mask_path = os.path.join(self.base_path, 'annotations', name)
    #     mask = torch.tensor(np.array(Image.open(mask_path[:mask_path.index('.jpg')] + '.png')))
    #     return mask

    def read_mask(self, name):
        mask_path = os.path.join(self.base_path, 'annotations', name)
        mask = np.array(Image.open(mask_path[:mask_path.index('.jpg')] + '.png'))
        # mask = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        return mask
    

    def load_frame(self,idx):

        ## idx 是0- len(dataset)-1, 为了确保每个类别都被采样到。 因此class_sample是和idx 有关的

        class_sample = self.class_ids[idx % len(self.class_ids)]
        # class_sample = np.random.choice(self.class_ids, 1, replace=False)[0]
        
        query_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
        # query_img = Image.open(os.path.join(self.base_path, query_name)).convert('RGB')
        query_img = cv2.cvtColor(cv2.imread(os.path.join(self.base_path, query_name)), cv2.COLOR_BGR2RGB)
        # query_img = cv2.resize(query_img, (512, 512))
        query_mask = self.read_mask(query_name)

        org_qry_imsize = query_img.size

        query_mask[query_mask != class_sample + 1] = 0
        query_mask[query_mask == class_sample + 1] = 1

        support_names = []
        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name != support_name: support_names.append(support_name)
            if len(support_names) == self.shot: break

        support_imgs = []
        support_masks = []
        for support_name in support_names:
            # support_imgs.append(Image.open(os.path.join(self.base_path, support_name)).convert('RGB'))
            # support_imgs.append(cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(self.base_path, support_name)), cv2.COLOR_BGR2RGB), (512, 512)))
            support_imgs.append(cv2.cvtColor(cv2.imread(os.path.join(self.base_path, support_name)), cv2.COLOR_BGR2RGB))
            support_mask = self.read_mask(support_name)
            support_mask[support_mask != class_sample + 1] = 0
            support_mask[support_mask == class_sample + 1] = 1
            
            # support_mask = self.mask2box(support_mask)
            # support_mask = self.disturb_mask(support_mask)
            # support_mask = np.ones_like(support_mask)
            # support_mask = np.zeros_like(support_mask)
            
            
            support_masks.append(support_mask)

        return query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize




    def load_frame_randomshot(self,idx):

        ## idx 是0- len(dataset)-1, 为了确保每个类别都被采样到。 因此class_sample是和idx 有关的

        class_sample = self.class_ids[idx % len(self.class_ids)]
        # class_sample = np.random.choice(self.class_ids, 1, replace=False)[0]



        
        query_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
        # query_img = Image.open(os.path.join(self.base_path, query_name)).convert('RGB')
        query_img = cv2.cvtColor(cv2.imread(os.path.join(self.base_path, query_name)), cv2.COLOR_BGR2RGB)
        # query_img = cv2.resize(query_img, (512, 512))
        query_mask = self.read_mask(query_name)

        org_qry_imsize = query_img.size

        query_mask[query_mask != class_sample + 1] = 0
        query_mask[query_mask == class_sample + 1] = 1

        support_names = []

        # train_real_shot = random.randint(1,5)
        train_real_shot = np.random.choice([1,2,3],p=[0.4,0.3,0.3])

        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name != support_name: support_names.append(support_name)
            # if len(support_names) == self.shot: break
            if len(support_names) == train_real_shot: break


        support_imgs = []
        support_masks = []
        for support_name in support_names:
            # support_imgs.append(Image.open(os.path.join(self.base_path, support_name)).convert('RGB'))
            support_imgs.append(cv2.cvtColor(cv2.imread(os.path.join(self.base_path, support_name)), cv2.COLOR_BGR2RGB))
            # support_imgs.append(cv2.resize(cv2.cvtColor(cv2.imread(os.path.join(self.base_path, support_name)), cv2.COLOR_BGR2RGB), (512, 512)))
            support_mask = self.read_mask(support_name)
            support_mask[support_mask != class_sample + 1] = 0
            support_mask[support_mask == class_sample + 1] = 1
            
            # support_mask = self.mask2box(support_mask)
            # support_mask = self.disturb_mask(support_mask)
            # support_mask = np.ones_like(support_mask)
            # support_mask = np.zeros_like(support_mask)
            
            
            support_masks.append(support_mask)

        return query_img, query_mask, support_imgs, support_masks, query_name, support_names, class_sample, org_qry_imsize


