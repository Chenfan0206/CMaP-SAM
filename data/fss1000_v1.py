r""" FSS-1000 few-shot semantic segmentation dataset """
import os
import glob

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
import random


from common.vis import Visualizer
visualizer = Visualizer()
visualizer.initialize(True)

class DatasetFSSV1(Dataset):
    def __init__(self, datapath, fold, transform, split, shot, num=600,use_original_imgsize=False, preload=False):
        self.split = split
        self.benchmark = 'fss'
        self.shot = shot
        self.num = num

        self.base_path = os.path.join(datapath, 'FSS-1000')

        # Given predefined test split, load randomly generated training/val splits:
        # (reference regarding trn/val/test splits: https://github.com/HKUSTCV/FSS-1000/issues/7))

        if self.split == 'ft':
            with open('./data/splits/fss/%s.txt' % 'test', 'r') as f:
                self.categories = f.read().split('\n')[:-1]
            # follow pervious, sample 1 image for each class on test set
        else:
            with open('./data/splits/fss/%s.txt' % split, 'r') as f:
                self.categories = f.read().split('\n')[:-1]
        self.categories = sorted(self.categories)


        self.classes = [item.replace('_', ' ') for item in self.categories]
        # print(self.classes)
        # exit()
        _json_path = "data/fss1000_possible_bg_names.json"
        with open(_json_path, 'r') as f:
            self.fg_bg_classes = json.load(f)
        # for k,v in self.fg_bg_classes.items():
        #     if len(v) != 20:
        #         print(k, len(v))
        # exit()

    
        self.class_ids = self.build_class_ids()
        self.img_metadata = self.build_img_metadata()

        self.transform = transform

        if self.split == 'ft':
            new_metadata = []
            for i in range(len(self.categories)):
                this_class_idxs = [i + j*240 for j in range(10)]
                new_metadata.append(self.img_metadata[random.choice(this_class_idxs)])
            self.img_metadata = new_metadata
            # for item in self.img_metadata:
            #     print(item)
            # exit()
            self.num = len(self.img_metadata)


    def __len__(self):
        return len(self.img_metadata)
        # return self.num
        # return 50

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
        query_name, support_names, class_sample = self.sample_episode(idx)
        query_img, query_mask, support_imgs, support_masks = self.load_frame(query_name, support_names)


        # query_img = self.transform(query_img)
        # query_mask = F.interpolate(query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode='nearest').squeeze()
        _tmp = self.transform(image=query_img,mask=query_mask)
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

        # support_imgs = torch.stack([self.transform(support_img) for support_img in support_imgs])

        # support_masks_tmp = []
        # for smask in support_masks:
        #     smask = F.interpolate(smask.unsqueeze(0).unsqueeze(0).float(), support_imgs.size()[-2:], mode='nearest').squeeze()
        #     support_masks_tmp.append(smask)
        # support_masks = torch.stack(support_masks_tmp)
        _tmp = [self.transform(image=support_img, mask=support_mask) for support_img, support_mask in zip(support_imgs, support_masks)]

        support_imgs = torch.stack([item['image'] for item in _tmp])
        support_masks = torch.stack([item['mask'] for item in _tmp])

        batch = {'query_img': query_img,
                 'query_mask': query_mask,
                 'query_name': query_name,
                 "query_path": query_name,

                 'support_imgs': support_imgs,
                 'support_masks': support_masks,
                 'support_names': support_names,
                 "support_paths": support_names,

                 'class_id': torch.tensor(class_sample),
                #  'fg_name': self.classes[class_sample],
                #  'fg_name': self.classes[class_sample-760], # train val not generate fg_name
                # 'possible_bg_names': self.fg_bg_classes[self.classes[class_sample]],
                # 'possible_bg_names': self.fg_bg_classes[self.classes[class_sample-760]], # train val not generate fg_name
                "query_ignore_idx":torch.zeros_like(query_mask),
                # "edge": torch.tensor(edge),
                "edge_64": torch.tensor(edge[0]),
                "edge_128": torch.tensor(edge[1]),
                "edge_256": torch.tensor(edge[2]),
                "edge_512": torch.tensor(edge[3]),
                
                
                
                }

        return batch

    def load_frame(self, query_name, support_names):
        # query_img = Image.open(query_name).convert('RGB')
        query_img  = cv2.cvtColor(cv2.imread(query_name), cv2.COLOR_BGR2RGB)
        # support_imgs = [Image.open(name).convert('RGB') for name in support_names]
        support_imgs = [cv2.cvtColor(cv2.imread(name), cv2.COLOR_BGR2RGB) for name in support_names]


        query_id = query_name.split('/')[-1].split('.')[0]
        query_name = os.path.join(os.path.dirname(query_name), query_id) + '.png'
        support_ids = [name.split('/')[-1].split('.')[0] for name in support_names]
        support_names = [os.path.join(os.path.dirname(name), sid) + '.png' for name, sid in zip(support_names, support_ids)]

        query_mask = self.read_mask(query_name)

        qh_i, qw_i = query_img.shape[:2]
        qh_m, qw_m = query_mask.shape[:2]
        if qh_i != qh_m or qw_i != qw_m:
            print('query_img:', query_img.shape, 'query_mask:', query_mask.shape)
            query_mask = cv2.resize(query_mask, (qw_i, qh_i), interpolation=cv2.INTER_NEAREST)


        support_masks = [self.read_mask(name) for name in support_names]
        for idx, (_img, _mask) in enumerate(zip(support_imgs, support_masks)):
            _img_shape = _img.shape
            _mask_shape = _mask.shape
            if _img_shape[0] != _mask_shape[0] or _img_shape[1] != _mask_shape[1]:
                print('support_img:', _img_shape, 'support_mask:', _mask_shape)
                print(support_names[idx])
                _mask = cv2.resize(_mask, (_img_shape[1], _img_shape[0]), interpolation=cv2.INTER_NEAREST)
            support_masks[idx] = _mask

        return query_img, query_mask, support_imgs, support_masks

    def read_mask(self, img_name):
        mask = torch.tensor(np.array(Image.open(img_name).convert('L')))
        mask[mask < 128] = 0
        mask[mask >= 128] = 1
        return np.asarray(mask, dtype=np.float32)

    def sample_episode(self, idx):
        query_name = self.img_metadata[idx] 
        class_sample = self.categories.index(query_name.split('/')[-2])
        if self.split == 'val':
            class_sample += 520
        elif self.split == 'test':
            class_sample += 760
        elif self.split == 'ft':
            class_sample += 760

        support_names = []
        if self.split != 'ft':
            while True:  # keep sampling support set if query == support
                support_name = np.random.choice(range(1, 11), 1, replace=False)[0]
                support_name = os.path.join(os.path.dirname(query_name), str(support_name)) + '.jpg'
                if query_name != support_name: support_names.append(support_name)
                if len(support_names) == self.shot: break
        else:
            while True: 
                # support_name = np.random.choice(range(1, 11), 1, replace=False)[0]
                # support_name = os.path.join(os.path.dirname(query_name), str(support_name)) + '.jpg'
                support_name = query_name
                support_names.append(support_name)
                if len(support_names) == self.shot: break


        return query_name, support_names, class_sample

    def build_class_ids(self):
        if self.split == 'trn':
            class_ids = range(0, 520)
        elif self.split == 'val':
            class_ids = range(520, 760)
        elif self.split == 'test':
            class_ids = range(760, 1000)
        elif self.split == 'ft':
            class_ids = range(760, 1000)
        return class_ids

    # def build_img_metadata(self):
    #     img_metadata = []
    #     for cat in self.categories:
    #         img_paths = sorted([path for path in glob.glob('%s/*' % os.path.join(self.base_path, cat))])
    #         for img_path in img_paths:
    #             if os.path.basename(img_path).split('.')[1] == 'jpg':
    #                 img_metadata.append(img_path)
    #     return img_metadata
    
    def build_img_metadata(self):
        img_metadata = []

        img_metadata_class_wise = {}
        for cat in self.categories:
            img_metadata_this_cat = []
            img_paths = sorted([path for path in glob.glob('%s/*' % os.path.join(self.base_path, cat))])
            for img_path in img_paths:
                if os.path.basename(img_path).split('.')[1] == 'jpg':
                    # img_metadata.append(img_path)
                    img_metadata_this_cat.append(img_path)
            img_metadata_class_wise[cat] = img_metadata_this_cat
        
        # for k,v in img_metadata_class_wise.items():
        #     print(k, len(v))
        #     assert len(v) == len(img_metadata_class_wise[self.categories[0]]), "{}_{}".format(k, len(v))
        
        # exit()

        for i in range(len(img_metadata_class_wise[self.categories[0]])):
            for cat in self.categories:
                img_metadata.append(img_metadata_class_wise[cat][i])
        
        return img_metadata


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
    dataset = DatasetFSSV1('Datasets_HSN', 0, transform, 'test', 1)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
    for batch in dataloader:
        print(batch['query_img'].shape)
        print(batch['query_mask'].shape)
        print(batch['query_name'])
        print(batch['query_mask'].unique())
        print(batch['support_imgs'].shape)
        print(batch['support_masks'].shape)
        print(batch['support_masks'].unique())
        print(batch['support_names'])
        print(batch['class_id'])
        print(batch['fg_name'])
        print(batch['possible_bg_names']) # list 在dataloader 中间被transpose 了
    # break