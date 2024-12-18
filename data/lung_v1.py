r""" Chest X-ray few-shot semantic segmentation dataset """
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


class DatasetLungV1(Dataset):
    def __init__(self, datapath, fold, transform, split, shot, num=600,use_original_imgsize=False, preload=False):
        self.split = split
        self.benchmark = 'lung'
        self.shot = shot
        self.num = num

        # self.base_path = os.path.join(datapath, 'LungSegmentation')
        self.base_path = os.path.join(datapath, 'Lung-Segmentation')
        self.img_path = os.path.join(self.base_path, 'CXR_png')
        self.ann_path = os.path.join(self.base_path, 'masks')

        self.categories = ['1']

        self.class_ids = range(0, 1)
        self.img_metadata_classwise = self.build_img_metadata_classwise()

        self.transform = transform

        self.classes = ["lung"]
        _json_path = "data/lung_possible_bg_names.json"
        with open(_json_path, 'r') as f:
            self.fg_bg_classes = json.load(f)

    def __len__(self):
        return self.num
        # return 50

    def __getitem__(self, idx):
        query_name, support_names, class_sample = self.sample_episode(idx)
        query_img, query_mask, support_imgs, support_masks = self.load_frame(query_name, support_names)

        # query_img = self.transform(query_img)
        # query_mask = F.interpolate(query_mask.unsqueeze(0).unsqueeze(0).float(), query_img.size()[-2:], mode='nearest').squeeze()

        _tmp = self.transform(image=query_img,mask=query_mask)
        query_img = _tmp['image']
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

        # return support_imgs, support_masks, query_img, query_mask, class_sample, support_names, query_name

        batch = {'query_img': query_img,
            'query_mask': query_mask,
            'query_name': query_name,

            'support_imgs': support_imgs,
            'support_masks': support_masks,
            'support_names': support_names, 

            'class_id': torch.tensor(class_sample),
            'fg_name': self.classes[class_sample],
            'possible_bg_names': self.fg_bg_classes[self.classes[class_sample]],
            "query_ignore_idx":torch.zeros_like(query_mask)}

        return batch




    def load_frame(self, query_name, support_names):
        query_mask = self.read_mask(query_name)
        support_masks = [self.read_mask(name) for name in support_names]

        # query_id = query_name[:-9] + '.png'
        # query_img = Image.open(os.path.join(self.img_path, os.path.basename(query_id))).convert('RGB')
        query_img_path = query_name.replace('masks', 'CXR_png').replace('_mask', '')
        # query_img = Image.open(query_img_path).convert('RGB')
        query_img  = cv2.cvtColor(cv2.imread(query_img_path), cv2.COLOR_BGR2RGB)
        

        # support_ids = [os.path.basename(name)[:-9] + '.png' for name in support_names]
        # support_names = [os.path.join(self.img_path, sid) for sid in support_ids]


        # ['Datasets_HSN/Lung-Segmentation/masks/CHNCXR_0588_1_mask.png']
        # ['Datasets_HSN/Lung-Segmentation/masks/MCUCXR_0090_0.png']
        # Datasets_HSN/Lung-Segmentation/CXR_png/MCUCXR_0090_0.png

        support_names = [item.replace('masks', 'CXR_png').replace('_mask', '') for item in support_names]

        # support_imgs = [Image.open(name).convert('RGB') for name in support_names]
        support_imgs = [cv2.cvtColor(cv2.imread(name), cv2.COLOR_BGR2RGB) for name in support_names]

        return query_img, query_mask, support_imgs, support_masks

    def read_mask(self, img_name):
        mask = torch.tensor(np.array(Image.open(img_name).convert('L')))
        mask[mask < 128] = 0
        mask[mask >= 128] = 1
        return np.asarray(mask, dtype=np.float32)

    def sample_episode(self, idx):
        class_id = idx % len(self.class_ids)# selecting class uniformly
        class_sample = self.categories[class_id]

        query_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
        support_names = []
        while True:  # keep sampling support set if query == support
            support_name = np.random.choice(self.img_metadata_classwise[class_sample], 1, replace=False)[0]
            if query_name != support_name: support_names.append(support_name)
            if len(support_names) == self.shot: break

        return query_name, support_names, class_id

    def build_img_metadata(self):
        img_metadata = []
        for cat in self.categories:
            os.path.join(self.base_path, cat)
            img_paths = sorted([path for path in glob.glob('%s/*' % os.path.join(self.img_path, cat))])
            for img_path in img_paths:
                if os.path.basename(img_path).split('.')[1] == 'png':
                    img_metadata.append(img_path)
        return img_metadata

    def build_img_metadata_classwise(self):
        img_metadata_classwise = {}
        for cat in self.categories:
            img_metadata_classwise[cat] = []

        for cat in self.categories:
            img_paths = sorted([path for path in glob.glob('%s/*' % self.ann_path)])
            for img_path in img_paths:
                if os.path.basename(img_path).split('.')[1] == 'png':
                    img_metadata_classwise[cat] += [img_path]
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
    dataset = DatasetLungV1('Datasets_HSN', 0, transform, 'test', 1)
    print(len(dataset))
    # exit()
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
    for batch in dataloader:
        # support_imgs, support_masks, query_img, query_mask, class_sample, support_names, query_name = batch
        # print(support_imgs.shape)
        # print(support_masks.shape)
        # print(query_img.shape)
        # print(query_mask.shape)
        # print(class_sample)
        # print(support_names)
        # print(query_name)
        # break
        print(torch.unique(batch['query_mask']))
        print(torch.unique(batch['support_masks']))

        # print(batch['query_img'].shape)
        # print(batch['query_mask'].shape)
        # print(batch['query_name'])
        # print(batch['query_mask'].unique())
        # print(batch['support_imgs'].shape)
        # print(batch['support_masks'].shape)
        # print(batch['support_masks'].unique())
        # print(batch['support_names'])
        # print(batch['class_id'])
        # print(batch['fg_name'])
        # print(batch['possible_bg_names']) # list 在dataloader 中间被transpose 了
    # break