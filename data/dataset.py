r""" Dataloader builder for few-shot semantic segmentation dataset  """
from torchvision import transforms
from torch.utils.data import DataLoader

from data.pascal import DatasetPASCAL
# from data.pascal_random import DatasetPASCAL

from data.coco import DatasetCOCO
# from data.fss import DatasetFSS
from data.deepglobe_v1 import DatasetDeepglobeV1
from data.fss1000_v1 import DatasetFSSV1
from data.lung_v1 import DatasetLungV1
from data.isic_v1 import DatasetISICV1
from data.pascal_all import DatasetPASCAL_All

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

class FSSDataset:
    @classmethod
    def initialize(
        cls, img_size, datapath, use_original_imgsize,preload=False,strong_aug=False,mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711]
    ):

        cls.datasets = {
            'pascal': DatasetPASCAL,
            'coco': DatasetCOCO,
            # 'fss': DatasetFSS,
            'deepglobe': DatasetDeepglobeV1,
            "fss1000": DatasetFSSV1,
            "lung": DatasetLungV1,
            "isic": DatasetISICV1,
            "pascal_all": DatasetPASCAL_All,
        }
        # ## 默认是CLIP 的mean 和 std
        # cls.img_mean = mean
        # cls.img_std = std
        
        # cls.img_mean = [0.48145466, 0.4578275, 0.40821073]
        # cls.img_std = [0.26862954, 0.26130258, 0.27577711]

        cls.img_mean = [0.485, 0.456, 0.406]
        cls.img_std = [0.229, 0.224, 0.225]
        
        
        cls.datapath = datapath
        cls.use_original_imgsize = use_original_imgsize

        # cls.transform = transforms.Compose(
        #     [
        #         transforms.Resize(size=(img_size, img_size)),
        #         transforms.ToTensor(),
        #         transforms.Normalize(cls.img_mean, cls.img_std),
        #     ]
        # )
        # if strong_aug:
        #     print("using strong augmentation")
        #     cls.train_transform = A.Compose([
        #         A.RandomResizedCrop(height=480, width=480, p=1.0),
        #         # A.RandomCrop(height=512, width=512, p=1.0),
        #         A.HorizontalFlip(p=0.2),
        #         A.VerticalFlip(p=0.2),
        #         A.Rotate(limit=(-30, 30), border_mode=cv2.BORDER_REFLECT_101, p=0.2),
        #         A.OneOf([
        #             A.RandomBrightnessContrast(
        #                 brightness_limit=(-0.3, 0.3), contrast_limit=(-0.3, 0.3), p=0.2),
        #             A.RandomGamma(gamma_limit=(80, 120), p=0.2)
        #         ]),
        #         A.OneOf([
        #             A.GaussNoise(var_limit=(10.0, 50.0), mean=0, p=0.2),
        #             A.Blur(blur_limit=3, p=0.2),
        #         ]),
        #         A.OneOf([
        #             A.ShiftScaleRotate(
        #                 shift_limit=0.1, scale_limit=0.2, rotate_limit=45, p=0.2),
        #             # A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.2)
        #             A.OpticalDistortion(distort_limit=0.2, shift_limit=0.2, p=0.2),
        #         ]),
        #         A.OneOf([
        #             A.RGBShift(r_shift_limit=15, g_shift_limit=15, b_shift_limit=15, p=0.2),
        #             A.CLAHE(clip_limit=4.0, p=0.2),
        #             A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.2),
        #         ],p=0.2),
        #         A.Resize(height=img_size, width=img_size, p=1.0),
        #         A.Normalize(mean=cls.img_mean, std=cls.img_std),
        #         ToTensorV2(),
        #     ])
        # else:
        #     cls.train_transform = A.Compose([
        #         A.HorizontalFlip(p=0.2),
        #         A.VerticalFlip(p=0.1),
        #         A.Rotate(limit=(-30, 30), border_mode=cv2.BORDER_REFLECT_101, p=0.2),
        #         A.RandomResizedCrop(img_size, img_size,scale=(0.8, 1.0), ratio=(0.8, 1.2), p=0.2),
        #         A.GaussNoise(var_limit=(10.0, 30.0), mean=0, p=0.1),
        #         A.Resize(height=img_size, width=img_size, p=1.0),
        #         A.Normalize(mean=cls.img_mean, std=cls.img_std),
        #         ToTensorV2(),
        #     ])

        cls.train_transform = A.Compose([
                        A.Resize(height=img_size, width=img_size, p=1.0),
            A.Normalize(mean=cls.img_mean, std=cls.img_std), # 输入的是255级别的，normalize用到的mean, std 会乘以max value (255)
            ToTensorV2(),
        ])

        cls.val_transform = A.Compose([
            A.Resize(height=img_size, width=img_size, p=1.0),
            A.Normalize(mean=cls.img_mean, std=cls.img_std), # 输入的是255级别的，normalize用到的mean, std 会乘以max value (255)
            ToTensorV2(),
        ])

        cls.preload = preload

    @classmethod
    def build_dataloader(cls, benchmark, bsz, nworker, fold, split, shot=1):
        # Force randomness during training for diverse episode combinations
        # Freeze randomness during testing for reproducibility
        shuffle = split == 'trn'
        # shuffle = True

        nworker = nworker if split == 'trn' else 0
        transform = cls.train_transform if split in ['trn', 'ft'] else cls.val_transform

        dataset = cls.datasets[benchmark](
            cls.datapath,
            fold=fold,
            transform=transform,
            split=split,
            shot=shot,
            use_original_imgsize=cls.use_original_imgsize,
            preload=cls.preload,
        )
        # dataloader = DataLoader(
        #     dataset, batch_size=bsz, shuffle=shuffle, num_workers=4,prefetch_factor=2
        # )
        
        dataloader = DataLoader(
            dataset, batch_size=bsz, shuffle=shuffle, num_workers=4, pin_memory=True
        )

        return dataloader
