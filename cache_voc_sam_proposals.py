import os
import sys
import torch
import cv2
from tqdm import tqdm
import numpy as np
from torch.utils.data import Dataset, DataLoader
import albumentations as A 
from albumentations.pytorch import ToTensorV2

def txt_to_list(txt_path):
    with open(txt_path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def find_all_train_val_images():
    train_dir = "data/splits/pascal/trn"
    val_dir = "data/splits/pascal/val"
    
    train_paths = os.listdir(train_dir)
    val_paths = os.listdir(val_dir)
    
    train_paths = [os.path.join(train_dir, path) for path in train_paths]
    val_paths = [os.path.join(val_dir, path) for path in val_paths]
    
    train_images = []
    for path in train_paths:
        train_images.extend(txt_to_list(path))
    
    val_images = []
    for path in val_paths:
        val_images.extend(txt_to_list(path))
    
    all_images_paths = train_images + val_images
    all_images_paths = [item.split('__')[0] for item in all_images_paths]
    all_images_paths = list(set(all_images_paths))
    
    img_dir = "Datasets_HSN/VOC2012/JPEGImages"
    all_images_paths = [os.path.join(img_dir, name + ".jpg") for name in all_images_paths]
    return all_images_paths

class VOCDataset(Dataset):
    img_mean = [0.485, 0.456, 0.406]
    img_std = [0.229, 0.224, 0.225]
    
    def __init__(self, img_size=224):
        self.img_paths = find_all_train_val_images()
        self.img_size = img_size
        
        self.transform = A.Compose([
            A.Resize(height=img_size, width=img_size, p=1.0),
            A.Normalize(mean=self.img_mean, std=self.img_std),
            ToTensorV2(),
        ])
        
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        name = os.path.basename(img_path).split('.')[0]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
            
        return {
            "image": image,
            "name": name,
        }




def txt_to_list(txt_path):
    with open(txt_path, 'r') as f:
        lines = f.readlines()
    return [line.strip() for line in lines]


def find_all_train_val_images():
    train_dir = "data/splits/pascal/trn"
    val_dir = "data/splits/pascal/val"
    
    train_paths = os.listdir(train_dir)
    val_paths = os.listdir(val_dir)
    
    train_paths = [os.path.join(train_dir, path) for path in train_paths]
    val_paths = [os.path.join(val_dir, path) for path in val_paths]
    
    train_images = []
    for path in train_paths:
        train_images.extend(txt_to_list(path))
    
    val_images = []
    for path in val_paths:
        val_images.extend(txt_to_list(path))
    
    all_images_paths = train_images + val_images
    all_images_paths = [item.split('__')[0] for item in all_images_paths]
    print(len(all_images_paths))
    all_images_paths = list(set(all_images_paths))
    print(len(all_images_paths))
    
    print("some images:")
    print(all_images_paths[:10])
    
    
    img_dir = "Datasets_HSN/VOC2012/JPEGImages"
    all_images_paths = [os.path.join(img_dir, name + ".jpg") for name in all_images_paths]
    for _path in all_images_paths:
        if not os.path.exists(_path):
            print("not exists:", _path)
    return all_images_paths
    
    
    
    
    
    
def cache_sam_proposals():
    
    all_images_paths = find_all_train_val_images()
    
    
    from segment_anything import sam_model_registry, SamPredictor, SamAutomaticMaskGenerator
    sam_checkpoint = "mine/ignore/ckpt/sam_vit_h_4b8939.pth"
    model_type = "vit_h"
    device = "cuda"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    
    
    
    
    for image_path in tqdm(all_images_paths):
        image_name = os.path.basename(image_path).split('.')[0]
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        
    
    # dataset = VOCDataset(img_size=1024)
    # dataloader = DataLoader(dataset,batch_size=4,shuffle=False,num_workers=4)
    
    from segment_anything import sam_model_registry,SamPredictor
    sam_type = "vit_h"
    sam_ckpts = {"vit_h": "pretrained/sam_vit_h_4b8939.pth",
            "vit_l": "pretrained/sam_vit_l_0b3195.pth",
            "vit_b": "pretrained/sam_vit_b_01ec64.pth"}
    
    sam_model = sam_model_registry[sam_type](sam_ckpts[sam_type]).to('cuda')
    sam_model.eval()
    
    cache_dir = "Datasets_HSN/VOC2012/{}_feat_low4_last".format(sam_type)
    os.makedirs(cache_dir, exist_ok=True)
    with torch.no_grad():
        for batch in tqdm(dataloader):
            images = batch["image"].to(sam_model.device)
            names = batch["name"]
            query_sam_feats_last, query_sam_feats_low = sam_model.image_encoder.forward_all_stage(images)
            # query_sam_feats_last  is a list, with 1 tensors, each tensor is [batch_size, 256, 64, 64]
            # query_sam_feats_low is a list, with 1 tensors, each tensor is [batch_size, 1280, 64 64 ]
            
            # rearrange
            for name,feat_last,feat_low0,feat_low1,feat_low2,feat_low3 in zip(names, query_sam_feats_last[0], query_sam_feats_low[0], query_sam_feats_low[1], query_sam_feats_low[2], query_sam_feats_low[3]):
                this_name_feat = {"last": feat_last.cpu(), "low0": feat_low0.cpu(), "low1": feat_low1.cpu(), "low2": feat_low2.cpu(), "low3": feat_low3.cpu()}
                save_path = os.path.join(cache_dir, name + ".pth")
                torch.save(this_name_feat, save_path)
    

        




if __name__ == '__main__':
    cache_sam_feat()
    

    







