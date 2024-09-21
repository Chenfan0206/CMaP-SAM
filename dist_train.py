
r""" Visual Prompt Encoder training (validation) code """
import os
import argparse

import torch.optim as optim
import torch.nn as nn
import torch
import torch.nn.functional as F
# import torch.distributed as dist
from accelerate import Accelerator,DistributedDataParallelKwargs
import numpy as np
from common.logger import Logger, AverageMeter
from common.evaluation import Evaluator
from common import utils
from data.dataset import FSSDataset

# from model.CST_SAM_v1 import CST_SAM
from model.CST_SAM import CST_SAM


from segment_anything import sam_model_registry
from model.clip import clip


def train(accelerator,args, epoch, model, dataloader, optimizer, scheduler, training):
    r""" Train CSP_SAM model """

    utils.fix_randseed(args.seed + epoch) if training else utils.fix_randseed(args.seed)
    # model.train_mode() if training else model.eval()

    # model.train_mode() if training else model.eval()

    average_meter = AverageMeter(dataloader.dataset)
    for idx, batch in enumerate(dataloader):

        # if idx == 20:
        #     break

        with accelerator.accumulate(model):
            batch = utils.to_accelerator(batch, accelerator)
            logit_mask,pred_mask= model(batch, training)
            pred_mask = torch.sigmoid(pred_mask) > 0.5
            pred_mask = pred_mask.float()

            loss = model.module.compute_objective(logit_mask, batch['query_mask'])


            if training:
                optimizer.zero_grad()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step() 





        area_inter, area_union = Evaluator.classify_prediction(pred_mask.squeeze(1), batch)
        average_meter.update(area_inter, area_union, batch['class_id'], loss.detach().clone())
        average_meter.write_process(idx, len(dataloader), epoch, write_batch_idx=50)

    average_meter.write_result('Training' if training else 'Validation', epoch)
    avg_loss = utils.mean(average_meter.loss_buf)
    miou, fb_iou = average_meter.compute_iou()

    return avg_loss, miou, fb_iou


if __name__ == '__main__':

    # Arguments parsing
    parser = argparse.ArgumentParser(description='CST-SAM: Composable Visual and Textual Side-Tuning for SAM-based Cross-Domain Few-Shot Segmentation')
    parser.add_argument('--datapath', type=str, default='./Datasets_HSN')
    parser.add_argument('--benchmark', type=str, default='pascal', choices=['pascal', 'coco', 'fss'])
    parser.add_argument('--logpath', type=str, default='')
    parser.add_argument('--train_bs', type=int, default=2) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--val_bs', type=int, default=4) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--nworker', type=int, default=8)
    parser.add_argument('--seed', type=int, default=321)
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument('--condition', type=str, default='scribble', choices=['point', 'scribble', 'box', 'mask'])
    parser.add_argument('--use_ignore', type=bool, default=True, help='Boundaries are not considered during pascal training')
    parser.add_argument('--num_query', type=int, default=50)
    parser.add_argument('--backbone', type=str, default='resnet50', choices=['vgg16', 'resnet50', 'resnet101'])
    parser.add_argument('--vlm_backbone_type', type=str, default='ViT-B/16', choices=['RN101', 'RN50x4', 'RN50x16','RN50x64',"ViT-B/32","ViT-B/16","ViT-L/14","ViT-L/14@336px"])
    parser.add_argument('--sam_type', type=str, default='vit_b', choices=['vit_b', 'vit_l', 'vit_h',"EfficientSAM-S","EfficientSAM-Ti","sam2_hiera_tiny","sam2_hiera_small","sam2_hiera_base_plus","sam2_hiera_large"])
    
    parser.add_argument('--num_learnable_token', type=int, default=5)
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    
    args = parser.parse_args()
    
    
    possible_bg_names = {
        "pascal": "data/pascal_possible_bg_names.json",
        "coco": "data/coco_possible_bg_names.json",
    }
    args.possible_bg_names_path = possible_bg_names[args.benchmark]
    
    

    accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])



    utils.fix_randseed(args.seed)
    if utils.is_main_process():
        Logger.initialize(args, training=True)
    # Model initialization

    model = CST_SAM(args, args.vlm_backbone_type, args.sam_type)

    cmp_trainable_num = 0
    bst_trainable_num = 0
    sam_fixed_num = 0
    vlm_fixed_num = 0
    for name, p in model.named_parameters():
        n_param = model.state_dict()[name].view(-1).size(0)
        # print(name, n_param)
        if p.requires_grad:
            if name.startswith('cmp'):
                cmp_trainable_num += n_param
            if name.startswith('bst'):
                bst_trainable_num += n_param
        else:
            if name.startswith('sam'):
                sam_fixed_num += n_param
            if name.startswith('vlm'):
                vlm_fixed_num += n_param

        # if name.startswith('sam') and p.requires_grad:
        #     print(name, p.size())
        # if name.startswith('vlm') and p.requires_grad:
        #     print(name, p.size())
        # if name.startswith('cmp') and not p.requires_grad:
        #     print(name, p.size())
        # if name.startswith('bst') and not p.requires_grad:
        #     print(name, p.size())
        
    # exit()
    if accelerator.is_main_process:
        print("-----------"*15)
        print('Total parameters: {} M'.format(sum(p.numel() for p in model.parameters())/1e6))
        print('trainable parameters: {} M'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6))
        print("fixed parameters: {} M".format(sum(p.numel() for p in model.parameters() if not p.requires_grad)/1e6))
        print("-----------"*15)
        print("sam_fixed_num: {} M".format(sam_fixed_num/1e6))
        print("vlm_fixed_num: {} M".format(vlm_fixed_num/1e6))
        print("-----------"*15)
        print('trainable parameters: {} M'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6))
        print('cmp_trainable_num: {} M'.format(cmp_trainable_num/1e6))
        print('bst_trainable_num: {} M'.format(bst_trainable_num/1e6))
        print("-----------"*15)


    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
        
    Evaluator.initialize(args)

    # Dataset initialization
    FSSDataset.initialize(img_size=512, datapath=args.datapath, use_original_imgsize=False)
    dataloader_trn = FSSDataset.build_dataloader(args.benchmark, args.train_bs, args.nworker, args.fold, 'trn')
    dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val')

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= args.epochs * len(dataloader_trn))

    # sam_ckpts = {"vit_h": "pretrained/sam_vit_h_4b8939.pth",
    #                     "vit_l": "pretrained/sam_vit_l_0b3195.pth",
    #                     "vit_b": "pretrained/sam_vit_b_01ec64.pth"}
    # sam_model = sam_model_registry[args.sam_type](sam_ckpts[args.sam_type])
    # sam_model.eval()
    # for p in sam_model.parameters():
    #     p.requires_grad = False
    
    # vlm_backbone, _ = clip.load("CS-{}".format(args.vlm_backbone_type))
    # vlm_backbone.eval()
    # for p in vlm_backbone.parameters():
    #     p.requires_grad = False


    model, optimizer, dataloader_trn, dataloader_val, scheduler = accelerator.prepare(
        model, optimizer, dataloader_trn, dataloader_val, scheduler
    )

    # model,sam_model, vlm_backbone, optimizer, dataloader_trn, dataloader_val, scheduler = accelerator.prepare(
    #     model, sam_model, vlm_backbone, optimizer, dataloader_trn, dataloader_val, scheduler
    # )


    # Training 
    best_val_miou = float('-inf')
    best_val_loss = float('inf')
    for epoch in range(args.epochs):

        trn_loss, trn_miou, trn_fb_iou = train(accelerator,args, epoch, model,  dataloader_trn, optimizer, scheduler, training=True)
        with torch.no_grad():
            val_loss, val_miou, val_fb_iou = train(accelerator,args, epoch, model,  dataloader_val, optimizer, scheduler, training=False)

        # Save the best model
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            if utils.is_main_process():
                Logger.save_model_miou(model, epoch, val_miou)
        if utils.is_main_process():
            Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': trn_loss, 'val_loss': val_loss}, epoch)
            Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': trn_miou, 'val_miou': val_miou}, epoch)
            Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': trn_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
            Logger.tbd_writer.flush()
    Logger.tbd_writer.close()
    Logger.info('==================== Finished Training ====================')