
r""" CST-SAM: Composable Visual and Textual Side-Tuning for SAM-based Cross-Domain Few-Shot Segmentation training (validation) code """
import os
import argparse
import numpy as np
import torch.optim as optim
import torch.nn as nn
import torch
import torch.nn.functional as F
from common.logger import Logger, AverageMeter
from common.evaluation import Evaluator
from common import utils
from data.dataset import FSSDataset
from common.loss import compute_objective
from model.CST_SAM import CST_SAM
from segment_anything import sam_model_registry
from model.clip import clip

from accelerate import Accelerator,DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration
from accelerate.logging import get_logger
import datetime
import safetensors
# import logging


accelerate_logger = get_logger(__name__, log_level="INFO")


def validate(accelerator,args, model, dataloader, training):
    r""" Train CSP_SAM model """ 
    utils.fix_randseed(args.seed)
    utils.set_model_mode(model, training)
    epoch = 0

    average_meter = AverageMeter(dataloader.dataset)
    for idx, batch in enumerate(dataloader):
        
        # if idx == 10 and args.debug:
        #     break

        with accelerator.accumulate(model):
            batch = utils.to_accelerator(batch, accelerator)

            logit_mask= model(batch, training)
            pred_mask = torch.sigmoid(logit_mask) > 0.5
            pred_mask = pred_mask.float()

            loss = compute_objective(logit_mask, batch['query_mask'])


            if training:
                optimizer.zero_grad()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()

        #     print('val',idx, len(dataloader), batch['query_img'].size(), batch['query_mask'].size(), logit_mask.size(), pred_mask.size()) 

        # all_pred_mask = accelerator.gather_for_metrics(pred_mask)
        # print("val",all_pred_mask.size(), batch['query_mask'].size())
        # print(all_pred_mask.device)
        # exit()
        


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
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    # parser.add_argument('--condition', type=str, default='scribble', choices=['point', 'scribble', 'box', 'mask'])


    parser.add_argument('--train_bs', type=int, default=2) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--val_bs', type=int, default=2) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--nworker', type=int, default=8)
    parser.add_argument('--seed', type=int, default=321)

    
    parser.add_argument('--use_ignore', type=bool, default=True, help='Boundaries are not considered during pascal training')

    parser.add_argument('--vlm_backbone_type', type=str, default='ViT-B/16', choices=['RN101', 'RN50x4', 'RN50x16','RN50x64',"ViT-B/32","ViT-B/16","ViT-L/14","ViT-L/14@336px"])
    parser.add_argument('--sam_type', type=str, default='vit_b', choices=['vit_b', 'vit_l', 'vit_h',"EfficientSAM-S","EfficientSAM-Ti","sam2_hiera_tiny","sam2_hiera_small","sam2_hiera_base_plus","sam2_hiera_large"])
    parser.add_argument('--num_learnable_token', type=int, default=5)

    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")

    parser.add_argument('--debug', action='store_true') # 训练时是否开启debug模式，用来检查整个流程是否正常
    parser.add_argument('--load', type=str, default="logs/pascal/debug/_20240923_101819/best_model.pt")

    
    args = parser.parse_args()
    
    
    possible_bg_names = {
        "pascal": "data/pascal_possible_bg_names.json",
        "coco": "data/coco_possible_bg_names.json",
    }


    args.possible_bg_names_path = possible_bg_names[args.benchmark]
    
    
    # accelerator = Accelerator()

    branch_name = os.popen('git rev-parse --abbrev-ref HEAD').read().strip() if not args.debug else 'debug'
    logtime = datetime.datetime.now().__format__('_%Y%m%d_%H%M%S')
    project_dir = os.path.join('logs/{}'.format(args.benchmark), branch_name ,logtime) 
    os.makedirs(project_dir, exist_ok=True)
    accelerator_project_config = ProjectConfiguration(project_dir=project_dir)

    accelerator = Accelerator(
        # gradient_accumulation_steps=args.gradient_accumulation_steps,
        # project_config=accelerator_project_config,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)]
    )

    # Make one log on every process with the configuration for debugging.
    # import logging
    # logging.basicConfig(
    #     format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    #     datefmt="%m/%d/%Y %H:%M:%S",
    #     level=logging.INFO,
    # )

    accelerate_logger.info(f"Logging to {project_dir}")
    accelerate_logger.info(accelerator.state, main_process_only=False)



    if utils.is_main_process():
        Logger.initialize(args, project_dir, training=True)

    model = CST_SAM(args, args.vlm_backbone_type, args.sam_type)
    for p in model.parameters():
        p.requires_grad = False
    if args.load != '':
        Logger.info('Loading model from %s...' % args.load)
        print('Loading model from %s...' % args.load)
        # model.load_state_dict(torch.load(args.load), strict=False)
        model.load_state_dict(safetensors.torch.load_file(args.load), strict=False)

    else:
        Logger.info('No checkpoint found. Initializing model from scratch.') 
 
           
    Evaluator.initialize(args)

    # Dataset initialization
    FSSDataset.initialize(img_size=512, datapath=args.datapath, use_original_imgsize=False,preload=not args.debug)
    # dataloader_trn = FSSDataset.build_dataloader(args.benchmark, args.train_bs, args.nworker, args.fold, 'trn')
    dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val')

    model, dataloader_val = accelerator.prepare(model, dataloader_val)



    with torch.no_grad():
        val_loss, val_miou, val_fb_iou = validate(accelerator,args, model,  dataloader_val, training=False)


    Logger.info(
        'Fold %d mIoU: %5.1f \t FB-IoU: %5.1f'
        % (args.fold, val_miou.item(), val_fb_iou.item())
    )