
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
from model.CST_SAM import CST_SAM, unnorm
from segment_anything import sam_model_registry
from model.clip import clip

from accelerate import Accelerator,DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration
from accelerate.logging import get_logger
import datetime
import einops
import cv2
import safetensors
# import logging
from tqdm import tqdm
import shutil

# accelerate_logger = get_logger(__name__, log_level="INFO")


def visualize(batch, pred_mask, vis_dir, epoch,batch_idx):
    b= batch["support_imgs"].size(0)
    
    s_img = einops.rearrange(batch["support_imgs"], 'b n c h w -> (b n) c h w')
    s_img = unnorm(s_img)
    s_img = einops.rearrange(s_img, '(b n) c h w -> (b h) (n w) c',b=b)
    s_img = cv2.cvtColor((s_img.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)
    
    s_mask = einops.rearrange(batch["support_masks"] , 'b n h w -> (b h) (n w)')

    # s_img_mask


    s_mask = cv2.cvtColor((s_mask.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_GRAY2BGR)
    
    unnorm_img = einops.rearrange(unnorm(batch["query_img"]), 'b c h w -> (b h) w c')
    unnorm_img = cv2.cvtColor((unnorm_img.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_RGB2BGR)

    pred_mask = einops.rearrange(pred_mask.squeeze(1) , 'b h w -> (b h) (w)')
    pred_mask = cv2.cvtColor((pred_mask.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_GRAY2BGR)
    
    gt_mask = einops.rearrange(batch["query_mask"], 'b h w -> (b h) w')
    gt_mask = cv2.cvtColor((gt_mask.detach().cpu().numpy()*255).astype('uint8'), cv2.COLOR_GRAY2BGR)
    
    vis = np.concatenate([s_img, s_mask, unnorm_img, gt_mask,pred_mask], axis=1)
    save_path = os.path.join(vis_dir, f'epoch_{epoch}_batch_{batch_idx}_deivce_{accelerator.device}.jpg')
    cv2.imwrite(save_path, vis)

    # print(f"Visualized image saved at {save_path}")
    # print("-----------"*5)
    # exit()






def train(accelerator, args, epoch, model, dataloader, optimizer, scheduler, training):
    utils.fix_randseed(args.seed + epoch)
    utils.set_model_mode(model, training=True)
    average_meter = AverageMeter(dataloader.dataset)

    for idx, batch in enumerate(tqdm(dataloader, disable=not accelerator.is_main_process)):
        if idx == 20  and args.debug:
            break
        with accelerator.accumulate(model):
            batch = utils.to_accelerator(batch, accelerator)
            logit_mask= model(batch, training=True)
            pred_mask = torch.sigmoid(logit_mask) > 0.5
            pred_mask = pred_mask.float()

            if accelerator.is_main_process:
                if idx % 500 == 0:
                    vis_dir = os.path.join(accelerator.project_dir, 'train_vis')
                    os.makedirs(vis_dir, exist_ok=True)
                    visualize(batch, pred_mask, vis_dir, epoch, idx)

            loss = compute_objective(logit_mask, batch['query_mask'])
            optimizer.zero_grad()
            accelerator.backward(loss)
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            scheduler.step()

            area_inter, area_union = Evaluator.classify_prediction(pred_mask.squeeze(1), batch)
            average_meter.update(area_inter, area_union, batch['class_id'], loss.detach().clone())
            average_meter.write_process(idx, len(dataloader_trn), epoch, write_batch_idx=50)

    average_meter.write_result('Training' ,epoch)
    trn_avg_loss = utils.mean(average_meter.loss_buf)
    trn_miou, trn_fb_iou = average_meter.compute_iou()

    return trn_avg_loss, trn_miou, trn_fb_iou




# def validate(accelerator, args, epoch, model, dataloader, training, best_val_miou):
#     utils.fix_randseed(args.seed)
#     utils.set_model_mode(model, training=False)
#     average_meter = AverageMeter(dataloader.dataset)
#     for idx, batch in enumerate(dataloader):
#         # if idx == 10 and args.debug:
#         #     break
#         with accelerator.accumulate(model):
#             batch = utils.to_accelerator(batch, accelerator)
#             with torch.no_grad():
#                 logit_mask= model(batch, training=False)
#             pred_mask = torch.sigmoid(logit_mask) > 0.5
#             pred_mask = pred_mask.float()
#             loss = compute_objective(logit_mask, batch['query_mask'])
            
#         if accelerator.is_main_process:
#             if idx % 50 == 0:
#                 vis_dir = os.path.join(accelerator.project_dir, 'val_vis')
#                 os.makedirs(vis_dir, exist_ok=True)
#                 visualize(batch, pred_mask, vis_dir, epoch, idx)
        
#         # if accelerator.is_main_process:
#         #     print(f"pred_mask shape: {pred_mask.shape}")
#         #     print(f"loss: {loss}")
#         #     print(f"query_mask shape: {batch['query_mask'].shape}")
#         #     print(f"query_ignore_idx shape: {batch['query_ignore_idx'].shape}")
#         #     print(f"class_id shape: {batch['class_id'].shape}")


#         pred_mask, loss, gt_mask, query_ignore_idx, class_id = accelerator.gather_for_metrics([pred_mask, loss, batch['query_mask'], batch['query_ignore_idx'], batch['class_id']])


#         # if accelerator.is_main_process:
#         #     print(f"Gathered pred_mask shape: {pred_mask.shape}")
#         #     print(f"Gathered loss: {loss}")
#         #     print(f"Gathered query_mask shape: {gt_mask.shape}")
#         #     print(f"Gathered query_ignore_idx shape: {query_ignore_idx.shape}")
#         #     print(f"Gathered class_id shape: {class_id.shape}")

#         if accelerator.is_main_process:
#             area_inter, area_union = Evaluator.classify_prediction_new(pred_mask.squeeze(1), gt_mask,query_ignore_idx)
#             average_meter.update(area_inter, area_union, class_id, loss.detach().clone())
#             # average_meter.write_process(idx, len(dataloader_val), epoch, write_batch_idx=50)
                            
#     if accelerator.is_main_process:            
#         # print("val_avg_loss",val_avg_loss)
#         # print("trn_avg_loss",trn_avg_loss)
        
#         val_avg_loss = utils.mean(average_meter.loss_buf).mean()
#         val_miou, val_fb_iou = average_meter.compute_iou()

#         # Save the best model
#         if val_miou > best_val_miou:
#             best_val_miou = val_miou

#             checkpoints = [d for d in os.listdir(accelerator.project_dir) if d.startswith("checkpoint")]
#             checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[2]))
#             if len(checkpoints) >= args.checkpoints_total_limit:
#                 num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
#                 for item in checkpoints[0:num_to_remove]:
#                     shutil.rmtree(os.path.join(accelerator.project_dir, item))

#             ckpt_save_path = os.path.join(accelerator.project_dir,f"checkpoint-{epoch}-{val_miou.item():.4f}-{val_fb_iou.item():.4f}")
#             accelerator.save_state(ckpt_save_path)

#     return val_avg_loss, val_miou, val_fb_iou, best_val_miou
    
    
    
    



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
    parser.add_argument('--load', type=str, default='') # 加载模型的路径
    parser.add_argument('--checkpoints_total_limit', type=int, default=3) # 保存的模型数量限制
    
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
    accelerator_project_config = ProjectConfiguration(project_dir=project_dir)

    accelerator = Accelerator(
        # gradient_accumulation_steps=args.gradient_accumulation_steps,
        project_config=accelerator_project_config,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)]
    )

    # accelerate_logger.info(f"Logging to {project_dir}")
    # accelerate_logger.info(accelerator.state, main_process_only=False)


    utils.fix_randseed(args.seed)
    if utils.is_main_process():
        os.makedirs(project_dir, exist_ok=True)
        Logger.initialize(args, project_dir, training=True)
        Logger.info(f"Logging to {project_dir}")
    
    # Model initialization
    model = CST_SAM(args, args.vlm_backbone_type, args.sam_type)
    if args.load != '':
        model.load_state_dict(safetensors.torch.load_file(args.load), strict=False)

    cmp_trainable_num = 0
    bst_trainable_num = 0
    sam_trainable_num = 0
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
            if name.startswith('sam'):
                sam_trainable_num += n_param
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
        Logger.info('Total parameters: {} M'.format(sum(p.numel() for p in model.parameters())/1e6))
        Logger.info('trainable parameters: {} M'.format(sum(p.numel() for p in model.parameters() if p.requires_grad)/1e6))
        Logger.info("fixed parameters: {} M".format(sum(p.numel() for p in model.parameters() if not p.requires_grad)/1e6))
        Logger.info("-----------"*5)
        Logger.info("sam_fixed_num: {} M".format(sam_fixed_num/1e6))
        Logger.info("vlm_fixed_num: {} M".format(vlm_fixed_num/1e6))
        Logger.info("-----------"*5)
        Logger.info("sam_trainable_num: {} M".format(sam_trainable_num/1e6))
        Logger.info('cmp_trainable_num: {} M'.format(cmp_trainable_num/1e6))
        Logger.info('bst_trainable_num: {} M'.format(bst_trainable_num/1e6))
        Logger.info("-----------"*5)
     
   
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
        
    Evaluator.initialize(args)

    # Dataset initialization
    FSSDataset.initialize(img_size=512, datapath=args.datapath, use_original_imgsize=False,preload=not args.debug)
    dataloader_trn = FSSDataset.build_dataloader(args.benchmark, args.train_bs, args.nworker, args.fold, 'trn')
    dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val')

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= args.epochs * len(dataloader_trn))


    model, optimizer, dataloader_trn, dataloader_val, scheduler = accelerator.prepare(model, optimizer, dataloader_trn, dataloader_val, scheduler)



    best_val_miou = float('-inf')
    for epoch in range(args.epochs):
        trn_avg_loss, trn_miou, trn_fb_iou = train(accelerator, args, epoch, model, dataloader_trn, optimizer, scheduler, training=True)
        Logger.info(' fishined training epoch {}, start validate '.format(epoch))
        
        
        ## validate
        utils.fix_randseed(args.seed)
        utils.set_model_mode(model, training=False)
        average_meter = AverageMeter(dataloader_val.dataset)
        for idx, batch in enumerate(dataloader_val):
            # if idx == 10 and args.debug:
            #     break
            with accelerator.accumulate(model):
                batch = utils.to_accelerator(batch, accelerator)
                with torch.no_grad():
                    logit_mask= model(batch, training=False)
                    pred_mask = torch.sigmoid(logit_mask) > 0.5
                    pred_mask = pred_mask.float()
                    loss = compute_objective(logit_mask, batch['query_mask'])
                
            if accelerator.is_main_process:
                if idx % 50 == 0:
                    vis_dir = os.path.join(accelerator.project_dir, 'val_vis')
                    os.makedirs(vis_dir, exist_ok=True)
                    visualize(batch, pred_mask, vis_dir, epoch, idx)
            
            # if accelerator.is_main_process:
            #     print(f"pred_mask shape: {pred_mask.shape}")
            #     print(f"loss: {loss}")
            #     print(f"query_mask shape: {batch['query_mask'].shape}")
            #     print(f"query_ignore_idx shape: {batch['query_ignore_idx'].shape}")
            #     print(f"class_id shape: {batch['class_id'].shape}")

            ## gather for metrics
            pred_mask, loss, gt_mask, query_ignore_idx, class_id = accelerator.gather_for_metrics([pred_mask, loss, batch['query_mask'], batch['query_ignore_idx'], batch['class_id']])


            # if accelerator.is_main_process:
            #     print(f"Gathered pred_mask shape: {pred_mask.shape}")
            #     print(f"Gathered loss: {loss}")
            #     print(f"Gathered query_mask shape: {gt_mask.shape}")
            #     print(f"Gathered query_ignore_idx shape: {query_ignore_idx.shape}")
            #     print(f"Gathered class_id shape: {class_id.shape}")

            if accelerator.is_main_process:
                area_inter, area_union = Evaluator.classify_prediction_new(pred_mask.squeeze(1), gt_mask,query_ignore_idx)
                average_meter.update(area_inter, area_union, class_id, loss.detach().clone())
                # average_meter.write_process(idx, len(dataloader_val), epoch, write_batch_idx=50)
                                
        if accelerator.is_main_process:            
            # print("val_avg_loss",val_avg_loss)
            # print("trn_avg_loss",trn_avg_loss)
            
            val_avg_loss = utils.mean(average_meter.loss_buf).mean()
            val_miou, val_fb_iou = average_meter.compute_iou()

            # Save the best model
            if val_miou > best_val_miou:
                best_val_miou = val_miou

                checkpoints = [d for d in os.listdir(accelerator.project_dir) if d.startswith("checkpoint")]
                if len(checkpoints) >= args.checkpoints_total_limit:
                    checkpoints = sorted(checkpoints, key=lambda x: eval(x.split("-")[2]))
                    num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                    for item in checkpoints[0:num_to_remove]:
                        shutil.rmtree(os.path.join(accelerator.project_dir, item))

                ckpt_save_path = os.path.join(accelerator.project_dir,f"checkpoint-{epoch}-{val_miou.item():.4f}-{val_fb_iou.item():.4f}")
                accelerator.save_state(ckpt_save_path)


            Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': trn_avg_loss, 'val_loss': val_avg_loss}, epoch)
            Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': trn_miou, 'val_miou': val_miou}, epoch)
            Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': trn_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
            Logger.tbd_writer.flush()
    
    
    Logger.info('==================== Finished Training ====================')

    
    # for epoch in range(args.epochs):
        
        
    #     ### train
    #     utils.fix_randseed(args.seed + epoch)
    #     utils.set_model_mode(model, training=True)
    #     average_meter = AverageMeter(dataloader_trn.dataset)


    #     # progress_bar = tqdm(range(global_step, args.max_train_steps), disable=not accelerator.is_local_main_process)
    #     # progress_bar.set_description("Steps")

    #     # for idx, batch in enumerate(dataloader_trn):
    #     for idx, batch in enumerate(tqdm(dataloader_trn, disable=not accelerator.is_main_process)):
        
    #         if idx == 20  and args.debug:
    #             break
    #         with accelerator.accumulate(model):
    #             batch = utils.to_accelerator(batch, accelerator)
    #             logit_mask= model(batch, training=True)
    #             pred_mask = torch.sigmoid(logit_mask) > 0.5
    #             pred_mask = pred_mask.float()

    #             if accelerator.is_main_process:
    #                 if idx % 500 == 0:
    #                     vis_dir = os.path.join(accelerator.project_dir, 'train_vis')
    #                     os.makedirs(vis_dir, exist_ok=True)
    #                     visualize(batch, pred_mask, vis_dir, epoch, idx)

    #             loss = compute_objective(logit_mask, batch['query_mask'])
    #             optimizer.zero_grad()
    #             accelerator.backward(loss)
    #             if accelerator.sync_gradients:
    #                 accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
    #             optimizer.step()
    #             scheduler.step()




    #         area_inter, area_union = Evaluator.classify_prediction(pred_mask.squeeze(1), batch)
    #         average_meter.update(area_inter, area_union, batch['class_id'], loss.detach().clone())
    #         average_meter.write_process(idx, len(dataloader_trn), epoch, write_batch_idx=50)


    #         # tqdm_desc = f"Epoch: {epoch:02d} / {args.epochs}  Batch: {idx + 1}/{len(dataloader_trn)}"
    #         # tqdm_postfix = {
    #         #     "L": f"{loss:.5f}",
    #         #     "Avg L": f"{utils.mean(average_meter.loss_buf):.5f}",
    #         #     "mIoU": f"{average_meter.compute_iou()[0]:.4f}",
    #         #     "FB-IoU": f"{average_meter.compute_iou()[1]:.4f}"  }
    #         # tqdm(dataloader_trn).set_description(tqdm_desc)
    #         # tqdm(dataloader_trn).set_postfix(tqdm_postfix)

    #     average_meter.write_result('Training' ,epoch)
    #     trn_avg_loss = utils.mean(average_meter.loss_buf)
    #     trn_miou, trn_fb_iou = average_meter.compute_iou()



    #     # if accelerator.is_main_process:
    #     #     tmp_save_path = os.path.join(accelerator.project_dir,'tmp-dir')
    #     #     accelerator.save_state(tmp_save_path)
        
    #     ## validate        
        
    #     utils.fix_randseed(args.seed)
    #     utils.set_model_mode(model, training=False)
    #     average_meter = AverageMeter(dataloader_val.dataset)
    #     for idx, batch in enumerate(dataloader_val):
    #         # print('val',idx, len(dataloader_val), batch['query_img'].size(), batch['query_mask'].size())
    #         # if idx == 10 and args.debug:
    #         #     break
    #         with accelerator.accumulate(model):
    #             batch = utils.to_accelerator(batch, accelerator)
    #             with torch.no_grad():
    #                 logit_mask= model(batch, training=False)
    #             pred_mask = torch.sigmoid(logit_mask) > 0.5
    #             pred_mask = pred_mask.float()

    #             loss = compute_objective(logit_mask, batch['query_mask'])
                
                
    #         if accelerator.is_main_process:
    #             if idx % 50 == 0:
    #                 vis_dir = os.path.join(accelerator.project_dir, 'val_vis')
    #                 os.makedirs(vis_dir, exist_ok=True)
    #                 visualize(batch, pred_mask, vis_dir, epoch, idx)
            


    #         # if accelerator.is_main_process:
    #         #     print(f"pred_mask shape: {pred_mask.shape}")
    #         #     print(f"loss: {loss}")
    #         #     print(f"query_mask shape: {batch['query_mask'].shape}")
    #         #     print(f"query_ignore_idx shape: {batch['query_ignore_idx'].shape}")
    #         #     print(f"class_id shape: {batch['class_id'].shape}")


    #         pred_mask, loss, gt_mask, query_ignore_idx, class_id = accelerator.gather_for_metrics([pred_mask, loss, batch['query_mask'], batch['query_ignore_idx'], batch['class_id']])


    #         # if accelerator.is_main_process:
    #         #     print(f"Gathered pred_mask shape: {pred_mask.shape}")
    #         #     print(f"Gathered loss: {loss}")
    #         #     print(f"Gathered query_mask shape: {gt_mask.shape}")
    #         #     print(f"Gathered query_ignore_idx shape: {query_ignore_idx.shape}")
    #         #     print(f"Gathered class_id shape: {class_id.shape}")

    #         if accelerator.is_main_process:
    #             area_inter, area_union = Evaluator.classify_prediction_new(pred_mask.squeeze(1), gt_mask,query_ignore_idx)
    #             average_meter.update(area_inter, area_union, class_id, loss.detach().clone())
    #             # average_meter.write_process(idx, len(dataloader_val), epoch, write_batch_idx=50)




                                
    #     if accelerator.is_main_process:            
    #         # print("val_avg_loss",val_avg_loss)
    #         # print("trn_avg_loss",trn_avg_loss)
            
    #         val_avg_loss = utils.mean(average_meter.loss_buf).mean()
    #         val_miou, val_fb_iou = average_meter.compute_iou()

    #         # Save the best model
    #         if val_miou > best_val_miou:
    #             best_val_miou = val_miou




    #             ckpt_save_path = os.path.join(accelerator.project_dir,f"checkpoint-{epoch}-{val_miou.item():.4f}-{val_fb_iou.item():.4f}")
    #             accelerator.save_state(ckpt_save_path)
    #             print('save to ', ckpt_save_path)
                
    #         Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': trn_avg_loss, 'val_loss': val_avg_loss}, epoch)
    #         Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': trn_miou, 'val_miou': val_miou}, epoch)
    #         Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': trn_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
    #         Logger.tbd_writer.flush()
        
    #     # Logger.tbd_writer.close()
    





    
    
    
    
    
    
    