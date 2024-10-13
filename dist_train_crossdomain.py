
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
from common.loss import compute_objective, compute_objective_multistage, ensemble_logits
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
from torch_ema import ExponentialMovingAverage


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






if __name__ == '__main__':

    # Arguments parsing
    parser = argparse.ArgumentParser(description='CST-SAM: Composable Visual and Textual Side-Tuning for SAM-based Cross-Domain Few-Shot Segmentation')
    parser.add_argument('--datapath', type=str, default='./Datasets_HSN')
    parser.add_argument('--benchmark', type=str, default='pascal_all', choices=['pascal', 'coco', 'fss","pascal_all'])
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    # parser.add_argument('--condition', type=str, default='scribble', choices=['point', 'scribble', 'box', 'mask'])


    parser.add_argument('--train_bs', type=int, default=2) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--val_bs', type=int, default=2) # batch size = num_gpu * bsz default num_gpu = 4
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-6)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--nworker', type=int, default=8)
    parser.add_argument('--seed', type=int, default=321)
    parser.add_argument('--strong_aug', type=bool, default=False)
    parser.add_argument('--bce_weight', type=float, default=0.5)

    
    parser.add_argument('--use_ignore', type=bool, default=True, help='Boundaries are not considered during pascal training')

    parser.add_argument('--vlm_backbone_type', type=str, default='ViT-B/16', choices=['RN101', 'RN50x4', 'RN50x16','RN50x64',"ViT-B/32","ViT-B/16","ViT-L/14","ViT-L/14@336px"])
    parser.add_argument('--sam_type', type=str, default='vit_b', choices=['vit_b', 'vit_l', 'vit_h',"EfficientSAM-S","EfficientSAM-Ti","sam2_hiera_tiny","sam2_hiera_small","sam2_hiera_base_plus","sam2_hiera_large"])
    parser.add_argument('--num_learnable_token', type=int, default=5)
    parser.add_argument('--bst_backbone_type', type=str, default="EB0",choices=["RN18","EB0","MBV4m"])
    parser.add_argument('--attention_type', type=str, default="MHA",choices=["MHA","GQA"])

    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")

    parser.add_argument('--debug', action='store_true') # 训练时是否开启debug模式，用来检查整个流程是否正常
    parser.add_argument('--load', type=str, default='') # 加载模型的路径
    parser.add_argument('--checkpoints_total_limit', type=int, default=3) # 保存的模型数量限制
    parser.add_argument('--extra_log_name', type=str, default='') # 梯度累积步数
    parser.add_argument('--val_interval', type=int, default=1000)
    
    args = parser.parse_args()
    
    
    # possible_bg_names = {
    #     "pascal": "data/pascal_possible_bg_names.json",
    #     "coco": "data/coco_possible_bg_names.json",
    # }
    # args.possible_bg_names_path = possible_bg_names[args.benchmark]
    if args.benchmark == 'pascal_all':
        args.possible_bg_names_path = "data/pascal_possible_bg_names.json"
    else:
        args.possible_bg_names_path = "data/{}_possible_bg_names.json".format(args.benchmark)

    
    
    # accelerator = Accelerator()

    branch_name = os.popen('git rev-parse --abbrev-ref HEAD').read().strip() if not args.debug else 'debug'
    logtime = datetime.datetime.now().__format__('_%Y%m%d_%H%M%S')
    if args.extra_log_name == '':
        project_dir = os.path.join('logs/{}'.format(args.benchmark), branch_name, "fold_{}".format(args.fold), logtime)
    else:
        project_dir = os.path.join('logs/{}'.format(args.benchmark), "{}_{}".format(branch_name, args.extra_log_name), "fold_{}".format(args.fold), logtime) 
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
    utils.set_model_mode(model, training=True)
    
    all_trainable_parameter_name = [k for k, v in model.named_parameters() if v.requires_grad]
        
    if args.load != '':
        model.load_state_dict(safetensors.torch.load_file(args.load), strict=False)


    # trainable_state_dict = {k: v for k, v in model.state_dict().items() if k in all_trainable_parameter_name}

    # ema_avg = lambda averaged_model_parameter, model_parameter, num_averaged: 0.001 * averaged_model_parameter + 0.999 * model_parameter
    # # ema_model = torch.optim.swa_utils.AveragedModel(trainable_state_dict,avg_fn=ema_avg, use_buffers=True)
    # ema_model = torch.optim.swa_utils.AveragedModel(model,avg_fn=ema_avg, use_buffers=True)

    ema_model = ExponentialMovingAverage(filter(lambda p: p.requires_grad, model.parameters()), decay=0.999)


    cmp_trainable_num = 0
    bst_trainable_num = 0
    bst_fixed_num = 0
    sam_trainable_num = 0
    refiner_trainable_num = 0
    sam_fixed_num = 0
    vlm_fixed_num = 0
    for name, p in model.named_parameters():
        n_param = model.state_dict()[name].view(-1).size(0)
        # print(name, n_param)
        if p.requires_grad:
            if name.startswith('cmp'):
                cmp_trainable_num += n_param
                # print(name, n_param)
            if name.startswith('bst'):
                bst_trainable_num += n_param
            if name.startswith('sam'):
                sam_trainable_num += n_param
            if name.startswith('refiner'):
                refiner_trainable_num += n_param
        else:
            if name.startswith('sam'):
                sam_fixed_num += n_param
            if name.startswith('vlm'):
                vlm_fixed_num += n_param
            if name.startswith('bst'):
                bst_fixed_num += n_param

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
        Logger.info("bst_fixed_num: {} M".format(bst_fixed_num/1e6))
        Logger.info("-----------"*5)
        Logger.info("sam_trainable_num: {} M".format(sam_trainable_num/1e6))
        Logger.info('cmp_trainable_num: {} M'.format(cmp_trainable_num/1e6))
        Logger.info('bst_trainable_num: {} M'.format(bst_trainable_num/1e6))
        Logger.info('refiner_trainable_num: {} M'.format(refiner_trainable_num/1e6))
        Logger.info("-----------"*5)
    # exit()
   
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
        
    Evaluator.initialize(args)

    # Dataset initialization
    FSSDataset.initialize(img_size=512, datapath=args.datapath, use_original_imgsize=False,preload=not args.debug,strong_aug=args.strong_aug)
    dataloader_trn = FSSDataset.build_dataloader(args.benchmark, args.train_bs, args.nworker, args.fold, 'trn')
    # dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val')

    val_benchmarks = ['fss1000', "deepglobe", "lung", "isic"]
    val_splits = ['test', 'val', 'val', 'val']

    dataloaders_val = {}
    for val_benchmark, val_split in zip(val_benchmarks, val_splits):
        dataloaders_val[val_benchmark] = FSSDataset.build_dataloader(val_benchmark, args.val_bs, args.nworker, args.fold, val_split) 

    # dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val')

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max= args.epochs * len(dataloader_trn))


    # model, ema_model,  optimizer, dataloader_trn, dataloader_val, scheduler = accelerator.prepare(model,ema_model, optimizer, dataloader_trn, dataloader_val, scheduler)

    model, ema_model,  optimizer, dataloader_trn, dataloaders_val, scheduler = accelerator.prepare(model,ema_model, optimizer, dataloader_trn, dataloaders_val, scheduler)


    ema_model.to(accelerator.device)

    # model, optimizer, dataloader_trn, dataloader_val, scheduler = accelerator.prepare(model, optimizer, dataloader_trn, dataloader_val, scheduler)
    # # ema_model.to(accelerator.device)



    best_val_miou = float('-inf')
    best_ckpt_path = ''
    global_step = 0




    for epoch in range(args.epochs):
        utils.fix_randseed(args.seed + epoch)
        utils.set_model_mode(model, training=True)
        average_meter = AverageMeter(dataloader_trn.dataset)

        for idx, batch in enumerate(tqdm(dataloader_trn, disable=not accelerator.is_main_process)):
            if idx == 20  and args.debug:
                break
            with accelerator.accumulate(model):
                batch = utils.to_accelerator(batch, accelerator)
                # logit_mask= model(batch, training=True)

                # _logit_mask, logit_mask= model(batch, training=True)
                logit_masks= model(batch, training=True)

                # logit_mask = logit_masks[-1]
                # logit_mask = torch.stack(logit_masks, dim=0).mean(dim=0)
                logit_mask = ensemble_logits(logit_masks)


                pred_mask = torch.sigmoid(logit_mask) > 0.5
                pred_mask = pred_mask.float()

                if accelerator.is_main_process:
                    if idx % 500 == 0:
                        vis_dir = os.path.join(accelerator.project_dir, 'train_vis')
                        os.makedirs(vis_dir, exist_ok=True)
                        visualize(batch, pred_mask, vis_dir, epoch, idx)

                # loss = 0.
                # weights = [0.2, 0.3, 0.5]
                # for weight, logit_mask in zip(weights, logit_masks):
                #     loss += compute_objective(logit_mask, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight) * weight
                loss = compute_objective_multistage(logit_masks, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)
                
                
                optimizer.zero_grad()
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                # if epoch > 0:
                #     ema_model.update()
                if global_step > args.val_interval//2:
                    ema_model.update()
                scheduler.step()

                area_inter, area_union = Evaluator.classify_prediction(pred_mask.squeeze(1), batch)
                average_meter.update(area_inter, area_union, batch['class_id'], loss.detach().clone())
                average_meter.write_process(idx, len(dataloader_trn), epoch, write_batch_idx=50)
            global_step += 1

            # if global_step % len(dataloader_trn) == 0:
                
            
            if global_step % len(dataloader_trn) == 0 or global_step % args.val_interval == 0:

                average_meter.write_result('Training' ,epoch)
                trn_avg_loss = utils.mean(average_meter.loss_buf)
                trn_miou, trn_fb_iou = average_meter.compute_iou()
            
                Logger.info(' fishined training epoch {},  global step {} start ema validate '.format(epoch, global_step))
                
                utils.fix_randseed(args.seed)
                utils.set_model_mode(model, training=False)


                average_meter_val_all = {}
                for val_benchmark, dataloader_val in dataloaders_val.items():
                    average_meter_val_all[val_benchmark] = AverageMeter(dataloader_val.dataset)
                    # for idx, batch in enumerate(tqdm(dataloader_trn, disable=not accelerator.is_main_process)):
                    # for idx, batch in enumerate(dataloader_val):
                    for idx, batch in enumerate(tqdm(dataloader_val, disable=not accelerator.is_main_process)):
                        if idx == 20 and args.debug:
                            break

                        ### ema model
                        with ema_model.average_parameters():
                            with accelerator.accumulate(model):
                                batch = utils.to_accelerator(batch, accelerator)
                                with torch.no_grad():
                                    # logit_mask= model(batch, training=False)
                                    # _logit_mask, logit_mask= model(batch, training=False)
                                    logit_masks= model(batch, training=False,benchmark=val_benchmark)
                                    # logit_mask = logit_masks[-1]
                                    # logit_mask = torch.stack(logit_masks, dim=0).mean(dim=0)
                                    logit_mask = ensemble_logits(logit_masks)


                                    pred_mask = torch.sigmoid(logit_mask) > 0.5
                                    pred_mask = pred_mask.float()
                                    # loss = compute_objective(logit_mask, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)
                                    # loss_1 = compute_objective(_logit_mask, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)
                                    # loss_2 = compute_objective(logit_mask, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)

                                    # sam_weight = 0.3
                                    # loss = loss_1 * sam_weight + loss_2 * (1-sam_weight)


                                    # loss = 0.
                                    # weights = [0.2, 0.3, 0.5]
                                    # for weight, logit_mask in zip(weights, logit_masks):
                                    #     loss += compute_objective(logit_mask, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight) * weight
                                    loss = compute_objective_multistage(logit_masks, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)

                            
                        if accelerator.is_main_process:
                            if idx % 50 == 0:
                                vis_dir = os.path.join(accelerator.project_dir, 'ema_val_vis', val_benchmark)
                                os.makedirs(vis_dir, exist_ok=True)
                                visualize(batch, pred_mask, vis_dir, epoch, idx)
                        
                        # if accelerator.is_main_process:
                        #     print(f"pred_mask shape: {pred_mask.shape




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
                            # average_meter_val.update(area_inter, area_union, class_id, loss.detach().clone())
                            average_meter_val_all[val_benchmark].update(area_inter, area_union, class_id, loss.detach().clone())
                            # average_meter.write_process(idx, len(dataloader_val), epoch, write_batch_idx=50)
                                        
                if accelerator.is_main_process:            
                    # print("val_avg_loss",val_avg_loss)
                    # print("trn_avg_loss",trn_avg_loss)
                    val_avg_loss = {}
                    val_miou = {}
                    val_fb_iou = {}

                    for val_benchmark in val_benchmarks:
                        val_avg_loss[val_benchmark] = utils.mean(average_meter_val_all[val_benchmark].loss_buf).mean()
                        val_miou[val_benchmark], val_fb_iou[val_benchmark] = average_meter_val_all[val_benchmark].compute_iou()
                        Logger.info('{} ema epoch: {}, val_avg_loss: {:.4f}, val_miou: {:.2f}, val_fb_iou: {:.2f}'.format(val_benchmark ,epoch, val_avg_loss[val_benchmark], val_miou[val_benchmark], val_fb_iou[val_benchmark]))

                    # # val_avg_loss = utils.mean(average_meter_val.loss_buf).mean()
                    # val_avg_loss = utils.mean(average_meter_val_all[val_benchmark].loss_buf).mean()
                    # # val_miou, val_fb_iou = average_meter_val.compute_iou()
                    # val_miou, val_fb_iou = average_meter_val_all[val_benchmark].compute_iou()
                    # Logger.info('ema epoch: {}, val_avg_loss: {:.4f}, val_miou: {:.2f}, val_fb_iou: {:.2f}'.format(epoch, val_avg_loss, val_miou, val_fb_iou))

                    # val_avg_loss = torch.mean([val_avg_loss[val_benchmark] for val_benchmark in val_benchmarks])
                    # val_miou = torch.mean([val_miou[val_benchmark] for val_benchmark in val_benchmarks])
                    # val_fb_iou = torch.mean([val_fb_iou[val_benchmark] for val_benchmark in val_benchmarks])


                    val_avg_loss = torch.mean(torch.tensor([val_avg_loss[val_benchmark] for val_benchmark in val_benchmarks]))
                    val_miou = torch.mean(torch.tensor([val_miou[val_benchmark] for val_benchmark in val_benchmarks]))
                    val_fb_iou = torch.mean(torch.tensor([val_fb_iou[val_benchmark] for val_benchmark in val_benchmarks]))

                    # Save the best model
                    if val_miou > best_val_miou:
                        best_val_miou = val_miou

                        checkpoints = [d for d in os.listdir(accelerator.project_dir) if d.startswith("checkpoint")]
                        if len(checkpoints) >= args.checkpoints_total_limit:
                            checkpoints = sorted(checkpoints, key=lambda x: eval(x.split("-")[3]))
                            num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                            for item in checkpoints[0:num_to_remove]:
                                shutil.rmtree(os.path.join(accelerator.project_dir, item))

                        ckpt_save_dir = os.path.join(accelerator.project_dir,f"checkpoint-{epoch}-{global_step}-{val_miou.item():.4f}-{val_fb_iou.item():.4f}")
                        # accelerator.save_state(ckpt_save_dir)
                        
                        os.makedirs(ckpt_save_dir, exist_ok=True)

                        # save single model
                        ckpt_save_path = os.path.join(ckpt_save_dir, 'model.safetensors')
                        trainable_state_dict = {k: v for k, v in model.state_dict().items() if k in all_trainable_parameter_name}
                        accelerator.save(trainable_state_dict, ckpt_save_path,safe_serialization = True)


                        # ## save single model
                        # ckpt_save_path = os.path.join(ckpt_save_dir, 'model.pth')
                        # trainable_state_dict = {k: v for k, v in model.state_dict().items() if k in all_trainable_parameter_name}
                        # torch.save(trainable_state_dict, ckpt_save_path)



                        ## save ema model
                        ckpt_save_path = os.path.join(ckpt_save_dir, 'ema_model.safetensors')
                        with ema_model.average_parameters():
                            trainable_state_dict = {k: v for k, v in model.state_dict().items() if k in all_trainable_parameter_name}
                            accelerator.save(trainable_state_dict, ckpt_save_path,safe_serialization = True)

                        # # trainable_state_dict = {k: v for k, v in ema_model.state_dict().items() if k in all_trainable_parameter_name}
                        # # accelerator.save(ema_model.state_dict(), ckpt_save_path,safe_serialization = True)
                        # ema_model.copy_to(model)
                        # trainable_state_dict = {k: v for k, v in model.state_dict().items() if k in all_trainable_parameter_name}
                        # torch.save(trainable_state_dict, ckpt_save_path)
                        best_ckpt_path = ckpt_save_path
                    


                # ## singel model
                # Logger.info("start validate single model")
                # average_meter_ = AverageMeter(dataloader_val.dataset)
                # for idx, batch in enumerate(dataloader_val):
                #     if idx == 20 and args.debug:
                #         break

                #     with accelerator.accumulate(model):
                #         batch = utils.to_accelerator(batch, accelerator)
                #         with torch.no_grad():
                #             # logit_mask= model(batch, training=False)
                #             # _logit_mask, logit_mask= model(batch, training=False)
                #             logit_masks= model(batch, training=False)
                #             # logit_mask = logit_masks[-1]
                #             # logit_mask = torch.stack(logit_masks, dim=0).mean(dim=0)
                #             logit_mask = ensemble_logits(logit_masks)

                #             pred_mask = torch.sigmoid(logit_mask) > 0.5
                #             pred_mask = pred_mask.float()
                #             loss = compute_objective_multistage(logit_masks, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)

                #     if accelerator.is_main_process:
                #         if idx % 50 == 0:
                #             vis_dir = os.path.join(accelerator.project_dir, 'val_vis')
                #             os.makedirs(vis_dir, exist_ok=True)
                #             visualize(batch, pred_mask, vis_dir, epoch, idx)
                    

                #     pred_mask, loss, gt_mask, query_ignore_idx, class_id = accelerator.gather_for_metrics([pred_mask, loss, batch['query_mask'], batch['query_ignore_idx'], batch['class_id']])


                #     if accelerator.is_main_process:
                #         area_inter, area_union = Evaluator.classify_prediction_new(pred_mask.squeeze(1), gt_mask,query_ignore_idx)
                #         average_meter_.update(area_inter, area_union, class_id, loss.detach().clone())
                        # average_meter.write_process(idx, len(dataloader_val), epoch, write_batch_idx=50)
                                        



                if accelerator.is_main_process:            
                    # print("val_avg_loss",val_avg_loss)
                    # print("trn_avg_loss",trn_avg_loss)
                    
                    # val_avg_loss_ = utils.mean(average_meter_.loss_buf).mean()
                    # val_miou_, val_fb_iou_ = average_meter_.compute_iou()
                    # Logger.info('single model epoch: {}, val_avg_loss: {:.4f}, val_miou: {:.2f}, val_fb_iou: {:.2f}'.format(epoch, val_avg_loss_, val_miou_, val_fb_iou_))

                    # val_avg_loss_ = utils.mean(average_meter.loss_buf).mean()
                    # val_miou, val_fb_iou = average_meter.compute_iou()
                    # Logger.info('single model epoch: {}, val_avg_loss: {:.4f}, val_miou: {:.2f}, val_fb_iou: {:.2f}'.format(epoch, val_avg_loss_, val_miou_, val_fb_iou_))



                    Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': trn_avg_loss, 'val_loss': val_avg_loss}, epoch)
                    Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': trn_miou, 'val_miou': val_miou}, epoch)
                    Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': trn_fb_iou, 'val_fb_iou': val_fb_iou}, epoch)
                    Logger.tbd_writer.flush()
            
                    # Logger.tbd_writer.add_scalars('data/loss', {'trn_loss': trn_avg_loss, 'val_loss': val_avg_loss, "val_loss_single": val_avg_loss_}, epoch)
                    # Logger.tbd_writer.add_scalars('data/miou', {'trn_miou': trn_miou, 'val_miou': val_miou, "val_miou_single": val_miou_ }, epoch)
                    # Logger.tbd_writer.add_scalars('data/fb_iou', {'trn_fb_iou': trn_fb_iou, 'val_fb_iou': val_fb_iou, "val_fb_iou_single": val_fb_iou_}, epoch)
                    Logger.tbd_writer.flush()





    Logger.info('best_val_miou: {}'.format(best_val_miou))
    Logger.info('best_ckpt_path: {}'.format(best_ckpt_path))
    Logger.info('==================== Finished Training ====================')

    