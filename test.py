
r"""SLOP-SAM: Markov Steady-state Location Prior for SAM-driven Few-shot Segmentation"""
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
from common.loss import compute_objective,compute_objective_multistage, ensemble_logits
# from model.CST_SAM import CST_SAM
# from model.dfr import DFR
from model.slop import SLOP
from model.block import unnorm
from segment_anything import sam_model_registry
from model.clip import clip
from common.vis import Visualizer
from accelerate import Accelerator,DistributedDataParallelKwargs
from accelerate.utils import ProjectConfiguration
from accelerate.logging import get_logger
import datetime
import safetensors
# import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
# from torch_ema import ExponentialMovingAverage


voc_classes = ['airplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'dining table', 'dog', 'horse', 'motorbike', 'person', 'potted plant', 'sheep', 'sofa', 'train', 'tv monitor']


coco_classes = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush', 'banner', 'blanket', 'branch', 'bridge', 'building', 'bush', 'cabinet', 'cage', 'cardboard', 'carpet', 'ceiling', 'tile ceiling', 'cloth', 'clothes', 'clouds', 'counter', 'cupboard', 'curtain', 'desk', 'dirt', 'door', 'fence', 'marble floor', 'floor', 'stone floor', 'tile floor', 'wood floor', 'flower', 'fog', 'food', 'fruit', 'furniture', 'grass', 'gravel', 'ground', 'hill', 'house', 'leaves', 'light', 'mat', 'metal', 'mirror', 'moss', 'mountain', 'mud', 'napkin', 'net', 'paper', 'pavement', 'pillow', 'plant', 'plastic', 'platform', 'playingfield', 'railing', 'railroad', 'river', 'road', 'rock', 'roof', 'rug', 'salad', 'sand', 'sea', 'shelf', 'sky', 'skyscraper', 'snow', 'solid', 'stairs', 'stone', 'straw', 'structural', 'table', 'tent', 'textile', 'towel', 'tree', 'vegetable', 'brick wall', 'concrete wall', 'wall', 'panel wall', 'stone wall', 'tile wall', 'wood wall', 'water', 'waterdrops', 'blind window', 'window', 'wood'][:80]

deepglobe_classes = ["urban land", "agriculture land", "rangeland", "forest land", "water", "barren land"]

lung_classes = ["lung"]

isic_classes = ["nevus", "seborrheic keratosis","melanoma"]

fss1000_classes = [None] # 1000 classes, 不会用这个来可视化


def validate(accelerator,args, model, dataloader, training):
    r""" Train CSP_SAM model """ 
    utils.fix_randseed(args.seed)
    utils.set_model_mode(model, training)
    epoch = 0

    average_meter = AverageMeter(dataloader.dataset)
    
    
    iou_per_class = {}
    fold = args.fold
    class_per_fold = 20 if args.benchmark=="coco" else 5


    for class_id in dataloader.dataset.class_ids:
        iou_per_class[class_id] = []

    # if args.benchmark=="pascal":
    #     for i in range(class_per_fold*fold, class_per_fold*(fold+1)):
    #         iou_per_class[i] = []
    # else:
    #     for i in range(args.fold, 80,4):
    #         iou_per_class[i] = []

    print(len(iou_per_class))
    print(iou_per_class)
    
    
    for idx, batch in enumerate(tqdm(dataloader)):
        
        # if idx == 10 and args.debug:
        #     break

        # with accelerator.accumulate(model):
        #     batch = utils.to_accelerator(batch, accelerator)

        #     # logit_mask= model(batch, training)
        #     # logit_masks= model(batch, training=False,benchmark=args.benchmark)
        #     logit_masks,contrastive_loss  = model(batch, training=False,benchmark=args.benchmark)


        #     logit_mask = ensemble_logits(logit_masks)



            # pred_mask = torch.sigmoid(logit_mask) > 0.5
            # pred_mask = pred_mask.float()
            # # print(torch.unique(pred_mask))

            # # loss = compute_objective(logit_mask, batch['query_mask'])
            # loss = compute_objective_multistage(logit_masks, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)


        with accelerator.accumulate(model):
            batch = utils.to_accelerator(batch, accelerator)

            # logit_mask= model(batch, training)
            # logit_masks= model(batch, training=False,benchmark=args.benchmark)

            if args.nshot == 1:
                # logit_masks= model(batch, training=False, benchmark=val_benchmark)
                logit_masks= model(batch, training=False, benchmark=args.benchmark)
                


                logit_mask = ensemble_logits(logit_masks)



                pred_mask = torch.sigmoid(logit_mask) > 0.5
                pred_mask = pred_mask.float()
                # print(torch.unique(pred_mask))

                # loss = compute_objective(logit_mask, batch['query_mask'])
                loss = compute_objective_multistage(logit_masks, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)
            else:
                pred_mask_logits_list = []
                _all_support = {}

                _all_support['support_imgs'] = batch['support_imgs'] # 16 5 3 384 384
                _all_support['support_masks'] = batch['support_masks'] # 16 5 384 384
                _all_support['support_names'] = batch['support_names'] # [(16个name) ()]
                _all_support['support_paths'] = batch['support_paths'] # [(16个paths) ()]
                # _all_support['support_sam_proposals'] = batch['support_sam_proposals'] # 16 5 100 4
                # _all_support['support_sam_feat_each_proposal'] = batch['support_sam_feat_each_proposal'] # 16 5 100 768 
                # _all_support['support_languagebind_feats_each_proposal'] = batch['support_languagebind_feats_each_proposal'] # 16 5 100 768
                # _all_support['support_sam_proposal_is_padding'] = batch['support_sam_proposal_is_padding'] # 16 5 100
                # _all_support['support_mask_proposal_correspondence'] = batch['support_mask_proposal_correspondence'] # 16 5 100 384 384
                if args.benchmark=="pascal":
                    _all_support['support_ignore_idxs'] = batch['support_ignore_idxs'] # # 16 5 384 384
                
                for i in range(args.nshot):
                    batch['support_imgs'] = _all_support['support_imgs'][:,i:i+1]
                    batch['support_masks'] = _all_support['support_masks'][:,i:i+1]
                    batch['support_names'] = _all_support['support_names'][i]
                    batch['support_paths'] = _all_support['support_paths'][i]
                    # batch['support_sam_proposals'] = _all_support['support_sam_proposals'][:,i:i+1]
                    # batch['support_sam_feat_each_proposal'] = _all_support['support_sam_feat_each_proposal'][:,i:i+1]
                    # batch['support_languagebind_feats_each_proposal'] = _all_support['support_languagebind_feats_each_proposal'][:,i:i+1]
                    # batch['support_sam_proposal_is_padding'] = _all_support['support_sam_proposal_is_padding'][:,i:i+1]
                    # batch['support_mask_proposal_correspondence'] = _all_support['support_mask_proposal_correspondence'][:,i:i+1]
                    if args.benchmark=="pascal":
                        batch['support_ignore_idxs'] = _all_support['support_ignore_idxs'][:,i:i+1]
                    # logit_masks,contrastive_loss  = model(batch, training=False,benchmark=args.benchmark)
                    logit_masks= model(batch, training=False, benchmark=args.benchmark)
                    logit_mask = ensemble_logits(logit_masks)
                    pred_mask_logits_list.append(torch.sigmoid(logit_mask))

                    loss = compute_objective_multistage(logit_masks, batch['query_mask'],batch['query_ignore_idx'],bce_weight=args.bce_weight)

                pred_mask = sum(pred_mask_logits_list) / args.nshot # 是一个概率值
                pred_mask = pred_mask > 0.5
                pred_mask = pred_mask.float()




        area_inter, area_union = Evaluator.classify_prediction(pred_mask.squeeze(1), batch)
        average_meter.update(area_inter, area_union, batch['class_id'], loss.detach().clone())
        # average_meter.write_process(idx, len(dataloader), epoch, write_batch_idx=50)
        average_meter.write_process(idx, len(dataloader), epoch, write_batch_idx=1)
        
        
        
        # count the class_wise miou, and visuakl the plot
        # Visualize predictions
        if Visualizer.visualize:
            Visualizer.visualize_prediction_batch(
                batch['support_imgs'],
                batch['support_masks'],
                batch['query_img'],
                batch['query_mask'],
                pred_mask,
                batch['class_id'],
                idx,
                area_inter[1].float() / area_union[1].float(),
            )
        
        for class_id, miou in zip (batch['class_id'], area_inter[1].float() / area_union[1].float()):
            iou_per_class[class_id.item()].append(miou.item()*100)
            
        ## print the class_wise miou
        # for i in range(class_per_fold*fold, class_per_fold*(fold+1)):
    for i in dataloader.dataset.class_ids:
        print('class_id: %d, miou: %f' % (i, np.mean(iou_per_class[i])))
        Logger.info(msg='class_id: %d, iou: %f' %
                    (i, np.mean(iou_per_class[i])))

    # class_names = coco_classes if args.benchmark=="coco" else voc_classes
    if args.benchmark == "pascal":
        class_names = voc_classes
    elif args.benchmark == "coco":
        class_names = coco_classes
    elif args.benchmark == "isic":
        class_names = isic_classes
    elif args.benchmark == "deepglobe":
        class_names = deepglobe_classes
    elif args.benchmark == "lung":
        class_names = lung_classes
    
    
    iou_lists = []
    labels = []
    # for i in range(class_per_fold*fold, class_per_fold*(fold+1)):
    
    if args.benchmark=="pascal":
        for i in dataloader.dataset.class_ids:
            iou_lists.append(iou_per_class[i])
            labels.append("{}:{} IoU:{:.1f}".format(i, class_names[i],np.mean(iou_per_class[i])))
    else:
        for i in dataloader.dataset.class_ids:
            iou_lists.append(iou_per_class[i])
            labels.append("{}:{} IoU:{:.1f}".format(i, class_names[i],np.mean(iou_per_class[i])))



    # Write evaluation results
    average_meter.write_result('Test', 0)
    miou, fb_iou = average_meter.compute_iou()

    Logger.info("**********"*8)    
    Logger.info('fold:{}, nshot:{}, miou:{:.1f}, fb_iou:{:.1f}'.format(args.fold, args.nshot, miou, fb_iou))
    Logger.info("**********"*8)    
    

    
    bins = np.linspace(0, 100, 20)

    if args.benchmark=="coco":
        plt.figure(figsize=(10, 8))
    else:
        plt.figure(figsize=(5, 4))

    plt.figure(figsize=(5, 4))
    plt.hist(iou_lists, bins, label=labels)
    plt.legend(loc='upper left')
    if args.benchmark in ["pascal","coco"]:
        plt.title('Fold:{} mIoU:{:.1f}'.format(args.fold,miou))
    else:
        plt.title('mIoU:{:.1f}'.format(miou))
    plt.xlabel('IoU (%)')
    plt.ylabel('Count Number')
    # plt.show()

    # save the figure
    # save_path = Visualizer.vis_path.replace('test_vis/', 'histogram_fold_{}_shot_{}.png'.format(args.fold, args.nshot))
    save_path = Visualizer.vis_path.replace('test_vis/', 'histogram_fold_{}_shot_{}.pdf'.format(args.fold, args.nshot))
    print(Visualizer.vis_path)
    plt.tight_layout(pad=0.4, w_pad=0.5, h_pad=1.0)
    # if args.benchmark=="coco":
    #     plt.legend(fontsize='small', ncol=2)
    plt.savefig(save_path)
    Logger.info('Save the histogram to {}'.format(save_path))
    
        
        
    average_meter.write_result('Training' if training else 'Validation', epoch)
    avg_loss = utils.mean(average_meter.loss_buf)
    miou, fb_iou = average_meter.compute_iou()

    return avg_loss, miou, fb_iou




if __name__ == '__main__':

    # Arguments parsing
    parser = argparse.ArgumentParser(description='CST-SAM: Composable Visual and Textual Side-Tuning for SAM-based Cross-Domain Few-Shot Segmentation')
    parser.add_argument('--datapath', type=str, default='./Datasets_HSN')
    parser.add_argument('--benchmark', type=str, default='pascal', choices=['pascal', 'coco', 'fss1000', 'deepglobe',"lung", "isic"])
    parser.add_argument('--fold', type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument('--nshot', type=int, default=1)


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

    parser.add_argument('--vlm_backbone_type', type=str, default='vit-base-p14_dinov2-pre_3rdparty', choices=["RN50",'RN101', 'RN50x4', 'RN50x16','RN50x64',"ViT-B/32","ViT-B/16","ViT-L/14","ViT-L/14@336px","vit-base-p14_dinov2-pre_3rdparty"])
    parser.add_argument('--sam_type', type=str, default='vit_b', choices=['vit_b', 'vit_l', 'vit_h',"EfficientSAM-S","EfficientSAM-Ti","sam2_hiera_tiny","sam2_hiera_small","sam2_hiera_base_plus","sam2_hiera_large"])
    parser.add_argument('--num_learnable_token', type=int, default=5)
    parser.add_argument('--bst_backbone_type', type=str, default="EB0",choices=["RN18","EB0","MBV4m"])
    parser.add_argument('--attention_type', type=str, default="GQA",choices=["MHA","GQA","MLA"])

    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")

    parser.add_argument('--debug', action='store_true') # 训练时是否开启debug模式，用来检查整个流程是否正常
    parser.add_argument('--load', default=None)
    parser.add_argument('--checkpoints_total_limit', type=int, default=3) # 保存的模型数量限制
    parser.add_argument('--extra_log_name', type=str, default='') 
    parser.add_argument('--topk', type=int, default=8) 
    parser.add_argument('--temperature', type=float, default=0.1)
    parser.add_argument('--alpha', type=float, default=0.1) # weight for the initial mask   

    
    args = parser.parse_args()
    
    
    # possible_bg_names = {
    #     "pascal": "data/pascal_possible_bg_names.json",
    #     "coco": "data/coco_possible_bg_names.json",
    # }


    # args.possible_bg_names_path = possible_bg_names[args.benchmark]

    # args.possible_bg_names_path = "data/{}_possible_bg_names.json".format(args.benchmark)
    
    
    # accelerator = Accelerator()

    branch_name = os.popen('git rev-parse --abbrev-ref HEAD').read().strip() if not args.debug else 'debug'
    logtime = datetime.datetime.now().__format__('_%Y%m%d_%H%M%S')
    project_dir = os.path.join('logs/{}'.format(args.benchmark), branch_name ,logtime) 
    # os.makedirs(project_dir, exist_ok=True)
    accelerator_project_config = ProjectConfiguration(project_dir=project_dir)

    accelerator = Accelerator(
        # gradient_accumulation_steps=args.gradient_accumulation_steps,
        project_config=accelerator_project_config,
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)]
    )



    if utils.is_main_process():
        Logger.initialize(args, project_dir, training=False)

    # model = CST_SAM(args, args.vlm_backbone_type, args.sam_type)
    # all_trainable_parameter_name = [k for k, v in model.named_parameters() if v.requires_grad]
    # model = DFR(args, args.vlm_backbone_type, args.sam_type)
    model = SLOP(args, args.vlm_backbone_type, args.sam_type)
    model.eval()


    utils.set_model_mode(model, training=False)
    for p in model.parameters():
        p.requires_grad = False
    if args.load is not None:
        assert os.path.exists(args.load), f"Model file not found: {args.load}"
        # if os.path.basename(args.load).startswith('model'):
        # model.load_state_dict(torch.load(args.load), strict=False)

        model.load_state_dict(safetensors.torch.load_file(args.load), strict=False) # type: ignore

        # if os.path.basename(args.load).startswith('ema'):
        #     ema_model = ExponentialMovingAverage(filter(lambda p: p.requires_grad, model.parameters()), decay=0.999)
        #     a = torch.load(args.load)
        #     print(a.keys())
        #     exit()
        #     ema_model.load_state_dict(torch.load(args.load))
        #     ema_model.copy_to(model)

   
           
    Evaluator.initialize(args)
    Visualizer.initialize(visualize=True, vis_path=os.path.join(Logger.logpath, 'test_vis/'))

    # Dataset initialization
    FSSDataset.initialize(img_size=512, datapath=args.datapath, use_original_imgsize=False,preload=not args.debug,strong_aug=args.strong_aug)
    # dataloader_trn = FSSDataset.build_dataloader(args.benchmark, args.train_bs, args.nworker, args.fold, 'trn')
    if args.benchmark in ["pascal","coco", "deepglobe","lung","isic"]:
        dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val',shot=args.nshot)
    elif args.benchmark in ["fss1000"]:
        dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'test',shot=args.nshot)
    # dataloader_val = FSSDataset.build_dataloader(args.benchmark, args.val_bs, args.nworker, args.fold, 'val')

    model, dataloader_val = accelerator.prepare(model, dataloader_val)


    with torch.no_grad():
        val_loss, val_miou, val_fb_iou = validate(accelerator,args, model,  dataloader_val, training=False)


    Logger.info(
        'Fold %d mIoU: %5.1f \t FB-IoU: %5.1f'% (args.fold, val_miou.item(), val_fb_iou.item())
    )