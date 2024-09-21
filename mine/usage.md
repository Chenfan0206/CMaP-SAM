ln -s  /4thdd/DataSets_in_4T/Datasets_HSN  Datasets_HSN

ln -s /4thdd/Projects/segment-anything/mine/ignore/ckpt pretrained

cd /4thdd/Projects/CSP_SAM
conda activate cs_sam





CUDA_VISIBLE_DEVICES=0 python -m torch.distributed.launch --nproc_per_node=1 --master_port=6234 train.py --epochs 50 --condition mask --lr 1e-4 --fold 0 --logpath trn1_coco_mask_fold0 -





CUDA_VISIBLE_DEVICES=0 python  train.py --epochs 50 --condition mask --lr 1e-4 --fold 0 --logpath trn1_coco_mask_fold0



CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=6234 train.py --epochs 50 --condition mask --lr 1e-4 --fold 0 --logpath trn1_coco_mask_fold0 --local_rank 0



CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=6234 train_vrp.py --epochs 50 --condition mask --lr 1e-4 --fold 0 --logpath trn1_coco_mask_fold0 --local_rank 0



## 环境的打包，上传， 改pip
## 代码的上传github, 数据，ckpt


