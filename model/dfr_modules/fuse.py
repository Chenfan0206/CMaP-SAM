import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
import numpy as np
import random
from model.block import AdaIN, SpatialNorm, similarity_map_to_points, Weighted_GAP_Nway, find_proposals, visualize_proposals_with_points_batch
from model.contrastive_fusion_5 import ContrastiveFusionModule as ContrastiveFusionModule
from model.block import AdaptiveMaskFusion as HybridFusion



class Fuse(nn.Module):
    def __init__(self, args,sam_dim, lb_dim):
        super(Fuse, self).__init__()

        self.args = args


        # dino coarse prior
        self.kshot_weight = nn.Parameter(torch.tensor(1.0)) # type: ignore
        # self.dense_fusion = HybridFusion(channels=sam_dim)
        
        # Dimension reduction layers
        self.lb_dim_reduce_vision = nn.Sequential(nn.Linear(lb_dim, sam_dim), nn.GELU())
        self.lb_dim_reduce_text = nn.Sequential(nn.Linear(lb_dim, sam_dim), nn.GELU())
        self.lb_dim_reduce_audio = nn.Sequential(nn.Linear(lb_dim, sam_dim), nn.GELU())
        
        # Fusion modules
        self.sam_vlm_fusion = AdaIN(x_dim=sam_dim, y_dim=sam_dim)
        self.text_learnable_token = nn.Parameter(torch.randn(1, 1, sam_dim)) # type: ignore
        
        # Additional fusion layers
        self.fc_layers = nn.Sequential(
            nn.Linear(sam_dim+sam_dim, sam_dim),
            nn.GELU())
        self.sn = SpatialNorm(sam_dim, sam_dim)
        self.contrastive_fusion = ContrastiveFusionModule(feat_dim=sam_dim, hidden_dim=sam_dim,  num_heads=8, dropout=0.1, temperature=0.1,args=args)

        self.dense_embedding_fusion = nn.Sequential(
            nn.Conv2d(sam_dim*2, sam_dim, kernel_size=3, padding=1, groups=8),
            nn.GELU(),)
        
    

    def set_train_mode(self):
        for module in self.children():
            module.train()
        for p in self.parameters():
            p.requires_grad = True


    def sam_bl_fusion(self, sam_feats, languagebind_feats):
        bs = sam_feats.shape[0]
        if len(sam_feats.shape) == 4: # 是support的情况
            bs, k, l, c = sam_feats.shape
            sam_feats = einops.rearrange(sam_feats, 'b k l c -> (b k l) c')
            languagebind_feats = einops.rearrange(languagebind_feats, 'b k l c -> (b k l) c')
            fusion_feats = self.sam_vlm_fusion(sam_feats, languagebind_feats)
            fusion_feats = einops.rearrange(fusion_feats, '(b k l) c -> b (k l) c', b=bs, k=k)
            return  fusion_feats
        elif len(sam_feats.shape) == 3:
            bs, l, c = sam_feats.shape
            sam_feats = einops.rearrange(sam_feats, 'b l c -> (b l) c')
            languagebind_feats = einops.rearrange(languagebind_feats, 'b l c -> (b l) c')
            fusion_feats = self.sam_vlm_fusion(sam_feats, languagebind_feats)
            fusion_feats = einops.rearrange(fusion_feats, '(b l) c -> b l c', b=bs)
            return  fusion_feats
        else:
            raise ValueError("sam_feats shape is not correct")



    def similarity_2_points_2_sparse_dense(self, fg_mask, sam_prompt_encoder):
        sparse_embeddings, dense_embeddings = [], []
        # fg_mean = fg_mask.mean(dim=1, keepdim=True)
        for item in fg_mask: # batch 分开处理
            this_batch_sparse_embeddings, this_batch_dense_embeddings = [], []
            # 原来的是 1 32 32. 。现在的是 K 32 32
            for _item in item:
                _item = _item.unsqueeze(0)
                points,labels = similarity_map_to_points(_item, (1024,1024), t=0.8, down_sample= int(_item.shape[-1]/16))
                # print(len(points))
                coords_torch = torch.as_tensor(points, dtype=torch.float, device=fg_mask.device)
                labels_torch = torch.as_tensor(np.asarray(labels), dtype=torch.int, device=fg_mask.device)
                coords_torch, labels_torch = coords_torch[None, :, :], labels_torch[None, :]
                mask_input = torch.nn.functional.interpolate(_item.unsqueeze(0), size=(256,256), mode='bilinear', align_corners=False)
                try:
                    sparse_embedding, dense_embedding = sam_prompt_encoder(points=(coords_torch, labels_torch), masks=mask_input, boxes=None, protos=None)
                except:
                    sparse_embedding, dense_embedding = sam_prompt_encoder(points=None, masks=mask_input, boxes=None, protos=None)
                this_batch_sparse_embeddings.append(sparse_embedding)
                this_batch_dense_embeddings.append(dense_embedding)
            sparse_embeddings.append(this_batch_sparse_embeddings)
            dense_embeddings.append(torch.cat(this_batch_dense_embeddings, dim=0))
        dense_embeddings = torch.stack(dense_embeddings, dim=0)
        # dense_embeddings =  dense_embeddings[:,0,:,:]+ self.kshot_weight * self.dense_fusion(dense_embeddings)
        dense_embeddings =  dense_embeddings[:,1,:,:]
        sparse_embeddings = [item[1] for item in sparse_embeddings]
        
        return sparse_embeddings, dense_embeddings
    



    def forward(self, batch, visual_fg_similarity, support_sam_feats_last, sam_prompt_encoder,query_sam_feat_last,training):
        bs = batch["query_img"].shape[0]
        # 1. 预处理所有可能用到的模态特征
        # Visual
        support_languagebind_feats_each_proposal = self.lb_dim_reduce_vision(batch["support_languagebind_feats_each_proposal"])
        support_sam_bl_fusion_each_proposal = self.sam_bl_fusion(batch["support_sam_feat_each_proposal"], support_languagebind_feats_each_proposal)
        resized_support_masks = F.interpolate(batch["support_masks"], size=support_sam_feats_last.shape[-2:], mode='bilinear', align_corners=False)
        support_mask_feat = Weighted_GAP_Nway(support_sam_feats_last, resized_support_masks).squeeze(-1).squeeze(-1)
        support_mask_feat = einops.rearrange(support_mask_feat, 'b n c -> (b n) c')
        visual_data = (
            support_sam_bl_fusion_each_proposal,
            batch["support_mask_proposal_correspondence"].squeeze(1),
            batch["support_sam_proposal_is_padding"].squeeze(1),
            support_mask_feat
        )
        # Text
        text_data = self.lb_dim_reduce_text(batch["text_embedding"])
        # Audio
        voice_data = self.lb_dim_reduce_audio(batch["voice_embedding"])

        # 2. 定义所有可能的模态组合
        modality_combinations = ["visual", "text", "audio", "audio+visual", "audio+text", "visual+text", "audio+visual+text"]


        # 3. 选择模态组合
        if training:
            # 训练时随机选择一种模态组合
            selected_mode = self.args.training_reference_mode
            if selected_mode == "random":
                selected_mode = random.choice(modality_combinations)

            # selected_mode = random.choice(modality_combinations)
            # selected_mode = "audio"
            # selected_mode = "visual"

        else:
            # 测试时使用指定的reference_mode
            selected_mode = self.args.testing_reference_mode

        # 4. 根据选择的模态构建输入
        current_inputs = {}
        if "visual" in selected_mode:
            current_inputs['visual'] = visual_data
        if "text" in selected_mode:
            current_inputs['text'] = text_data
        if "audio" in selected_mode:
            current_inputs['voice'] = voice_data
        
        # 5. 调用contrastive_fusion
        hq_token, sparse_embedding_list, contrastive_loss = self.contrastive_fusion(
            modality_inputs=current_inputs,
            training=training
        )
        # print(hq_token.shape)
        # print(len(sparse_embedding_list))
        # for item in sparse_embedding_list:
        #     print(item.shape)
        # exit()
        dense_embeddings = self.sn(query_sam_feat_last, hq_token)


        ## voice
        # similarity = torch.einsum('b n c, b c -> b n', batch['query_languagebind_feats_each_proposal'], batch['voice_embedding'])
        # print(similarity.shape,similarity.min(), similarity.max(), similarity.mean())
        # max_idx = torch.argmax(similarity, dim=1)
        # print(max_idx)
        # corresponding_proposal = torch.gather(batch['query_sam_proposal'], 1, max_idx[:, None, None, None].expand(-1, 1, batch['query_sam_proposal'].shape[2], batch['query_sam_proposal'].shape[3]))
        # # Visualize corresponding proposals
        # import matplotlib.pyplot as plt
        
        # plt.figure(figsize=(12, 4))
        # batch_size = corresponding_proposal.shape[0]
        # for i in range(batch_size):
        #     plt.subplot(1, batch_size, i+1)
        #     plt.imshow(corresponding_proposal[i,0].cpu().numpy(), cmap='gray')
        #     plt.axis('off')
        #     plt.title(f'Sample {i}')
        # plt.tight_layout()
        # plt.savefig('corresponding_proposals.png')
        # plt.close()


        # voice
        # normed_f1 = F.normalize(batch['query_languagebind_feats_each_proposal'], p=2, dim=-1)
        # normed_f2 = F.normalize(batch['voice_embedding'], p=2, dim=-1)
        # similarity = torch.einsum('b n c, b c -> b n', normed_f1, normed_f2)
        # print(similarity.shape,similarity.min(), similarity.max(), similarity.mean())
        # print(similarity)
        # positive_ids = torch.where(similarity > 0.35)
        # print(positive_ids)
        # exit()
        voice_proposals,voice_points = find_proposals(batch['query_languagebind_feats_each_proposal'], batch['voice_embedding'], batch['query_sam_proposal'],threshold=0.4)
        # visualize_proposals_with_points_batch(voice_proposals,voice_points,batch,save_dir='mine/ignore/voice-mask/proposals_with_points')

        text_proposals,text_points = find_proposals(batch['query_languagebind_feats_each_proposal'], batch['text_embedding'][:,0,:], batch['query_sam_proposal'],threshold=0.35)

        # visualize_proposals_with_points_batch(text_proposals,text_points,batch,save_dir='mine/ignore/text-mask/proposals_with_points')


        # # similarity = torch.einsum('b n c, b c -> b n', batch['query_languagebind_feats_each_proposal'], batch['voice_embedding'])
        # print(similarity.shape,similarity.min(), similarity.max(), similarity.mean())
        # max_idx = torch.argmax(similarity, dim=1)
        # print(max_idx)
        # corresponding_proposal = torch.gather(batch['query_sam_proposal'], 1, max_idx[:, None, None, None].expand(-1, 1, batch['query_sam_proposal'].shape[2], batch['query_sam_proposal'].shape[3]))
        # # Visualize corresponding proposals
        # import matplotlib.pyplot as plt
        
        # plt.figure(figsize=(12, 4))
        # batch_size = corresponding_proposal.shape[0]
        # for i in range(batch_size):
        #     plt.subplot(1, batch_size, i+1)
        #     plt.imshow(corresponding_proposal[i,0].cpu().numpy(), cmap='gray')
        #     plt.axis('off')
        #     plt.title(f'Sample {i}')
        # plt.tight_layout()
        # plt.savefig('corresponding_proposals.png')
        # plt.close()
        
        
        
        
        
        
        # exit()




        if "visual" in selected_mode:
            _sprase, _dense = self.similarity_2_points_2_sparse_dense(fg_mask=visual_fg_similarity,sam_prompt_encoder=sam_prompt_encoder)
            all_sparse_embedding_list = []
            for i in range(bs):
                tmp = [_sprase[i], sparse_embedding_list[i]]
                all_sparse_embedding_list.append(torch.cat(tmp, dim=1))
            sparse_embedding_list = all_sparse_embedding_list
            dense_embeddings = self.dense_embedding_fusion(torch.cat([_dense, dense_embeddings], dim=1))

        return sparse_embedding_list, dense_embeddings, hq_token, contrastive_loss