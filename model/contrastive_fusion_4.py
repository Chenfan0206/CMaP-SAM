import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

class ContrastiveFusionModule(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=256, num_heads=8, dropout=0.1, temperature=0.07,args=None):
        super().__init__()
        # 正样本的attention模块
        self.pos_self_attention = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, dropout=dropout, batch_first=True)

        self.args = args


        self.pos_norm = nn.LayerNorm(feat_dim)
        self.neg_norm = nn.LayerNorm(feat_dim)

        # 负样本的attention模块
        self.neg_self_attention = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        
        # 特征映射层
        # self.mapping = nn.Linear(feat_dim, feat_dim)
        # self.mapping = nn.Sequential(nn.Linear(feat_dim, hidden_dim//2), nn.GELU(), nn.Linear(hidden_dim//2, feat_dim))

        self.mapping = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, feat_dim),
            nn.LayerNorm(feat_dim)
        )

        
        # neg token (可学习的参数)
        self.pos_token = nn.Parameter(torch.randn(1, 1, feat_dim))
        self.neg_token = nn.Parameter(torch.randn(1, 1, feat_dim))

        
        self.temperature = nn.Parameter(torch.ones(1) * 0.07)

        # self.get_sparse_embedding = nn.Sequential(
        #         nn.Linear(feat_dim, hidden_dim//2),
        #         nn.GELU(),
        #         nn.Linear(hidden_dim//2, feat_dim),
        #         nn.LayerNorm(feat_dim)
        # )


        self.get_hq_embedding = nn.Sequential(
                nn.Linear(feat_dim*2, feat_dim),
                nn.GELU(),
                nn.LayerNorm(feat_dim)
        )

        self.init_weights()


    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)





    def compute_infoNCE_loss(self, anchor, positives, negatives, temperature=None, eps=1e-6):
        """
        计算InfoNCE对比损失
        
        Args:
            anchor: anchor特征 [D]
            positives: 正样本特征 [num_pos, D]
            negatives: 负样本特征 [num_neg, D]
            temperature: 温度参数，若为None则使用self.temperature
            eps: 数值稳定性参数
        """
        # 计算相似度
        l_pos = torch.einsum('d,nd->n', anchor, positives)  # [num_pos]
        l_neg = torch.einsum('d,nd->n', anchor, negatives)  # [num_neg]
        
        # 使用传入的temperature或默认的self.temperature
        temp = temperature if temperature is not None else self.temperature
        temp = torch.clamp(temp, min=0.001, max=0.5)
        
        # 计算logits
        logits = torch.cat([l_pos, l_neg]) / temp
        
        # 数值稳定性处理
        logits_max = torch.max(logits)
        exp_logits = torch.exp(logits - logits_max)
        
        # 计算正样本的概率
        pos_exp_sum = exp_logits[:len(l_pos)].sum()
        total_exp_sum = exp_logits.sum()
        
        # 计算损失
        log_prob = torch.log((pos_exp_sum + eps) / (total_exp_sum + eps))
        loss = -log_prob
        
        return loss









    def forward(self, proposals_feats, support_mask_feat, positive_indices, padding_mask, text_embedding, voice_embedding, training=True):
            B, N, D = proposals_feats.shape
            
            # 1. 处理视觉正样本（与原来一样）
            num_positives_vis = positive_indices.sum(dim=1)
            max_num_positives_vis = num_positives_vis.max().item()
            
            positive_feats_vis = []
            for b in range(B):
                pos_feat = proposals_feats[b][positive_indices[b]]
                if len(pos_feat) < max_num_positives_vis:
                    padding = torch.zeros(max_num_positives_vis - len(pos_feat), D).to(pos_feat.device)
                    pos_feat = torch.cat([pos_feat, padding])
                positive_feats_vis.append(pos_feat)
            positive_feats_vis = torch.stack(positive_feats_vis)  # [B, max_num_positives_vis, D]
            
            # 2. 处理文本正样本
            # 类别名称(第0个) + 10个描述(最后10个)
            text_pos_feats = torch.cat([
                text_embedding[:, 0:1],  # 类别名称 [B, 1, D]
                text_embedding[:, -10:]  # 最后10个描述 [B, 10, D]
            ], dim=1)  # [B, 11, D]
            
            # 3. 处理音频正样本
            voice_pos_feats = voice_embedding.unsqueeze(1)  # [B, 1, D]
            
            # 4. 合并所有模态的正样本
            support_feats = support_mask_feat.unsqueeze(1)  # [B, 1, D]
            pos_combined_feats = torch.cat([
                self.pos_token.expand(B, -1, -1),  # 正样本token [B, 1, D]
                support_feats,         # 视觉support token [B, 1, D]
                positive_feats_vis,    # 视觉正样本 [B, max_num_positives_vis, D]
                text_pos_feats,        # 文本正样本 [B, 11, D]
                voice_pos_feats        # 音频正样本 [B, 1, D]
            ], dim=1)  # [B, 1 + 1 + max_num_positives_vis + 11 + 1, D]
            
            # 5. 设置padding mask
            total_length = 1 + 1 + max_num_positives_vis + 11 + 1  # fg_token + support + 视觉正样本 + 文本正样本 + 音频正样本
            pos_padding_mask = torch.zeros(B, total_length).bool().to(support_feats.device)
            
            # 只需要处理视觉部分的padding mask，因为文本和音频长度是固定的
            for b in range(B):
                # support token不需要mask (index 0)
                # 视觉正样本的padding需要mask
                start_idx = 2  # support token后面
                end_idx = 2 + max_num_positives_vis
                pos_padding_mask[b, start_idx + num_positives_vis[b]:end_idx] = True
                # 文本和音频部分不需要mask，因为都是有效特征
            
            pos_enhanced_feats = pos_combined_feats + self.pos_self_attention(
                pos_combined_feats,
                pos_combined_feats,
                pos_combined_feats,
                key_padding_mask=pos_padding_mask
            )[0]
            pos_enhanced_feats = self.pos_norm(pos_enhanced_feats)




            # 处理负样本
            negative_feats = []
            num_negatives = []
            max_num_negatives = 0

            # 1. 处理视觉负样本
            for b in range(B):
                neg_mask = ~positive_indices[b] & ~padding_mask[b]
                neg_feat = proposals_feats[b][neg_mask]
                negative_feats.append(neg_feat)
                num_negatives.append(len(neg_feat))
                max_num_negatives = max(max_num_negatives, len(neg_feat))

            # 2. 获取文本负样本 (中间的20个slice)
            text_neg_feats = text_embedding[:, 1:-10]  # [B, 20, D]

            # 3. 对视觉负样本进行padding并与文本负样本合并
            padded_negative_feats = []
            num_negatives_with_text = []  # 更新后的负样本数量（包含文本）

            for b in range(B):
                # 处理视觉负样本
                neg_feat = negative_feats[b]
                if len(neg_feat) < max_num_negatives:
                    padding = torch.zeros(max_num_negatives - len(neg_feat), D).to(neg_feat.device)
                    neg_feat = torch.cat([neg_feat, padding])
                
                # 合并视觉和文本负样本
                combined_neg_feat = torch.cat([neg_feat, text_neg_feats[b]], dim=0)  # [max_num_negatives + 20, D]
                padded_negative_feats.append(combined_neg_feat)
                
                # 更新负样本数量（原始视觉负样本数量 + 20个文本负样本）
                num_negatives_with_text.append(num_negatives[b] + 20)

            padded_negative_feats = torch.stack(padded_negative_feats)  # [B, max_num_negatives + 20, D]

            # 4. 将neg_token与负样本拼接
            neg_token = self.neg_token.expand(B, -1, -1)  # [B, 1, D]
            neg_combined_feats = torch.cat([neg_token, padded_negative_feats], dim=1)

            # 5. 负样本的attention mask
            total_neg_length = 1 + max_num_negatives + 20  # neg_token + 视觉负样本 + 文本负样本
            neg_padding_mask = torch.zeros(B, total_neg_length).bool().to(neg_token.device)

            for b in range(B):
                # 只需要mask视觉负样本的padding部分，文本负样本都是有效的
                start_idx = 1 + num_negatives[b]  # neg_token + 实际视觉负样本后
                end_idx = 1 + max_num_negatives  # 视觉负样本padding的结束位置
                if start_idx < end_idx:
                    neg_padding_mask[b, start_idx:end_idx] = True
                # 文本负样本部分不需要mask

            # 6. 负样本的attention处理
            neg_enhanced_feats = neg_combined_feats + self.neg_self_attention(
                neg_combined_feats,
                neg_combined_feats,
                neg_combined_feats,
                key_padding_mask=neg_padding_mask
            )[0]


            # 1. 全部mapping
            pos_enhanced_feats = self.mapping(pos_enhanced_feats)
            neg_enhanced_feats = self.mapping(neg_enhanced_feats)


            hq_token = self.get_hq_embedding(torch.cat([pos_enhanced_feats[:, 0], neg_enhanced_feats[:, 0]], dim=1))  # [B, D]

            # 准备valid features
            sparse_embedding_list = []
            for b in range(B):
                valid_feats_list = []
                
                # 1. fg_token和support token
                valid_feats_list.append(pos_enhanced_feats[b, :2])  # fg_token和support token [2, D]
                
                # 2. 有效的视觉正样本（跳过padding的部分）
                start_idx = 2  # fg_token和support token之后
                valid_vis_feats = pos_enhanced_feats[b, start_idx:start_idx+num_positives_vis[b]]  # 只取有效的视觉特征
                valid_feats_list.append(valid_vis_feats)
                
                # 3. 文本正样本（类别名称1个 + 最后10个描述）
                text_start_idx = 2 + max_num_positives_vis  # 跳过所有视觉特征位置（包括padding）
                valid_feats_list.append(pos_enhanced_feats[b, text_start_idx:text_start_idx+11])  # 直接取11个正样本
                
                
                # 4. 音频正样本（1个）
                voice_idx = 2 + max_num_positives_vis + 11
                voice_feats = pos_enhanced_feats[b, voice_idx:voice_idx+1]
                valid_feats_list.append(voice_feats)
                
                # 合并所有有效特征
                valid_feats = torch.cat(valid_feats_list, dim=0)  # [2 + num_positives_vis[b] + 11 + 1, D]
                sparse_embedding_list.append(valid_feats.unsqueeze(0))


                        # 计算多模态对比损失
            total_loss = 0
            
            for b in range(B):
                if num_positives_vis[b] == 0:
                    continue
                    
                # 1. 以support token为anchor
                support_loss = self.compute_infoNCE_loss(
                    anchor=pos_enhanced_feats[b, 1],  # support token
                    positives=torch.cat([
                        pos_enhanced_feats[b, 2:2+num_positives_vis[b]],  # 视觉正样本
                        pos_enhanced_feats[b, 2+max_num_positives_vis:2+max_num_positives_vis+11],  # 文本正样本(类别名称+10个描述)
                        pos_enhanced_feats[b, -1].unsqueeze(0)  # 音频正样本
                    ]),
                    negatives=torch.cat([
                        neg_enhanced_feats[b, :num_negatives[b]],  # 视觉负样本
                        neg_enhanced_feats[b, max_num_negatives:max_num_negatives+20]  # 文本负样本
                    ])
                )
                
                # 2. 以文本类别名称为anchor
                text_loss = self.compute_infoNCE_loss(
                    anchor=pos_enhanced_feats[b, 2+max_num_positives_vis],  # 类别名称
                    positives=torch.cat([
                        pos_enhanced_feats[b, 1].unsqueeze(0),  # support token
                        pos_enhanced_feats[b, 2:2+num_positives_vis[b]],  # 视觉正样本
                        pos_enhanced_feats[b, 2+max_num_positives_vis+1:2+max_num_positives_vis+11],  # 10个文本描述
                        pos_enhanced_feats[b, -1].unsqueeze(0)  # 音频正样本
                    ]),
                    negatives=torch.cat([
                        neg_enhanced_feats[b, :num_negatives[b]],  # 视觉负样本
                        neg_enhanced_feats[b, max_num_negatives:max_num_negatives+20]  # 文本负样本
                    ])
                )
                
                # 3. 以音频特征为anchor
                voice_loss = self.compute_infoNCE_loss(
                    anchor=pos_enhanced_feats[b, -1],  # 音频特征
                    positives=torch.cat([
                        pos_enhanced_feats[b, 1].unsqueeze(0),  # support token
                        pos_enhanced_feats[b, 2:2+num_positives_vis[b]],  # 视觉正样本
                        pos_enhanced_feats[b, 2+max_num_positives_vis:2+max_num_positives_vis+11]  # 文本正样本
                    ]),
                    negatives=torch.cat([
                        neg_enhanced_feats[b, :num_negatives[b]],  # 视觉负样本
                        neg_enhanced_feats[b, max_num_negatives:max_num_negatives+20]  # 文本负样本
                    ])
                )
                
                # 合并所有模态的损失
                total_loss += (support_loss + text_loss + voice_loss) / 3
            
            avg_loss = total_loss / max(1, B)






            # 返回增强后的特征和损失
            # return enhanced_support_feat, enhanced_positive_feats, enhanced_neg_token, avg_loss
            # return enhanced_support_feat, enhanced_feats_list, enhanced_neg_token, avg_loss
            return hq_token, sparse_embedding_list, avg_loss
    


            
         

    
def test_contrastive_learning_module():
    # 设置随机种子
    torch.manual_seed(42)
    
    # 初始化参数
    B, N = 2, 64
    feat_dim = 256
    
    # 生成更合适范围的随机特征
    proposals_feats = F.normalize(torch.randn(B, N, feat_dim), dim=-1)  # 直接归一化
    support_mask_feat = F.normalize(torch.randn(B, feat_dim), dim=-1)
    
    # 控制正负样本数量
    padding_mask = torch.zeros(B, N, dtype=torch.bool)  # 减少padding数量
    padding_mask[:, 50:] = True  # 只将后面的设为padding
    
    # 确保每个batch至少有3个正样本
    positive_indices = torch.zeros(B, N, dtype=torch.bool)
    for b in range(B):
        valid_positions = torch.where(~padding_mask[b])[0]
        positive_positions = valid_positions[:3]  # 取前3个位置作为正样本
        positive_indices[b, positive_positions] = True
    
    # 修改模型参数
    model = ContrastiveFusionModule(
        feat_dim,
        4
    )
    
    # 使用梯度裁剪
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
    print(f"Initial temperature: {model.temperature.item():.4f}")
    
    # 测试训练模式
    print("\nTesting training mode...")
    enhanced_support_feat, enhanced_positive_feats, loss = model(
        proposals_feats, 
        support_mask_feat, 
        positive_indices, 
        padding_mask,
        training=True
    )
    
    # 检查数值
    def check_tensor(tensor, name):
        if torch.isnan(tensor).any():
            print(f"Warning: NaN detected in {name}")
        if torch.isinf(tensor).any():
            print(f"Warning: Inf detected in {name}")
        return tensor
    
    enhanced_support_feat = check_tensor(enhanced_support_feat, "support_feat")
    enhanced_positive_feats = check_tensor(enhanced_positive_feats, "positive_feats")
    loss = check_tensor(loss, "loss")
    
    print(f"Enhanced support feature shape: {enhanced_support_feat.shape}")
    print(f"Enhanced positive features shape: {enhanced_positive_feats.shape}")
    print(f"Loss value: {loss.item():.4f}")
    
    # 检查特征的范数
    print("\nFeature norms:")
    support_norm = enhanced_support_feat.norm(dim=-1).mean()
    positive_norm = enhanced_positive_feats.norm(dim=-1).mean()
    print(f"Support feature norm: {support_norm.item():.4f}")
    print(f"Positive features norm: {positive_norm.item():.4f}")
    
    # 测试推理模式
    print("\nTesting inference mode...")
    enhanced_support_feat, enhanced_positive_feats = model(
        proposals_feats, 
        support_mask_feat, 
        positive_indices, 
        padding_mask,
        training=False
    )
    
    print(f"Enhanced support feature shape: {enhanced_support_feat.shape}")
    print(f"Enhanced positive features shape: {enhanced_positive_feats.shape}")
    
    # 测试梯度更新
    print("\nTesting gradient update...")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)  # 降低学习率
    
    for i in range(3):
        optimizer.zero_grad()
        _, _, loss = model(
            proposals_feats, 
            support_mask_feat, 
            positive_indices, 
            padding_mask,
            training=True
        )
        if not torch.isnan(loss) and not torch.isinf(loss):
            loss.backward()
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        print(f"Step {i+1} - Loss: {loss.item():.4f}, Temperature: {model.temperature.item():.4f}")
    
    # 特征相似度分析
    print("\nFeature similarity analysis:")
    with torch.no_grad():
        enhanced_support, enhanced_pos = model(
            proposals_feats, 
            support_mask_feat, 
            positive_indices, 
            padding_mask,
            training=False
        )
        
        for b in range(B):
            pos_mask = positive_indices[b]
            if pos_mask.sum() > 0:
                similarities = F.cosine_similarity(
                    enhanced_support[b].unsqueeze(0),
                    enhanced_pos[b, :pos_mask.sum()],
                    dim=1
                )
                print(f"Batch {b+1} - Avg positive similarity: {similarities.mean().item():.4f}")

if __name__ == "__main__":
    test_contrastive_learning_module()

if __name__ == "__main__":
    test_contrastive_learning_module()