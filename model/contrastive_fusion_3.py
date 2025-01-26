import torch
import torch.nn as nn
import torch.nn.functional as F
import einops

class ContrastiveFusionModule(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=256, num_heads=8, dropout=0.1, temperature=0.07):
        super().__init__()
        # 正样本的attention模块
        self.pos_self_attention = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, dropout=dropout, batch_first=True)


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
        self.neg_token = nn.Parameter(torch.randn(1, 1, feat_dim))
        
        self.temperature = nn.Parameter(torch.ones(1) * 0.07)

        self.get_sparse_embedding = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim//2),
                nn.GELU(),
                nn.Linear(hidden_dim//2, feat_dim),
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




    def forward(self, proposals_feats, support_mask_feat, positive_indices, padding_mask, training=True):
            B, N, D = proposals_feats.shape
            # 处理正样本（保持原来的逻辑）
            num_positives = positive_indices.sum(dim=1)
            max_num_positives = num_positives.max().item()
            
            positive_feats = []
            for b in range(B):
                pos_feat = proposals_feats[b][positive_indices[b]]
                if len(pos_feat) < max_num_positives:
                    padding = torch.zeros(max_num_positives - len(pos_feat), D).to(pos_feat.device)
                    pos_feat = torch.cat([pos_feat, padding])
                positive_feats.append(pos_feat)
            positive_feats = torch.stack(positive_feats)
            
            # 正样本的attention处理
            support_feats = support_mask_feat.unsqueeze(1)
            pos_combined_feats = torch.cat([support_feats, positive_feats], dim=1)
            
            pos_padding_mask = torch.zeros(B, 1+max_num_positives).bool().to(support_feats.device)
            for b in range(B):
                pos_padding_mask[b, num_positives[b]+1:] = True
            
            # pos_enhanced_feats, _ = self.pos_self_attention(
            #     pos_combined_feats,
            #     pos_combined_feats,
            #     pos_combined_feats,
            #     key_padding_mask=pos_padding_mask
            # )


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
            
            for b in range(B):
                neg_mask = ~positive_indices[b] & ~padding_mask[b]
                neg_feat = proposals_feats[b][neg_mask]
                negative_feats.append(neg_feat)
                num_negatives.append(len(neg_feat))
                max_num_negatives = max(max_num_negatives, len(neg_feat))
            
            # 对负样本进行padding
            padded_negative_feats = []
            for neg_feat in negative_feats:
                if len(neg_feat) < max_num_negatives:
                    padding = torch.zeros(max_num_negatives - len(neg_feat), D).to(neg_feat.device)
                    neg_feat = torch.cat([neg_feat, padding])
                padded_negative_feats.append(neg_feat)
            padded_negative_feats = torch.stack(padded_negative_feats)  # [B, max_neg, D]
            
            # 将neg_token与负样本拼接
            neg_token = self.neg_token.expand(B, -1, -1)  # [B, 1, D]
            neg_combined_feats = torch.cat([neg_token, padded_negative_feats], dim=1)
            
            # 负样本的attention mask
            neg_padding_mask = torch.zeros(B, 1+max_num_negatives).bool().to(neg_token.device)
            for b in range(B):
                neg_padding_mask[b, num_negatives[b]+1:] = True
            
            # 负样本的attention处理
            # neg_enhanced_feats, _ = self.neg_self_attention(
            #     neg_combined_feats,
            #     neg_combined_feats,
            #     neg_combined_feats,
            #     key_padding_mask=neg_padding_mask
            # )

            neg_enhanced_feats = neg_combined_feats + self.neg_self_attention(
                neg_combined_feats,
                neg_combined_feats,
                neg_combined_feats,
                key_padding_mask=neg_padding_mask
            )[0]



            ## 全部mapping 一下
            pos_enhanced_feats = self.mapping(pos_enhanced_feats)
            neg_enhanced_feats = self.mapping(neg_enhanced_feats)




            # 提取enhanced features
            enhanced_support_feat = pos_enhanced_feats[:, 0]  # support token
            enhanced_positive_feats = pos_enhanced_feats[:, 1:]  # positive features
            
            enhanced_neg_token = neg_enhanced_feats[:, 0]  # neg token
            enhanced_negatives = neg_enhanced_feats[:, 1:]  # negative features


            ## 获得hq_token 以及  sparse embedding
 
            sparse_embedding = self.get_sparse_embedding(einops.rearrange(torch.cat([pos_enhanced_feats, enhanced_neg_token.unsqueeze(1)], dim=1), 'b n d -> (b n) d'))
            sparse_embedding = einops.rearrange(sparse_embedding, '(b n) d -> b n d', b=B)

            hq_tohen = sparse_embedding[:, 0]
            sparse_embedding_list  = []
            for b in range(B):
                valid_feats = sparse_embedding[b, :num_positives[b]+1]  # [1+num_positive, D]
                sparse_embedding_list.append(valid_feats.unsqueeze(0))


            # 计算对比损失
            total_loss = 0
            eps = 1e-6

            for b in range(B):
                if num_positives[b] == 0:
                    continue
                
                anchor = enhanced_support_feat[b]  # [D]
                
                # 获取有效的正样本
                positives = enhanced_positive_feats[b, :num_positives[b]]  # [num_pos, D]
                
                # 获取有效的负样本（包括neg_token和实际的负样本）
                valid_negatives = enhanced_negatives[b, :num_negatives[b]]  # [num_neg, D]
                all_negatives = torch.cat([enhanced_neg_token[b].unsqueeze(0), valid_negatives], dim=0)  # [num_neg+1, D]
                
                # 计算相似度
                l_pos = torch.einsum('d,nd->n', anchor, positives)  # [num_pos]
                l_neg = torch.einsum('d,nd->n', anchor, all_negatives)  # [num_neg+1]
                
                # 计算对比损失
                temperature = torch.clamp(self.temperature, min=0.001, max=0.5)
                logits = torch.cat([l_pos, l_neg]) / temperature
                
                # 数值稳定性处理
                logits_max = torch.max(logits)
                exp_logits = torch.exp(logits - logits_max)
                
                # 计算正样本的概率
                pos_exp_sum = exp_logits[:len(l_pos)].sum()
                total_exp_sum = exp_logits.sum()
                
                log_prob = torch.log((pos_exp_sum + eps) / (total_exp_sum + eps))
                loss = -log_prob
                
                total_loss += loss

            avg_loss = total_loss / max(1, B)







            # 返回增强后的特征和损失
            # return enhanced_support_feat, enhanced_positive_feats, enhanced_neg_token, avg_loss
            # return enhanced_support_feat, enhanced_feats_list, enhanced_neg_token, avg_loss
            return hq_tohen, sparse_embedding_list, avg_loss
    


            
         

    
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