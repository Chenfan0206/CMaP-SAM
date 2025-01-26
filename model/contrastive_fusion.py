import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveFusionModule(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=256, num_heads=8, dropout=0.1, temperature=0.07):
        super().__init__()
        # 将temperature设为可学习参数
        self.temperature = nn.Parameter(torch.tensor(temperature))
        
        # 特征映射层，添加归一化
        self.mapping = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feat_dim),
            nn.LayerNorm(feat_dim)
        )

        self.pre_attention_norm = nn.LayerNorm(feat_dim)
        
        # Self-attention层
        self.self_attention = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        
        # 添加attention后的归一化
        self.norm_after_attention = nn.LayerNorm(feat_dim)
        
        # 特征L2归一化层
        self.l2_norm = nn.LayerNorm(feat_dim)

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
            elif isinstance(m, nn.MultiheadAttention):
                # 输入投影权重初始化
                nn.init.xavier_uniform_(m.in_proj_weight)
                # 输出投影权重初始化
                nn.init.xavier_uniform_(m.out_proj.weight)
                # 输入偏置初始化
                if m.in_proj_bias is not None:
                    nn.init.constant_(m.in_proj_bias, 0)
                # 输出偏置初始化
                if m.out_proj.bias is not None:
                    nn.init.constant_(m.out_proj.bias, 0)
        


    def forward(self, proposals_feats, support_mask_feat, positive_indices, padding_mask, training=True):
        B, N, D = proposals_feats.shape
        
        # 首先对输入特征进行L2归一化
        # proposals_feats = F.normalize(proposals_feats, p=2, dim=-1)
        # support_mask_feat = F.normalize(support_mask_feat, p=2, dim=-1)
        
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
        
        support_feats = support_mask_feat.unsqueeze(1)
        combined_feats = torch.cat([support_feats, positive_feats], dim=1)
        
        padding_mask = torch.zeros(B, 1+max_num_positives).bool().to(support_feats.device)
        for b in range(B):
            padding_mask[b, num_positives[b]+1:] = True
        
        print(padding_mask.shape)

        enhanced_feats, _ = self.self_attention(
            combined_feats,
            combined_feats,
            combined_feats,
            key_padding_mask=padding_mask
        )
        
        # 添加attention后的归一化
        # enhanced_feats = self.norm_after_attention(enhanced_feats)
        
        enhanced_support_feat = enhanced_feats[:, 0]
        enhanced_positive_feats = enhanced_feats[:, 1:]
        
        # if not training:
        #     return enhanced_support_feat, enhanced_positive_feats
            
        # 特征映射前先进行L2归一化
        mapped_support = self.mapping(enhanced_support_feat)
        mapped_positives = self.mapping(enhanced_positive_feats)



    # 收集所有批次的负样本及其对应的批次索引
        all_negative_feats = []
        batch_indices = []  # 记录每个负样本属于哪个批次
        
        for b in range(B):
            # 获取有效的负样本mask
            valid_mask = ~padding_mask[b]
            neg_mask = ~positive_indices[b] & valid_mask
            
            # 获取负样本
            neg_feat = proposals_feats[b][neg_mask]
            
            # 保存负样本和对应的批次索引
            all_negative_feats.append(neg_feat)
            batch_indices.extend([b] * len(neg_feat))
        
        # 将所有负样本堆叠在一起
        all_negative_feats = torch.cat(all_negative_feats, dim=0)  # [total_neg, D]
        batch_indices = torch.tensor(batch_indices, device=proposals_feats.device)  # [total_neg]
        
        # 一次性对所有负样本进行映射和归一化
        mapped_all_negatives = self.mapping(all_negative_feats)  # [total_neg, D]
        mapped_all_negatives = F.normalize(mapped_all_negatives, p=2, dim=-1)
        
        total_loss = 0
        eps = 1e-6
        
        for b in range(B):
            if num_positives[b] == 0:
                continue
                
            anchor = mapped_support[b]  # [D]
            positives = mapped_positives[b, :num_positives[b]]  # [num_pos, D]
            
            # 找出属于当前批次的负样本
            batch_neg_mask = (batch_indices == b)
            negatives = mapped_all_negatives[batch_neg_mask]  # [num_neg_for_this_batch, D]
            
            if len(negatives) == 0:
                continue
            
            temperature = torch.clamp(self.temperature, min=0.001, max=0.5)
            
            # 计算相似度
            l_pos = torch.einsum('d,nd->n', anchor, positives)  # [num_pos]
            l_neg = torch.einsum('d,nd->n', anchor, negatives)  # [num_neg]
            
            # 计算对比损失
            logits = torch.cat([l_pos, l_neg]) / temperature
            exp_logits = torch.exp(logits - torch.max(logits))  # 数值稳定性
            log_prob = torch.log(
                (exp_logits[:len(l_pos)].sum() + eps) / (exp_logits.sum() + eps)
            )
            loss = -log_prob
            
            total_loss += loss
        
        avg_loss = total_loss / max(1, B)
        
        return enhanced_support_feat, enhanced_positive_feats, avg_loss





        
        negative_feats = []
        negative_feats = []
        max_neg_samples = 0  # 跟踪最大的negative样本数
    
        for b in range(B):
            # 使用原始的positive_indices而不是padding_mask
            neg_mask = ~positive_indices[b]
            neg_feat = proposals_feats[b][neg_mask]
            negative_feats.append(neg_feat)
            max_neg_samples = max(max_neg_samples, len(neg_feat))



        for b in range(B):
            neg_mask = ~(positive_indices[b] | padding_mask[b])
            neg_feat = proposals_feats[b][neg_mask]
            negative_feats.append(neg_feat)
        
        total_loss = 0
        eps = 1e-6  # 防止数值不稳定
        
        for b in range(B):
            if num_positives[b] == 0:
                continue
                
            anchor = mapped_support[b]
            positives = mapped_positives[b, :num_positives[b]]
            negatives = self.mapping(negative_feats[b])
            negatives = F.normalize(negatives, p=2, dim=-1)
            
            if len(negatives) == 0:
                continue
            
            # 使用clamp限制temperature的范围
            temperature = torch.clamp(self.temperature, min=0.001, max=0.5)
                
            l_pos = torch.einsum('d,nd->n', anchor, positives)
            l_neg = torch.einsum('d,nd->n', anchor, negatives)
            
            logits = torch.cat([l_pos, l_neg]) / temperature
            exp_logits = torch.exp(logits)
            pos_exp_sum = exp_logits[:len(l_pos)].sum()
            
            # 添加eps避免数值不稳定
            log_prob = torch.log((pos_exp_sum + eps) / (exp_logits.sum() + eps))
            loss = -log_prob
            
            total_loss += loss
            
        avg_loss = total_loss / B
        
        return enhanced_support_feat, enhanced_positive_feats, avg_loss
    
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
        feat_dim=feat_dim,
        hidden_dim=256,  # 减小隐藏层维度
        num_heads=8,
        dropout=0.1,
        temperature=0.1  # 稍微增大初始temperature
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