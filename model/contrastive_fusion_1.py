import torch
import torch.nn as nn
import torch.nn.functional as F

class ContrastiveLearningModule(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=256, num_heads=8, dropout=0.1, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        
        # 特征映射层
        self.mapping = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, feat_dim)
        )
        
        # Self-attention层
        self.self_attention = nn.MultiheadAttention(
            embed_dim=feat_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
    def forward(self, proposals_feats, support_mask_feat, positive_indices, padding_mask, training=True):
        B, N, D = proposals_feats.shape
        
        # 获取每个batch中正样本的数量
        num_positives = positive_indices.sum(dim=1)  # (B,)
        max_num_positives = num_positives.max().item()
        
        # 准备正样本特征
        positive_feats = []
        for b in range(B):
            pos_feat = proposals_feats[b][positive_indices[b]]  # (num_pos, D)
            if len(pos_feat) < max_num_positives:
                padding = torch.zeros(max_num_positives - len(pos_feat), D).to(pos_feat.device)
                pos_feat = torch.cat([pos_feat, padding])  # (max_num_pos, D)
            positive_feats.append(pos_feat)
        positive_feats = torch.stack(positive_feats)  # (B, max_num_pos, D)
        
        # Step 1: Support特征和正样本特征拼接后做self-attention
        support_feats = support_mask_feat.unsqueeze(1)  # (B, 1, D)
        combined_feats = torch.cat([support_feats, positive_feats], dim=1)  # (B, 1+max_num_pos, D)
        
        # 创建attention mask，避免padding位置参与attention
        attn_mask = torch.zeros(B, 1+max_num_positives, 1+max_num_positives).bool().to(support_feats.device)
        for b in range(B):
            attn_mask[b, num_positives[b]+1:, :] = True
            attn_mask[b, :, num_positives[b]+1:] = True
        
        # 执行self-attention
        enhanced_feats, _ = self.self_attention(
            combined_feats,
            combined_feats,
            combined_feats,
            key_padding_mask=attn_mask.any(dim=-1)
        )
        
        # 分离增强后的support特征和正样本特征
        enhanced_support_feat = enhanced_feats[:, 0]  # (B, D)
        enhanced_positive_feats = enhanced_feats[:, 1:]  # (B, max_num_pos, D)
        
        if not training:
            return enhanced_support_feat, enhanced_positive_feats
            
        # Step 2: 特征映射
        mapped_support = self.mapping(enhanced_support_feat)  # (B, D)
        mapped_positives = self.mapping(enhanced_positive_feats)  # (B, max_num_pos, D)
        
        # 获取负样本特征并进行映射
        negative_feats = []
        for b in range(B):
            neg_mask = ~(positive_indices[b] | padding_mask[b])
            neg_feat = proposals_feats[b][neg_mask]  # (num_neg, D)
            negative_feats.append(neg_feat)
        
        # Step 3: InfoNCE损失计算
        total_loss = 0
        for b in range(B):
            if num_positives[b] == 0:
                continue
                
            anchor = mapped_support[b]  # (D,)
            positives = mapped_positives[b, :num_positives[b]]  # (num_pos, D)
            negatives = self.mapping(negative_feats[b])  # (num_neg, D)
            
            if len(negatives) == 0:
                continue
                
            # 计算相似度
            l_pos = torch.einsum('d,nd->n', anchor, positives)  # (num_pos,)
            l_neg = torch.einsum('d,nd->n', anchor, negatives)  # (num_neg,)
            
            # InfoNCE损失计算修改
            logits = torch.cat([l_pos, l_neg]) / self.temperature  # (num_pos + num_neg,)
            exp_logits = torch.exp(logits)
            pos_exp_sum = exp_logits[:len(l_pos)].sum()
            log_prob = torch.log(pos_exp_sum / exp_logits.sum())
            loss = -log_prob
            
            total_loss += loss
            
        avg_loss = total_loss / B
        
        return enhanced_support_feat, enhanced_positive_feats, avg_loss

# 测试代码
def test_contrastive_learning_module():
    # 设置随机种子以保证可重复性
    torch.manual_seed(42)
    
    # 初始化参数
    B, N, H, W = 2, 64, 256, 256
    feat_dim = 256
    
    # 创建随机输入数据
    proposals_feats = torch.randn(B, N, feat_dim)
    support_mask_feat = torch.randn(B, feat_dim)
    
    # 创建padding_mask：假设每个batch中前33个是有效的
    padding_mask = torch.zeros(B, N, dtype=torch.bool)
    padding_mask[:, 33:] = True
    
    # 创建positive_indices：在有效的33个中，第2-10个是正样本
    positive_indices = torch.zeros(B, N, dtype=torch.bool)
    positive_indices[:, 2:11] = True
    # 确保padding位置不是正样本
    positive_indices = positive_indices & (~padding_mask)
    
    # 初始化模型
    model = ContrastiveLearningModule(feat_dim=feat_dim)
    
    # 测试训练模式
    print("Testing training mode...")
    enhanced_support_feat, enhanced_positive_feats, loss = model(
        proposals_feats, 
        support_mask_feat, 
        positive_indices, 
        padding_mask,
        training=True
    )
    
    print(f"Enhanced support feature shape: {enhanced_support_feat.shape}")
    print(f"Enhanced positive features shape: {enhanced_positive_feats.shape}")
    print(f"Loss value: {loss.item()}")
    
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

if __name__ == "__main__":
    test_contrastive_learning_module()