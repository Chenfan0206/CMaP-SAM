import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
from typing import Dict, List, Optional

class ContrastiveFusionModule(nn.Module):
    def __init__(self, feat_dim=256, hidden_dim=256, num_heads=8, dropout=0.1, temperature=0.07, args=None):
        super().__init__()
        self.feat_dim = feat_dim
        self.args = args
        
        # Attention modules
        self.pos_self_attention = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, 
                                                       dropout=dropout, batch_first=True)
        self.neg_self_attention = nn.MultiheadAttention(embed_dim=feat_dim, num_heads=num_heads, 
                                                       dropout=dropout, batch_first=True)
        
        # Normalization layers
        self.pos_norm = nn.LayerNorm(feat_dim)
        self.neg_norm = nn.LayerNorm(feat_dim)
        
        # Feature mapping
        self.mapping = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, hidden_dim//2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim//2, feat_dim),
            nn.LayerNorm(feat_dim)
        )
        
        # Learnable tokens
        self.pos_token = nn.Parameter(torch.randn(1, 1, feat_dim)) # type: ignore
        self.neg_token = nn.Parameter(torch.randn(1, 1, feat_dim)) # type: ignore
        
        # Temperature parameter
        self.temperature = nn.Parameter(torch.ones(1) * temperature) # type: ignore
        
        # HQ embedding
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
    
    def process_visual_features(self, proposals_feats: torch.Tensor, positive_indices: torch.Tensor, 
                              padding_mask: torch.Tensor, support_mask_feat: Optional[torch.Tensor] = None):
        B, N, D = proposals_feats.shape
        
        # Process positive samples
        num_positives = positive_indices.sum(dim=1)
        max_num_positives = num_positives.max().item()
        
        positive_feats = []
        for b in range(B):
            pos_feat = proposals_feats[b][positive_indices[b]]
            if len(pos_feat) < max_num_positives:
                padding = torch.zeros(max_num_positives - len(pos_feat), D).to(pos_feat.device) # type: ignore
                pos_feat = torch.cat([pos_feat, padding])
            positive_feats.append(pos_feat)
        positive_feats = torch.stack(positive_feats)  # [B, max_num_positives, D]
        
        # Process negative samples
        negative_feats = []
        num_negatives = []
        max_num_negatives = 0
        
        for b in range(B):
            neg_mask = ~positive_indices[b] & ~padding_mask[b]
            neg_feat = proposals_feats[b][neg_mask]
            negative_feats.append(neg_feat)
            num_negatives.append(len(neg_feat))
            max_num_negatives = max(max_num_negatives, len(neg_feat))
            
        # Pad negative samples
        padded_negative_feats = []
        for neg_feat in negative_feats:
            if len(neg_feat) < max_num_negatives:
                padding = torch.zeros(max_num_negatives - len(neg_feat), D).to(neg_feat.device)
                neg_feat = torch.cat([neg_feat, padding])
            padded_negative_feats.append(neg_feat)
        padded_negative_feats = torch.stack(padded_negative_feats)  # [B, max_num_negatives, D]
        
        return {
            'positive_feats': positive_feats,
            'negative_feats': padded_negative_feats,
            'num_positives': num_positives,
            'num_negatives': num_negatives,
            'max_num_positives': max_num_positives,
            'max_num_negatives': max_num_negatives,
            'support_feat': support_mask_feat
        }
    
    def process_text_features(self, text_embedding: torch.Tensor):
        # Split text features into positive (class name + 10 descriptions) and negative (middle 20 slices)
        text_pos_feats = torch.cat([
            text_embedding[:, 0:1],     # class name
            text_embedding[:, -10:]     # last 10 descriptions
        ], dim=1)  # [B, 11, D]
        
        text_neg_feats = text_embedding[:, 1:-10]  # [B, 20, D]
        
        return {
            'positive_feats': text_pos_feats,
            'negative_feats': text_neg_feats,
            'num_positives': torch.tensor([11] * text_embedding.shape[0]),
            'num_negatives': torch.tensor([20] * text_embedding.shape[0])
        }
    
    def process_voice_features(self, voice_embedding: torch.Tensor):
        return {
            'positive_feats': voice_embedding.unsqueeze(1),  # [B, 1, D]
            'num_positives': torch.tensor([1] * voice_embedding.shape[0])
        }
    
    def combine_modality_features(self, modality_features: Dict[str, Dict]):
        B = next(iter(modality_features.values()))['positive_feats'].shape[0]
        device = next(iter(modality_features.values()))['positive_feats'].device
        
        # Combine positive features
        pos_features_list = [self.pos_token.expand(B, -1, -1)]
        max_num_positives = 1  # for pos_token
        
        if 'visual' in modality_features:
            visual_data = modality_features['visual']
            if visual_data['support_feat'] is not None:
                pos_features_list.append(visual_data['support_feat'].unsqueeze(1))
                max_num_positives += 1
            pos_features_list.append(visual_data['positive_feats'])
            max_num_positives += visual_data['max_num_positives']
            
        if 'text' in modality_features:
            pos_features_list.append(modality_features['text']['positive_feats'])
            max_num_positives += 11  # class name + 10 descriptions
            
        if 'voice' in modality_features:
            pos_features_list.append(modality_features['voice']['positive_feats'])
            max_num_positives += 1
            
        pos_combined_feats = torch.cat(pos_features_list, dim=1)
        
        # Combine negative features
        neg_features_list = [self.neg_token.expand(B, -1, -1)]
        max_num_negatives = 1  # for neg_token
        
        if 'visual' in modality_features:
            neg_features_list.append(modality_features['visual']['negative_feats'])
            max_num_negatives += modality_features['visual']['max_num_negatives']
            
        if 'text' in modality_features:
            neg_features_list.append(modality_features['text']['negative_feats'])
            max_num_negatives += 20  # middle 20 slices
            
        neg_combined_feats = torch.cat(neg_features_list, dim=1)
        
        # Create padding masks
        pos_padding_mask = torch.zeros(B, pos_combined_feats.shape[1]).bool().to(device)
        neg_padding_mask = torch.zeros(B, neg_combined_feats.shape[1]).bool().to(device)
        
        # Set padding masks for visual features
        if 'visual' in modality_features:
            visual_data = modality_features['visual']
            start_idx = 2 if visual_data['support_feat'] is not None else 1
            for b in range(B):
                pos_padding_mask[b, start_idx + visual_data['num_positives'][b]:
                                  start_idx + visual_data['max_num_positives']] = True
                neg_padding_mask[b, 1 + visual_data['num_negatives'][b]:
                                  1 + visual_data['max_num_negatives']] = True
        
        return pos_combined_feats, neg_combined_feats, pos_padding_mask, neg_padding_mask
    
    def compute_infoNCE_loss(self, anchor, positives, negatives, temperature=None, eps=1e-6):
        l_pos = torch.einsum('d,nd->n', anchor, positives)
        l_neg = torch.einsum('d,nd->n', anchor, negatives)
        
        temp = temperature if temperature is not None else self.temperature
        temp = torch.clamp(temp, min=0.001, max=0.5)
        
        logits = torch.cat([l_pos, l_neg]) / temp
        logits_max = torch.max(logits)
        exp_logits = torch.exp(logits - logits_max)
        
        pos_exp_sum = exp_logits[:len(l_pos)].sum()
        total_exp_sum = exp_logits.sum()
        
        log_prob = torch.log((pos_exp_sum + eps) / (total_exp_sum + eps))
        return -log_prob
    

    
    def compute_contrastive_loss(self, pos_enhanced_feats, neg_enhanced_feats, modality_features):
        total_loss = 0
        batch_size = pos_enhanced_feats.shape[0]
        num_valid_anchors = 0
        
        for b in range(batch_size):
            # 1. 首先构建特征索引映射
            pos_idx = 1  # pos_token在索引0
            neg_idx = 1  # neg_token在索引0
            indices = {}
            
            # 记录各个模态特征的位置
            if 'visual' in modality_features:
                visual_data = modality_features['visual']
                indices['visual'] = {
                    'support_idx': pos_idx,
                    'pos_start': pos_idx + 1,
                    'pos_end': pos_idx + 1 + visual_data['num_positives'][b],
                    'neg_start': neg_idx,
                    'neg_end': neg_idx + visual_data['num_negatives'][b]
                }
                pos_idx += 1 + visual_data['max_num_positives']
                neg_idx += visual_data['max_num_negatives']
                
            if 'text' in modality_features:
                indices['text'] = {
                    'class_name_idx': pos_idx,
                    'pos_start': pos_idx + 1,
                    'pos_end': pos_idx + 11,
                    'neg_start': neg_idx,
                    'neg_end': neg_idx + 20
                }
                pos_idx += 11
                neg_idx += 20
                
            if 'voice' in modality_features:
                indices['voice'] = {
                    'feature_idx': pos_idx
                }
                pos_idx += 1

            # 2. 定义一个函数来收集所有正负样本
            def get_pos_neg_samples():
                positives = [pos_enhanced_feats[b, 0].unsqueeze(0)]  # fg_token
                negatives = [neg_enhanced_feats[b, 0].unsqueeze(0)]  # bg_token
                
                # 收集所有模态的正样本
                if 'visual' in indices:
                    positives.append(pos_enhanced_feats[b,
                                indices['visual']['pos_start']:
                                indices['visual']['pos_end']])
                    negatives.append(neg_enhanced_feats[b,
                                indices['visual']['neg_start']:
                                indices['visual']['neg_end']])
                    
                if 'text' in indices:
                    positives.append(pos_enhanced_feats[b,
                                indices['text']['pos_start']:
                                indices['text']['pos_end']])
                    negatives.append(neg_enhanced_feats[b,
                                indices['text']['neg_start']:
                                indices['text']['neg_end']])
                    
                if 'voice' in indices:
                    positives.append(pos_enhanced_feats[b,
                                indices['voice']['feature_idx']].unsqueeze(0))
                    
                return torch.cat([p.flatten(0, -2) for p in positives]), \
                    torch.cat([n.flatten(0, -2) for n in negatives])

            # 3. 为每个anchor计算loss
            # 定义所有的anchors
            anchors = []
            # fg_token as anchor
            anchors.append(('fg_token', pos_enhanced_feats[b, 0]))
            
            # visual support as anchor
            if 'visual' in indices and modality_features['visual']['support_feat'] is not None:
                anchors.append(('visual', pos_enhanced_feats[b, indices['visual']['support_idx']]))
                
            # text class name as anchor
            if 'text' in indices:
                anchors.append(('text', pos_enhanced_feats[b, indices['text']['class_name_idx']]))
                
            # voice feature as anchor
            if 'voice' in indices:
                anchors.append(('voice', pos_enhanced_feats[b, indices['voice']['feature_idx']]))

            # 获取所有正负样本
            pos_samples, neg_samples = get_pos_neg_samples()
            
            # 计算每个anchor的loss
            for anchor_name, anchor in anchors:
                total_loss += self.compute_infoNCE_loss(anchor, pos_samples, neg_samples)
                num_valid_anchors += 1
        
        return total_loss / max(1, num_valid_anchors)



    def forward(self, modality_inputs: Dict[str, torch.Tensor], training=True):
        """
        Args:
            modality_inputs: Dictionary containing features for different modalities
                - 'visual': (proposals_feats, positive_indices, padding_mask, support_mask_feat)
                - 'text': text_embedding
                - 'voice': voice_embedding
        """
        # Process each modality
        modality_features = {}
        
        if 'visual' in modality_inputs:
            props_feats, pos_indices, pad_mask, support_feat = modality_inputs['visual']
            modality_features['visual'] = self.process_visual_features(
                props_feats, pos_indices, pad_mask, support_feat)
            
        if 'text' in modality_inputs:
            modality_features['text'] = self.process_text_features(modality_inputs['text'])
            
        if 'voice' in modality_inputs:
            modality_features['voice'] = self.process_voice_features(modality_inputs['voice'])
        
        # Combine features from all modalities
        pos_combined_feats, neg_combined_feats, pos_padding_mask, neg_padding_mask = \
            self.combine_modality_features(modality_features)
        
        # Apply attention and mapping
        pos_enhanced_feats = pos_combined_feats + self.pos_self_attention(
            pos_combined_feats, pos_combined_feats, pos_combined_feats,
            key_padding_mask=pos_padding_mask)[0]
        pos_enhanced_feats = self.pos_norm(pos_enhanced_feats)
        
        neg_enhanced_feats = neg_combined_feats + self.neg_self_attention(
            neg_combined_feats, neg_combined_feats, neg_combined_feats,
            key_padding_mask=neg_padding_mask)[0]
        neg_enhanced_feats = self.neg_norm(neg_enhanced_feats)
        
        pos_enhanced_feats = self.mapping(pos_enhanced_feats)
        neg_enhanced_feats = self.mapping(neg_enhanced_feats)
        
        # Generate HQ token
        hq_token = self.get_hq_embedding(
            torch.cat([pos_enhanced_feats[:, 0], neg_enhanced_feats[:, 0]], dim=1))
        
        # Compute loss if in training mode
        loss = None
        if training:
            loss = self.compute_contrastive_loss(pos_enhanced_feats, neg_enhanced_feats, modality_features)


        sparse_embedding_list = []
        B = pos_enhanced_feats.shape[0]
        for b in range(B):
            valid_feats = pos_enhanced_feats[b][~pos_padding_mask[b]].unsqueeze(0)  
            sparse_embedding_list.append(valid_feats)

        return hq_token, sparse_embedding_list, loss



def create_test_data(batch_size=2, num_proposals=100, feat_dim=256):
    """
    创建测试数据
    """
    # 视觉模态数据
    proposals_feats = torch.randn(batch_size, num_proposals, feat_dim)
    
    # 创建正样本索引（每个batch随机2-5个正样本）
    positive_indices = torch.zeros(batch_size, num_proposals, dtype=torch.bool)
    for i in range(batch_size):
        num_pos = torch.randint(20, 40, (1,)).item()
        pos_indices = torch.randperm(num_proposals)[:num_pos]
        positive_indices[i, pos_indices] = True
    
    # 创建padding mask（将一些proposal标记为padding）
    padding_mask = torch.zeros(batch_size, num_proposals, dtype=torch.bool)
    for i in range(batch_size):
        num_valid = torch.randint(60, num_proposals, (1,)).item()
        padding_mask[i, num_valid:] = True
    
    # Support mask feature
    support_mask_feat = torch.randn(batch_size, feat_dim)
    
    # 文本模态数据（类别名称 + 20个负样本描述 + 10个正样本描述）
    text_embedding = torch.randn(batch_size, 31, feat_dim)
    
    # 音频模态数据
    voice_embedding = torch.randn(batch_size, feat_dim)
    
    return {
        'visual': (proposals_feats, positive_indices, padding_mask, support_mask_feat),
        'text': text_embedding,
        'voice': voice_embedding
    }
def test_different_modality_combinations():
    """
    测试所有可能的模态组合
    """
    # 模型初始化
    model = ContrastiveFusionModule(
        feat_dim=256,
        hidden_dim=256,
        num_heads=8,
        dropout=0.1,
        temperature=0.07
    )
    
    # 创建测试数据
    test_data = create_test_data(batch_size=4)
    
    print("\n=== 测试所有模态组合 ===")
    
    # 1. 测试单模态
    print("\n=== 单模态测试 ===")
    
    # 1.1 只有视觉
    print("\n1.1 测试视觉模态:")
    visual_only = {'visual': test_data['visual']}
    outputs_visual = model(visual_only)
    print(f"HQ Token shape: {outputs_visual[0].shape}")
    print(f"Enhanced features shape: {outputs_visual[1].shape}")
    print(f"Loss: {outputs_visual[2]:.4f}")
    
    # 1.2 只有文本
    print("\n1.2 测试文本模态:")
    text_only = {'text': test_data['text']}
    outputs_text = model(text_only)
    print(f"HQ Token shape: {outputs_text[0].shape}")
    print(f"Enhanced features shape: {outputs_text[1].shape}")
    print(f"Loss: {outputs_text[2]:.4f}")
    
    # 1.3 只有音频
    print("\n1.3 测试音频模态:")
    voice_only = {'voice': test_data['voice']}
    outputs_voice = model(voice_only)
    print(f"HQ Token shape: {outputs_voice[0].shape}")
    print(f"Enhanced features shape: {outputs_voice[1].shape}")
    print(f"Loss: {outputs_voice[2]:.4f}")
    
    # 2. 测试双模态
    print("\n=== 双模态测试 ===")
    
    # 2.1 视觉+文本
    print("\n2.1 测试视觉+文本模态:")
    visual_text = {
        'visual': test_data['visual'],
        'text': test_data['text']
    }
    outputs_visual_text = model(visual_text)
    print(f"HQ Token shape: {outputs_visual_text[0].shape}")
    print(f"Enhanced features shape: {outputs_visual_text[1].shape}")
    print(f"Loss: {outputs_visual_text[2]:.4f}")
    
    # 2.2 视觉+音频
    print("\n2.2 测试视觉+音频模态:")
    visual_voice = {
        'visual': test_data['visual'],
        'voice': test_data['voice']
    }
    outputs_visual_voice = model(visual_voice)
    print(f"HQ Token shape: {outputs_visual_voice[0].shape}")
    print(f"Enhanced features shape: {outputs_visual_voice[1].shape}")
    print(f"Loss: {outputs_visual_voice[2]:.4f}")
    
    # 2.3 文本+音频
    print("\n2.3 测试文本+音频模态:")
    text_voice = {
        'text': test_data['text'],
        'voice': test_data['voice']
    }
    outputs_text_voice = model(text_voice)
    print(f"HQ Token shape: {outputs_text_voice[0].shape}")
    print(f"Enhanced features shape: {outputs_text_voice[1].shape}")
    print(f"Loss: {outputs_text_voice[2]:.4f}")
    
    # 3. 测试三模态
    print("\n=== 三模态测试 ===")
    print("\n3.1 测试视觉+文本+音频模态:")
    outputs_all = model(test_data)
    print(f"HQ Token shape: {outputs_all[0].shape}")
    print(f"Enhanced features shape: {outputs_all[1].shape}")
    print(f"Loss: {outputs_all[2]:.4f}")
    
    # 打印每个特征张量的设备位置
    print("\n=== 设备检查 ===")
    print(f"Visual features device: {test_data['visual'][0].device}")
    print(f"Text features device: {test_data['text'].device}")
    print(f"Voice features device: {test_data['voice'].device}")

def test_model_training():
    """
    测试模型训练
    """
    print("\n=== 测试模型训练 ===")
    
    # 模型初始化
    model = ContrastiveFusionModule(
        feat_dim=256,
        hidden_dim=256,
        num_heads=8,
        dropout=0.1,
        temperature=0.07
    )
    
    # 优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # 简单训练循环
    for epoch in range(10):
        # 创建批次数据
        batch_data = create_test_data(batch_size=4)
        
        # 前向传播
        optimizer.zero_grad()
        hq_token, enhanced_feats, loss = model(batch_data)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")

if __name__ == "__main__":
    # 设置随机种子以保证可重复性
    torch.manual_seed(42)
    
    print("开始测试ContrastiveFusionModule...")
    
    # 测试不同模态组合
    test_different_modality_combinations()
    
    # 测试模型训练
    test_model_training()








