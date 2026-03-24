import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import random
import sys
import copy
import os
import pickle
from typing import Dict, Any, List, Tuple, Optional
from collections import deque
from torch_geometric.utils import dropout_edge, subgraph
from torch_geometric.nn import GCNConv, BatchNorm

def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(42)

class MLPEncoder(nn.Module):
    def __init__(self, input_dim=156, hidden_dim=128, output_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x, edge_index=None):
        return self.net(x)

class GCNEncoderWithoutPooling(nn.Module):
    def __init__(self, input_dim=156, hidden_dim=128, output_dim=64, dropout=0.2):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.dropout = dropout

        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.bns.append(BatchNorm(hidden_dim))
        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.bns.append(BatchNorm(hidden_dim))
        self.convs.append(GCNConv(hidden_dim, output_dim))
        self.bns.append(BatchNorm(output_dim))

    def forward(self, x, edge_index):
        x_res = x
        for i, conv in enumerate(self.convs):
            try:
                x = conv(x, edge_index)
                if torch.isnan(x).any():
                    print(f"[--][GCNEncoder] NaN detected after conv {i}")
                    return x_res  # 修复：返回残差，而非全0，避免梯度消失
                x = self.bns[i](x)
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
                if x.shape == x_res.shape:
                    x = x + x_res
                x = torch.clamp(x, -1e2, 1e2)
                x_res = x
            except Exception as e:
                print(f"[--][GCNEncoder] Exception at layer {i}: {e}")
                return x_res  # 修复：返回残差，跳过该层
        return x

class GraphAugmentation:
    def __init__(self, drop_prob=0.2, feature_mask_prob=0.1):
        self.drop_prob = drop_prob
        self.feature_mask_prob = feature_mask_prob

    def augment_edge_dropout(self, data):
        edge_index, _ = dropout_edge(data.edge_index, p=self.drop_prob, force_undirected=True)
        return data.__class__(x=data.x, edge_index=edge_index)

    def augment_feature_masking(self, data):
        x = data.x.clone()
        mask = torch.rand_like(x) < self.feature_mask_prob
        x[mask] = 0
        return data.__class__(x=x, edge_index=data.edge_index)

    def augment(self, data, strategy='random'):
        if strategy == 'random':
            strategies = ['edge_dropout', 'feature_masking']
            strategy = random.choice(strategies)
        if strategy == 'edge_dropout':
            return self.augment_edge_dropout(data)
        elif strategy == 'feature_masking':
            return self.augment_feature_masking(data)
        else:
            return self.augment_edge_dropout(data)

def info_nce_loss_efficient(anchor_embeddings, positive_embeddings, negative_embeddings, temperature=0.07):
    batch_size, num_negatives, embed_dim = negative_embeddings.shape
    anchor_norm = F.normalize(anchor_embeddings, p=2, dim=-1)
    positive_norm = F.normalize(positive_embeddings, p=2, dim=-1)
    negative_norm = F.normalize(negative_embeddings, p=2, dim=-1)

    pos_sim = torch.sum(anchor_norm * positive_norm, dim=-1)
    neg_sim = torch.bmm(anchor_norm.unsqueeze(1), negative_norm.transpose(1, 2)).squeeze(1)

    pos_sim = pos_sim / temperature
    neg_sim = neg_sim / temperature

    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
    labels = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
    loss = F.cross_entropy(logits, labels)
    return loss

def generate_node_negative_samples(node_embeddings, num_negatives=50):
    num_nodes, embed_dim = node_embeddings.shape
    if num_nodes <= 1:
        noise = torch.randn(1, num_negatives, embed_dim, device=node_embeddings.device) * 0.1
        return node_embeddings.unsqueeze(1) + noise

    num_neg = min(num_negatives, num_nodes - 1)
    negative_embeddings = []
    for i in range(num_nodes):
        # 采样：排除自身，随机选择其他节点作为负样本
        all_indices = torch.arange(num_nodes, device=node_embeddings.device)
        other_indices = all_indices[all_indices != i]
        neg_idx = torch.randperm(len(other_indices))[:num_neg]
        neg_emb = node_embeddings[other_indices[neg_idx]]
        # 不足补零
        if len(neg_emb) < num_neg:
            pad = torch.zeros(num_neg - len(neg_emb), embed_dim, device=node_embeddings.device)
            neg_emb = torch.cat([neg_emb, pad], dim=0)
        negative_embeddings.append(neg_emb)
    return torch.stack(negative_embeddings, dim=0)

def train(model, train_graphs, optimizer, epoch, device, augmentor, num_negatives=50):
    model.train()
    total_loss = 0
    num_batches = len(train_graphs)
    for i, graph in enumerate(train_graphs):
        optimizer.zero_grad()
        x, edge_index = graph.x.to(device), graph.edge_index.to(device)
        aug_graph = augmentor.augment(graph)
        aug_x, aug_edge_index = aug_graph.x.to(device), aug_graph.edge_index.to(device)

        node_emb = model(x, edge_index)
        aug_node_emb = model(aug_x, aug_edge_index)
        if node_emb.shape[0] <= 1: continue

        neg_emb = generate_node_negative_samples(node_emb, num_negatives)
        loss = info_nce_loss_efficient(node_emb, aug_node_emb, neg_emb)
        
        if torch.isnan(loss) or torch.isinf(loss): continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

        if i % 10 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if i % max(1, num_batches // 10) == 0:
            print(f"Epoch {epoch}, Train Batch {i}/{num_batches}, Loss: {loss.item():.4f}")
    return total_loss / max(1, num_batches)

@torch.no_grad()  # 验证时关闭梯度，节省显存+加速
def validate(model, val_graphs, device, augmentor, num_negatives=50):
    model.eval()
    total_loss = 0
    num_batches = len(val_graphs)
    for i, graph in enumerate(val_graphs):
        x, edge_index = graph.x.to(device), graph.edge_index.to(device)
        aug_graph = augmentor.augment(graph)
        aug_x, aug_edge_index = aug_graph.x.to(device), aug_graph.edge_index.to(device)

        node_emb = model(x, edge_index)
        aug_node_emb = model(aug_x, aug_edge_index)
        if node_emb.shape[0] <= 1: continue

        neg_emb = generate_node_negative_samples(node_emb, num_negatives)
        loss = info_nce_loss_efficient(node_emb, aug_node_emb, neg_emb)
        if torch.isnan(loss) or torch.isinf(loss): continue
        total_loss += loss.item()
    return total_loss / max(1, num_batches)

class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.early_stop = False

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

# ===================== 主函数 =====================
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    # 获取模型类型，默认gnn
    model_type = sys.argv[2] if len(sys.argv)>=3 else 'gnn'
    data_path = sys.argv[1] if len(sys.argv)>=2 else './train.pkl'

    # 实例化增强器（全局变量问题解决）
    if model_type == 'mlp':
        augmentor = GraphAugmentation(drop_prob=0.0, feature_mask_prob=0.1)
        model = MLPEncoder(input_dim=156, hidden_dim=128, output_dim=64).to(device)
        model_path = './mlp_models'
    else:
        augmentor = GraphAugmentation(drop_prob=0.2, feature_mask_prob=0.1)
        model = GCNEncoderWithoutPooling(input_dim=156, hidden_dim=128, output_dim=64).to(device)
        model_path = './gcn_models'

    os.makedirs(model_path, exist_ok=True)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=8)

    # 加载数据：划分训练集/验证集 (8:2)
    with open(data_path, 'rb') as f:
        all_graph_data = pickle.load(f)
    random.shuffle(all_graph_data)
    split_idx = int(len(all_graph_data) * 0.8)
    train_graphs = all_graph_data[:split_idx]
    val_graphs = all_graph_data[split_idx:]
    print(f"Total graphs: {len(all_graph_data)}, Train: {len(train_graphs)}, Val: {len(val_graphs)}")

    # 训练参数
    epochs = 100
    num_negatives = 50
    early_stopping = EarlyStopping(patience=15)
    best_val_loss = float('inf')

    # 训练循环
    for epoch in range(epochs):
        train_loss = train(model, train_graphs, optimizer, epoch, device, augmentor, num_negatives)
        val_loss = validate(model, val_graphs, device, augmentor, num_negatives)
        scheduler.step(val_loss)  # 基于验证损失调整学习率，正确逻辑

        print(f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        # 保存最优模型（基于验证损失）
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, os.path.join(model_path, "best_model.pth"))
            print(f"Save Best Model | Val Loss: {best_val_loss:.4f}")

        # 定期保存checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
            }, os.path.join(model_path, f"checkpoint_epoch_{epoch+1}.pth"))

        # 早停检查
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f" Early Stop at Epoch {epoch}, Best Val Loss: {best_val_loss:.4f}")
            break

        # 清理显存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("Training completed! Best Val Loss: {:.4f}".format(best_val_loss))