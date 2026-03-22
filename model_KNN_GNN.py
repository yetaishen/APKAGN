from inspect import Parameter

import torch as th
import torch.nn as nn
from torch_geometric.nn.inits import glorot
from torch_geometric.utils import dense_to_sparse
from torch.nn import Linear
import torch.nn.functional as F
from scipy import spatial
from typing import Optional, Tuple
import torch
from torch_scatter import scatter_add

from model_De_Prop import DeProp
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GATv2Conv, MessagePassing


class APKAGN(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, dropout=0.05):
        super().__init__()
        # 特征编码器
        self.encoder = GATv2Conv(in_dim, hid_dim, dropout=dropout)
        # 局部传播
        self.ap_propagator = Prop(hid_dim, hid_dim, dropout=dropout,)
        # KNN 全局聚合
        self.knn_prop = KNNProp(hid_dim, dropout=dropout)
        # 动态融合门控
        self.fusion_heads = 4
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * hid_dim, hid_dim * self.fusion_heads),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hid_dim * self.fusion_heads, hid_dim),
            nn.Sigmoid()
        )
        # 分类器
        self.classifier = nn.Linear(hid_dim, out_dim)
    def forward(self, x, edge_index):
        # 特征编码
        h = self.encoder(x, edge_index)
        # 局部传播
        h_local = self.ap_propagator(h, edge_index)
        # 全局聚合
        h_global = self.knn_prop(h, edge_index)
        # 动态特征融合
        gate = self.fusion_gate(torch.cat([h_local, h_global], dim=1))
        fused = gate * h_local + (1 - gate) * h_global
        # 残差连接与分类
        output = self.classifier(fused + h)
        return F.log_softmax(output, dim=1)
class KNNProp(nn.Module):
    def __init__(self, in_channels, dropout=0.05):
        super().__init__()
        self.in_channels = in_channels
        self.dropout = dropout
        # 单一子空间投影
        # self.subspace_proj = nn.Parameter(torch.Tensor(in_channels, in_channels // 2))
        self.subspace_projs = nn.ParameterList([
            nn.Parameter(torch.Tensor(in_channels, in_channels // 2)),  # 尺度1
            nn.Parameter(torch.Tensor(in_channels, in_channels // 3)),  # 尺度2
            nn.Parameter(torch.Tensor(in_channels, in_channels // 4))  # 尺度3
        ])
        self.subspace_weights = nn.Parameter(torch.ones(3))
        # 动态 K 预测
        self.k_predictor = nn.Linear(in_channels, 4)
        self.k_candidates = torch.tensor([5, 10, 15, 20], dtype=torch.float32)
        self.max_k = 20
        # 注意力层
        self.knn_attn = nn.Linear(2 * in_channels, 1)
        self.reset_parameters()
    def reset_parameters(self):
        for proj in self.subspace_projs:
            nn.init.xavier_uniform_(proj)
        nn.init.xavier_uniform_(self.k_predictor.weight)
        nn.init.xavier_uniform_(self.knn_attn.weight)
        nn.init.zeros_(self.k_predictor.bias)
        nn.init.zeros_(self.knn_attn.bias)
    def forward(self, x, edge_index):
        # 子空间投影
        sub_feats = []
        for proj in self.subspace_projs:
            sub_feat = F.normalize(torch.mm(x, proj), p=2, dim=1)
            sub_feats.append(torch.cdist(sub_feat, sub_feat))
        sim_matrix = sum([w * m for w, m in zip(
            F.softmax(self.subspace_weights, dim=0),
            sub_feats
        )])
        # 计算图密度
        num_nodes = x.size(0)
        num_edges = edge_index.size(1) // 2
        density = min(1.0, num_edges / (num_nodes * 10.0))
        # 预测动态 K
        k_weights = F.softmax(self.k_predictor(x), dim=-1)  # [N, 4]
        k_values = (k_weights @ self.k_candidates.to(x.device)).unsqueeze(-1)  # [N, 1]
        k_values = k_values * (1 - density) + self.max_k * density
        k_values = torch.round(k_values).long().clamp(min=5, max=self.max_k)  # [N, 1]
        # KNN 聚合
        max_k = k_values.max().item()
        knn_idx = sim_matrix.topk(max_k, largest=False)[1]  # [N, max_k]
        h_knn = x[knn_idx]  # [N, max_k, in_channels]
        h_center = x.unsqueeze(1).expand(-1, max_k, -1)  # [N, max_k, in_channels]
        attn_input = torch.cat([h_center, h_knn], dim=-1)  # [N, max_k, 2*in_channels]
        attn_scores = F.softmax(self.knn_attn(attn_input), dim=1)  # [N, max_k, 1]
        mask = torch.arange(max_k, device=x.device).expand(num_nodes, -1) < k_values
        attn_scores = attn_scores * mask.unsqueeze(-1).float()
        h_global = (attn_scores * h_knn).sum(dim=1) / (attn_scores.sum(dim=1) + 1e-8)
        return F.dropout(h_global, p=self.dropout, training=self.training)
def gcn_norm(edge_index, edge_weight=None, num_nodes=None ,dtype=None):
    # 自动计算节点数量（如果没有显式给出）
    num_nodes = int(edge_index.max()) + 1 if num_nodes is None else num_nodes
    # 初始化边权重（默认全1）
    if edge_weight is None:
        edge_weight = torch.ones((edge_index.size(1),), dtype=dtype,device=edge_index.device)
    # 计算对称归一化系数 D^(-1/2)AD^(-1/2)
    row, col = edge_index[0], edge_index[1]  # 边的源节点和目标节点
    deg = scatter_add(edge_weight, col, dim=0, dim_size=num_nodes)  # 计算节点度
    deg_inv_sqrt = deg.pow_(-0.5)  # 度矩阵的-1/2次方
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float('inf'), 0)  # 处理无穷大值
    return edge_index, deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]  # 返回归一化后的边权重
class Prop(MessagePassing):
    def __init__(self,in_features,hidden_size,dropout,K=4,step_embed_size=16):  # 参数名修正为in_features
        super(Prop, self).__init__(aggr='add')
        self.in_features = in_features
        self.dropout=dropout
        self.K = K
        # GRU门控模块（输入：特征+步骤嵌入，输出：隐藏状态）
        self.step_embeds = nn.Embedding(K, step_embed_size)
        self.gru = nn.GRUCell(in_features + step_embed_size, hidden_size)
        self.stop_linear = nn.Linear(hidden_size, 1)
        self.weight_predictor = nn.Linear(in_features, K + 1)
        self.beta = nn.Parameter(torch.tensor(0.7))
        self.bias = nn.Parameter(torch.Tensor(in_features))
        self.reset_parameters()
        self.linear=Linear((K+1)*in_features, hidden_size)
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight_predictor.weight)
        nn.init.zeros_(self.weight_predictor.bias)
        nn.init.zeros_(self.bias)

    def forward(self, x, edge_index, edge_weight=None):
        edge_index, norm = gcn_norm(edge_index, edge_weight, x.size(0), dtype=x.dtype)
        preds = [x]
        for k in range(self.K):
            x_prev = x  # 保留前一层特征
            # Step 1: 执行消息传播
            x_propagated = self.propagate(edge_index, x=x_prev, norm=norm)
            # Step 2: 生成停止概率p_i^k
            step_embed = self.step_embeds(torch.tensor(k, device=x.device))  # [step_embed_size]
            step_embed = step_embed.unsqueeze(0).expand(x.size(0), -1)  # [N, step_embed_size]
            gru_input = torch.cat([x_prev, step_embed], dim=1)  # [N, in_feat+step_embed]
            hidden = self.gru(gru_input)  # [N, hidden_size]
            p = torch.sigmoid(self.stop_linear(hidden))  # [N, 1]
            # Step 3: 混合历史特征与传播结果
            x = p * x_prev + (1 - p) * x_propagated  # 自适应调整传播深度
            preds.append(x)
        preds_stacked = torch.stack(preds, dim=1)  # [N, K+1, in_features]
        out = self.linear(preds_stacked.view(x.size(0), -1))  # [N, hidden_size]
        out = out + self.bias
        return F.dropout(out, p=self.dropout, training=self.training)
    def message(self, x_j, norm):
        return norm.view(-1, 1) * x_j
class Predicter(nn.Module):
    def __init__(self, G, adj_train, hid_dim, n_class, num_diseases, num_mirnas, out_dim, dropout):
        super(Predicter, self).__init__()
        self.G = G
        self.adj_train = adj_train
        self.hid_dim = hid_dim
        self.n_class = n_class
        self.num_diseases = num_diseases
        self.num_mirnas = num_mirnas
        self.disease_nodes = G.filter_nodes(lambda nodes: nodes.data['type'] == 1)
        self.mirna_nodes = G.filter_nodes(lambda nodes: nodes.data['type'] == 0)
        self.m_fc = nn.Linear(G.ndata['m_sim'].shape[1], hid_dim, bias=False)
        nn.init.kaiming_normal_(self.m_fc.weight, mode='fan_in', nonlinearity='relu')
        self.d_fc = nn.Linear(G.ndata['d_sim'].shape[1], hid_dim, bias=False)
        nn.init.kaiming_normal_(self.d_fc.weight, mode='fan_in', nonlinearity='relu')
        self.m_fc1 = nn.Linear(out_dim + n_class, out_dim)
        self.d_fc1 = nn.Linear(out_dim + n_class, out_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout = dropout
        # 自适应融合门控
        self.gate = nn.Linear(2 * hid_dim, hid_dim)
        self.apkdan = APKAGN(hid_dim, hid_dim, out_dim)
        self.predict = nn.Linear(out_dim * 2, 1)
        nn.init.xavier_uniform_(self.predict.weight)
        nn.init.constant_(self.predict.bias, 0.0)
    def forward(self, src, tar):
        self.G.apply_nodes(lambda nodes: {'z': self.dropout1(self.d_fc(nodes.data['d_sim']))}, self.disease_nodes)
        self.G.apply_nodes(lambda nodes: {'z': self.dropout1(self.m_fc(nodes.data['m_sim']))}, self.mirna_nodes)
        feats = self.G.ndata.pop('z')
        x = feats
        nonzero_indices = torch.nonzero(self.adj_train)
        edge_index = nonzero_indices.t().contiguous()
        h = self.apkdan(x, edge_index)
        h_d = th.cat((h[:self.num_diseases], feats[:self.num_diseases]), dim=1)  # 383,128
        h_m = th.cat((h[self.num_diseases:], feats[self.num_diseases:]), dim=1)
        h_m = self.dropout1(F.elu(self.m_fc1(h_m)))  # (495,64)
        h_d = self.dropout1(F.elu(self.d_fc1(h_d)))
        # # (878,64)
        h = th.cat((h_d, h_m), dim=0)
        # 这里的disease和mirnas就是顶点，其对应位置就顶点之间存在边的label：0或者1
        h_src = h[src]  # 每个节点对应的特征一共是17376个(17376,64)
        h_tar = h[tar]
        h_concat = th.cat((h_src, h_tar), 1)  # (17376,128)
        predict_score = th.sigmoid(self.predict(h_concat))  # (17376,1),将其输出为(0,1)的值
        return predict_score

