import torch
import torch.nn as nn
import torch.nn.functional as F


class Expert(nn.Module):
    """专家网络：专注于处理特定一组原始特征"""

    def __init__(self, input_dim, expert_hidden=64, dropout=0.2):
        super().__init__()
        self.expert_hidden = expert_hidden  # 新增：记录专家输出维度，便于后续计算
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, expert_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(expert_hidden, expert_hidden // 2),  # 单个专家输出维度：expert_hidden//2
            nn.ReLU()
        )

    def forward(self, x):
        return self.mlp(x)


class PytorchStockLSTM03(nn.Module):
    def __init__(self,
                 input_size=36,
                 hidden_size=128,
                 num_layers=2,
                 dropout=0.2,
                 num_experts=4,
                 expert_hidden=64,  # 新增：统一专家网络隐藏层维度
                 feature_groups=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.expert_hidden = expert_hidden

        # 1. 处理特征分组：确保输入特征能均分（避免维度不匹配）
        if feature_groups is None:
            # 均分36个特征到num_experts个专家（36必须能被num_experts整除，这里4个专家→每组9个特征）
            assert input_size % num_experts == 0, f"输入特征数{input_size}需能被专家数{num_experts}整除"
            group_size = input_size // num_experts
            self.feature_groups = [list(range(i * group_size, (i + 1) * group_size)) for i in range(num_experts)]
        else:
            self.feature_groups = feature_groups
            # 验证特征分组总维度是否等于输入特征数
            total_dim = sum(len(group) for group in feature_groups)
            assert total_dim == input_size, f"特征分组总维度{total_dim}≠输入特征数{input_size}"

        # 2. 前置专家网络：每个专家处理一组特征
        self.experts = nn.ModuleList([
            Expert(input_dim=len(group), expert_hidden=expert_hidden, dropout=dropout)
            for group in self.feature_groups
        ])

        # 3. 专家输出聚合层：计算逻辑修正！
        # 输入维度 = 专家数量 × 单个专家输出维度（expert_hidden//2）
        self.expert_agg_input_dim = num_experts * (expert_hidden // 2)
        self.expert_agg = nn.Linear(
            in_features=self.expert_agg_input_dim,  # 修正：正确的输入维度
            out_features=hidden_size  # 输出维度匹配LSTM输入维度
        )

        # 4. LSTM层
        self.lstm = nn.LSTM(
            input_size=hidden_size,  # 输入维度=聚合层输出维度
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        # 5. 后续层（层归一化、Attention、输出层）
        self.ln = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.attention = nn.Linear(hidden_size, 1)
        self.output_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (batch, seq_len, input_size=36) → 输入数据维度
        batch_size, seq_len, _ = x.shape

        # 1. 专家网络处理各自特征组
        expert_outputs = []
        for i, group in enumerate(self.feature_groups):
            # 提取当前专家的输入特征组：(batch, seq_len, 单个特征组维度)
            expert_input = x[..., group]
            # 专家输出：(batch, seq_len, 单个专家输出维度)
            expert_out = self.experts[i](expert_input)
            expert_outputs.append(expert_out)

        # 2. 拼接所有专家输出：(batch, seq_len, 专家数量×单个专家输出维度)
        # 例：4个专家×32输出维度 → 128维度，匹配expert_agg_input_dim
        expert_concat = torch.cat(expert_outputs, dim=-1)
        # 验证拼接后维度是否正确（避免隐性错误）
        assert expert_concat.shape[-1] == self.expert_agg_input_dim, \
            f"专家拼接维度{expert_concat.shape[-1]}≠聚合层输入维度{self.expert_agg_input_dim}"

        # 3. 聚合专家输出：映射到LSTM输入维度
        lstm_input = self.expert_agg(expert_concat)  # (batch, seq_len, hidden_size=128)

        # 4. LSTM时序建模
        out, _ = self.lstm(lstm_input)  # (batch, seq_len, hidden_size=128)

        # 5. 层归一化 + Dropout
        out = self.ln(out)
        out = self.dropout(out)

        # 6. Attention机制：聚焦关键时间步
        attn_weights = F.softmax(self.attention(out), dim=1)  # (batch, seq_len, 1)
        context = torch.sum(attn_weights * out, dim=1)  # (batch, hidden_size=128)

        # 7. 最终预测输出
        final_output = self.output_layer(context)  # (batch, 1)
        return final_output