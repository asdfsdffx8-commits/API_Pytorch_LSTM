import torch
import torch.nn as nn
import torch.nn.functional as F

class PytorchStockLSTM02(nn.Module):
    def __init__(self, input_size=36, hidden_size=128, num_layers=2, output_size=1, dropout=0.2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # ✅ LSTM 层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )

        # ✅ LayerNorm + Dropout
        self.ln = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

        # ✅ Attention 机制
        self.attention = nn.Linear(hidden_size, 1)

        # ✅ 多层 MLP 输出
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_size),
            # nn.Tanh()  # ✅ 限制输出范围（如预测涨跌幅）
        )

    def forward(self, x):
        out, _ = self.lstm(x)  # (batch, seq_len, hidden_size)

        out = self.ln(out)
        out = self.dropout(out)

        # ✅ Attention 加权
        attn_weights = F.softmax(self.attention(out), dim=1)  # (batch, seq_len, 1)
        context = torch.sum(attn_weights * out, dim=1)        # (batch, hidden_size)

        out = self.fc(context)  # (batch, output_size)
        return out