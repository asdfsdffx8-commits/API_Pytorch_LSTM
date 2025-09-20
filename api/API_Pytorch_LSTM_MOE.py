import time

import numpy as np
import torch
from flask import jsonify
from sklearn.preprocessing import MaxAbsScaler

# 假设模型结构和数据集定义在同一个文件或模块中
from pytorch.LSTM.model.PytorchStockLSTM03 import PytorchStockLSTM03


#  LSTM 层数 为三
class API_Pytorch_LSTM_MOE():

    def __init__(self, executor):
        self.executor = executor

        # 3️⃣ 加载保存的模型权重
        model_path = '/home/cat/result/v92_stock_lstm_model_110000.pth'
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dict = torch.load(model_path, map_location=device, weights_only=True)

        params = self.infer_model_params_from_state_dict(dict)
        input_size = params['input_size']
        hidden_size = params['hidden_size']
        num_layers = params['num_layers']
        dropout = 0.2  # 你训练时用的dropout

        # 模型初始化时传入num_experts
        model = PytorchStockLSTM03(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            num_experts=params.get('num_experts', 19)  # 新增：加载专家数量
        ).to(device)

        model.load_state_dict(dict)
        model.eval()  # ⚠️ 切换到评估模式（关闭dropout、batchnorm等）

        print(f"✅ 模型已成功从 {model_path} 加载！")
        print(f"模型结构：{model}")

        self.modelx = model

    @staticmethod
    def infer_model_params_from_state_dict(state_dict):
        params = {}
        # 1. LSTM核心参数
        if 'lstm.weight_ih_l0' in state_dict:
            lstm_weight = state_dict['lstm.weight_ih_l0']
            params['hidden_size'] = lstm_weight.shape[0] // 4
            params['lstm_input_size'] = lstm_weight.shape[1]
        else:
            # LSTM参数缺失时，用默认值保底
            params['hidden_size'] = 128
            params['lstm_input_size'] = 128

        # 2. LSTM层数
        params['num_layers'] = sum(1 for k in state_dict.keys() if k.startswith('lstm.weight_ih_l')) or 2  # 默认2层

        # 3. 专家网络参数推断（核心：确保input_size必生成）
        expert_keys = [k for k in state_dict.keys() if k.startswith('experts.') and '.mlp.0.weight' in k]
        params['num_experts'] = 4  # 初始默认值
        params['expert_hidden'] = 64  # 初始默认值

        if expert_keys:
            # 3.1 从专家参数推断
            expert_indices = [int(k.split('.')[1]) for k in expert_keys]
            params['num_experts'] = max(expert_indices) + 1
            first_expert_mlp_weight = state_dict[expert_keys[0]]
            params['expert_hidden'] = first_expert_mlp_weight.shape[0]
            first_expert_input_dim = first_expert_mlp_weight.shape[1]
            params['input_size'] = first_expert_input_dim * params['num_experts']
        else:
            # 3.2 专家参数缺失时，从聚合层反推（若聚合层存在）
            if 'expert_agg.weight' in state_dict:
                agg_weight = state_dict['expert_agg.weight']
                agg_input_dim = agg_weight.shape[1]  # 聚合层输入维度 = 专家数 × (expert_hidden//2)
                single_expert_output_dim = params['expert_hidden'] // 2
                params['num_experts'] = agg_input_dim // single_expert_output_dim  # 反推专家数
                # 假设单个专家处理9维特征（36维均分4专家），可根据实际场景调整
                params['input_size'] = 9 * params['num_experts']
            else:
                # 3.3 终极保底：直接指定input_size（与你的数据匹配）
                params['input_size'] = 36

        # 4. dropout默认值
        params['dropout'] = 0.2

        return params

    def normalize_batch(self, batch: torch.Tensor) -> torch.Tensor:
        batch_np = batch.cpu().numpy()
        normalized_list = []

        for sample in batch_np:
            # scaler = MinMaxScaler(feature_range=(-1, 1))
            scaler = MaxAbsScaler()
            normalized_sample = scaler.fit_transform(sample)
            normalized_list.append(normalized_sample)

        normalized_batch = np.stack(normalized_list, axis=0)
        return torch.tensor(normalized_batch, dtype=torch.float32)

    def process_batch(self, model, batch):
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        batch_normalized = self.normalize_batch(batch).to(device, non_blocking=True)
        with torch.no_grad():
            outputs = model(batch_normalized)
            return outputs.flatten().tolist()

    def prediction(self, data):
        start_time = time.time()
        # list类型
        features = eval(data['features'])

        numpy_array = np.array(features)

        batch_x = torch.tensor(numpy_array[:, :, 1:numpy_array.shape[2] - 1], dtype=torch.float32)
        batch_size = 10  # 可以根据实际情况调整
        batches = [batch_x[i:i + batch_size] for i in range(0, len(batch_x), batch_size)]
        results = []
        futures = [self.executor.submit(self.process_batch, self.modelx, batch) for batch in batches]
        for future in futures:
            results.extend(future.result())

        total_time = time.time() - start_time
        print(data['pdparams'] + "  输入数据:" + str(len(numpy_array)) + "  耗时:" + str(round(total_time, 2)) + "S")
        return jsonify(results)
