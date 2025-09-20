import time

import numpy as np
import torch
from flask import jsonify
from sklearn.preprocessing import MaxAbsScaler
from sklearn.preprocessing import MinMaxScaler
from pytorch.LSTM.model.PytorchStockLSTM02 import PytorchStockLSTM02


#  LSTM 层数 为三
class API_Pytorch_LSTM():

    def __init__(self, executor):
        self.executor = executor

        # 3️⃣ 加载保存的模型权重
        model_path = '/home/cat/result/v9_stock_lstm_model_9700_20250917.pth'
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        dict = torch.load(model_path, map_location=device, weights_only=True)

        params = self.infer_model_params_from_state_dict(dict)
        input_size = params['input_size']
        hidden_size = params['hidden_size']
        num_layers = params['num_layers']
        dropout = 0.2  # 你训练时用的dropout

        model = PytorchStockLSTM02(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout
        ).to(device)

        model.load_state_dict(dict)
        model.eval()  # ⚠️ 切换到评估模式（关闭dropout、batchnorm等）

        print(f"✅ 模型已成功从 {model_path} 加载！")
        print(f"模型结构：{model}")

        self.modelx = model

    @staticmethod
    def infer_model_params_from_state_dict(state_dict):
        params = {}
        if 'lstm.weight_ih_l0' in state_dict:
            w = state_dict['lstm.weight_ih_l0']
            params['hidden_size'] = w.shape[0] // 4
            params['input_size'] = w.shape[1]
        if 'fc.weight' in state_dict:
            params['output_size'] = state_dict['fc.weight'].shape[0]
        params['num_layers'] = sum(1 for k in state_dict.keys() if k.startswith('lstm.weight_ih_l'))
        params['dropout'] = 0.0  # 默认值，无法推断
        return params

    def normalize_batch(self, batch: torch.Tensor) -> torch.Tensor:
        batch_np = batch.cpu().numpy()
        normalized_list = []

        for sample in batch_np:
            scaler = MinMaxScaler(feature_range=(-1, 1))
            # scaler = MaxAbsScaler()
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
