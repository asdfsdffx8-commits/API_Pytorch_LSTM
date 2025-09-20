import os
import pickle
import platform
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MaxAbsScaler
from torch.utils.data import Dataset, Subset

from pytorch.LSTM.utils.logger import logging


class StockDataset(Dataset):
    def __init__(self, feature_data, target_data, sequence_length=60, dates=None):
        self.feature_data = torch.tensor(feature_data, dtype=torch.float32).share_memory_()
        self.target_data = torch.tensor(target_data, dtype=torch.float32).share_memory_()
        self.sequence_length = sequence_length
        self.dates = dates  # 可选：用于分析

    def __getitem__(self, idx):
        return self.feature_data[idx], self.target_data[idx]

    def __len__(self):
        return len(self.feature_data)

    @property
    def input_size(self):
        return self.feature_data.shape[2]  # [N, seq, features] → features

    @classmethod
    def _process_single_stock(cls, csv_file, data_path, sequence_length, feature_cols, target_col, stock_code):
        """处理单个股票文件，返回样本列表"""
        file_path = os.path.join(data_path, csv_file)
        x_list = []
        y_list = []
        date_list = []
        stock_list = []

        try:
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'], format='%Y%m%d')
            df = df.sort_values('Date').reset_index(drop=True)

            numeric_cols = [col for col in df.columns if col != 'Date']

            # 推断特征列和目标列
            if feature_cols is None and target_col is None:
                target_col = 'Future'
                if target_col not in numeric_cols:
                    logging.warning(f"股票 {stock_code} 缺少默认目标列 'Future'，跳过")
                    return [], [], [], []
                use_feature_cols = [col for col in numeric_cols if col != target_col]
            else:
                if target_col is None:
                    raise ValueError("必须指定 target_col")
                if target_col not in numeric_cols:
                    logging.warning(f"股票 {stock_code} 缺少目标列 '{target_col}'，跳过")
                    return [], [], [], []
                use_feature_cols = feature_cols if feature_cols else [col for col in numeric_cols if col != target_col]

            feature_data = df[use_feature_cols].values  # (N, F)
            target_data = df[target_col].values  # (N,)

            n_samples = len(feature_data) - sequence_length
            if n_samples <= 0:
                logging.warning(f"股票 {stock_code} 数据不足，跳过")
                return [], [], [], []

            # 滚动窗口归一化：每个样本独立归一化
            for i in range(n_samples):
                window_feature = feature_data[i:i + sequence_length]
                # scaler = MinMaxScaler(feature_range=(-1, 1))
                scaler = MaxAbsScaler()
                scaled_window = scaler.fit_transform(window_feature)

                y_sample = target_data[i + sequence_length]
                date_sample = df['Date'].iloc[i + sequence_length]

                x_list.append(scaled_window)
                y_list.append(y_sample)
                date_list.append(date_sample)
                stock_list.append(stock_code)

            logging.info(f"✅ 股票 {stock_code}: 构造了 {n_samples} 个样本")
            return x_list, y_list, date_list, stock_list

        except Exception as e:
            logging.error(f"加载股票 {csv_file} 失败: {e}")
            return [], [], [], []

    @classmethod
    def load_from_directory_raw(cls, dir_path, sequence_length=60, test_size=0.2, feature_cols=None, target_col=None,
                                max_workers=4):
        if platform.system() == "Linux":
            data_path = '/home/cat/zdata/' + dir_path
        else:
            # data_path = ProjectPath.getStockXDataPath(dir_path)
            data_path = '/home/cat/zdata/' + dir_path
        csv_files = [f for f in os.listdir(data_path) if f.endswith('.csv')]
        if not csv_files:
            raise ValueError(f"目录 {dir_path} 中没有找到CSV文件！")

        all_x = []
        all_y = []
        all_dates = []
        stock_info = []

        # 使用多线程并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    cls._process_single_stock,
                    csv_file,
                    data_path,
                    sequence_length,
                    feature_cols,
                    target_col,
                    os.path.splitext(csv_file)[0]
                ): csv_file for csv_file in csv_files
            }

            for future in as_completed(futures):
                csv_file = futures[future]
                try:
                    x_list, y_list, date_list, stock_list = future.result()
                    all_x.extend(x_list)
                    all_y.extend(y_list)
                    all_dates.extend(date_list)
                    stock_info.extend(stock_list)
                except Exception as e:
                    logging.error(f"处理 {csv_file} 时发生异常: {e}")

        if len(all_x) == 0:
            raise ValueError("没有成功加载任何股票数据！")

        all_x = np.stack(all_x, axis=0)  # (total_samples, seq_len, features)
        all_y = np.array(all_y).reshape(-1, 1)  # (total_samples, 1)

        logging.info(f"📊 总共构造样本数: {len(all_x)}，特征维度: {all_x.shape[2]}")

        # 按时间顺序划分训练/测试集（全局排序）
        df_all = pd.DataFrame({
            'date': all_dates,
            'stock': stock_info,
            'index': range(len(all_dates))
        }).sort_values('date').reset_index(drop=True)

        split_idx = int(len(df_all) * (1 - test_size))
        train_indices = df_all.iloc[:split_idx]['index'].values
        test_indices = df_all.iloc[split_idx:]['index'].values

        # 创建完整数据集
        full_dataset = cls(all_x, all_y, sequence_length, all_dates)

        # 使用 Subset 手动划分
        train_dataset = Subset(full_dataset, train_indices)
        test_dataset = Subset(full_dataset, test_indices)

        logging.info(f"🧮 训练集样本数: {len(train_dataset)}, 测试集样本数: {len(test_dataset)}")

        return train_dataset, test_dataset, None, all_dates, full_dataset.input_size

    @classmethod
    def load_from_directory(cls, dir_path: str, sequence_length=60, test_size=0.2, feature_cols=None, target_col=None,
                            max_workers=4):
        # 👇👇👇 自动生成缓存文件名 👇👇👇
        cache_file = f"/home/cat/cache/{dir_path.replace('/', '_')}_{sequence_length}_{int(test_size * 100)}.pkl"

        # 检查缓存是否存在
        if os.path.exists(cache_file):
            print(f"💾 从缓存加载: {cache_file}")
            with open(cache_file, 'rb') as f:
                return pickle.load(f)

        # 缓存不存在 → 构建原始数据（你原来的逻辑）
        print(f"🔄 缓存未命中，构建数据集...")
        train_dataset, test_dataset, scaler, dates, input_size = cls.load_from_directory_raw(dir_path, sequence_length,
                                                                                             test_size, feature_cols,
                                                                                             target_col)

        # 保存缓存
        os.makedirs("/home/cat/cache", exist_ok=True)
        with open(cache_file, 'wb') as f:
            pickle.dump((train_dataset, test_dataset, scaler, dates, input_size), f)
        print(f"✅ 缓存已保存: {cache_file}")

        return train_dataset, test_dataset, scaler, dates, input_size
