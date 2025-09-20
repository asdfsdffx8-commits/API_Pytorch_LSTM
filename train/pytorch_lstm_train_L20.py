import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from pytorch.LSTM.model.PytorchStockLSTM02 import PytorchStockLSTM
from pytorch.LSTM.utils.data_utils import StockDataset
import argparse
from pytorch.LSTM.utils.logger import logger
# 设置随机种子，保证结果可复现
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

def train_model(model, train_loader, criterion, optimizer, device, epochs):
    model.train()
    train_losses = []
    total_time = 0.0
    start_time = time.time()
    scaler = torch.amp.GradScaler('cuda')

    # ✅ 添加学习率调度器 👇（推荐 ReduceLROnPlateau）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',           # 监控 loss，越小越好
        factor=0.5,           # 学习率乘以 0.5
        patience=20,          # 连续20个epoch没改善才降
        min_lr=1e-7
    )

    for epoch in range(epochs):
        running_loss = 0.0
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                outputs = model(data)
                #平权 MSE
                loss = criterion(outputs, target)
                # 特定维度的损失加权修正 加权MSE
                # weights = torch.clamp(1.0 + 10.0 * torch.abs(target), min=0.5, max=5.0)
                # loss = torch.mean(weights * (outputs.squeeze() - target) ** 2)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)

        # ✅ 在每个 epoch 结束后，调度器根据 loss 调整学习率 👇
        scheduler.step(epoch_loss)  # ⚠️ 注意：ReduceLROnPlateau 需要传入监控指标！

        if (epoch + 1) % 10 == 0:
            epoch_time = time.time() - start_time
            total_time += epoch_time
            current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            current_lr = optimizer.param_groups[0]['lr']  # 获取当前学习率
            logger.info(f'[{current_time}] Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.6f}, 'f'Epoch Time: {epoch_time:.2f}s, Total Time: {total_time:.2f}s | LR: {current_lr:.2e}')
            start_time = time.time()
            if (epoch + 1) % 100 == 0:
                torch.save(model.state_dict(), "stock_lstm_model_"+str(epoch + 1)+".pth")


    return train_losses

# 5. 主函数
def main():
    logger.info("🚀 开始训练股票预测 LSTM 模型...")
    sequence_length = 60  # 使用过去60天的数据预测下一天
    batch_size = 2048
    hidden_size = 128
    num_layers = 2
    dropout = 0.2
    learning_rate = 0.001
    test_size = 0.0

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=200, help='训练轮数')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dataset, test_dataset, scaler, dates, input_size = StockDataset.load_from_directory("LSTM模型_V9", sequence_length, test_size)
    train_loader = DataLoader(train_dataset,batch_size,shuffle=False,num_workers=32 ,pin_memory=True,prefetch_factor=4,persistent_workers=True)

    model = PytorchStockLSTM(input_size=input_size, hidden_size=hidden_size,num_layers=num_layers,dropout=dropout).to(device)
    if torch.cuda.device_count() > 1:
        logger.info(f"🎉 使用 {torch.cuda.device_count()} 个 GPU 进行训练！")
        model = nn.DataParallel(model)  # 自动并行化

    logger.info("开始训练模型...")
    train_losses = train_model(model, train_loader, nn.MSELoss(), optim.Adam(model.parameters(), lr=learning_rate), device,  epochs=args.epochs)

    logger.info("保存模型...")
    torch.save(model.state_dict(), "stock_lstm_model.pth")
    logger.info("模型已保存为 'stock_lstm_model.pth'")

if __name__ == "__main__":

    main()
