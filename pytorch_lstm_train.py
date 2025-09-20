import argparse
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from pytorch.LSTM.model.PytorchStockLSTM02 import PytorchStockLSTM02
from pytorch.LSTM.utils.data_utils import StockDataset
from pytorch.LSTM.utils.logger import logger

# 设置随机种子，保证结果可复现
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号


# ==================== 🧪 验证函数 ====================
def validate_model(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for data, target in val_loader:
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            with torch.amp.autocast('cuda'):
                outputs = model(data)
                loss = criterion(outputs, target)

            val_loss += loss.item()

    avg_val_loss = val_loss / len(val_loader)
    return avg_val_loss


def train_model(model, train_loader, test_dataset, criterion, optimizer, device, epochs):
    model.train()
    train_losses = []
    val_losses = []  # 👈 新增：记录验证损失
    total_time = 0.0
    start_time = time.time()
    scaler = torch.amp.GradScaler('cuda')

    # ✅ 添加学习率调度器 👇（推荐 ReduceLROnPlateau）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',  # 监控 loss，越小越好
        factor=0.5,  # 学习率乘以 0.5
        patience=20,  # 连续20个epoch没改善才降
        min_lr=1e-7
    )

    for epoch in range(epochs):
        running_loss = 0.0
        # ===== 训练阶段 =====
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                outputs = model(data)
                # 平权 MSE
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

        # ===== 验证阶段（每10轮）=====
        if (epoch + 1) % 10 == 0:
            val_loss = validate_model(model, test_dataset, criterion, device)
            val_losses.append(val_loss)  # 👈 保存验证损失
        else:
            val_loss = None  # 不验证时设为 None，避免绘图错位

        # ✅ 在每个 epoch 结束后，调度器根据 loss 调整学习率 👇
        scheduler.step(epoch_loss)  # ⚠️ 注意：ReduceLROnPlateau 需要传入监控指标！

        if (epoch + 1) % 10 == 0:
            epoch_time = time.time() - start_time
            total_time += epoch_time
            current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            current_lr = optimizer.param_groups[0]['lr']
            log_msg = f'[{current_time}] Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.6f}'
            if val_loss is not None:
                log_msg += f', val Loss: {val_loss:.6f}'  # 👈 打印验证损失
            log_msg += f', Epoch Time: {epoch_time:.2f}s, Total Time: {total_time:.2f}s | LR: {current_lr:.2e}'
            logger.info(log_msg)

            start_time = time.time()
            if (epoch + 1) % 100 == 0:
                torch.save(model.state_dict(), "/home/cat/result/stock_lstm_model_" + str(epoch + 1) + ".pth")

    return train_losses, val_losses


# 5. 主函数
def main():
    logger.info("🚀 开始训练股票预测 LSTM 模型...")
    sequence_length = 60  # 使用过去60天的数据预测下一天
    batch_size = 512
    hidden_size = 128
    num_layers = 2
    dropout = 0.2
    learning_rate = 0.001
    test_size = 0.2

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=2000, help='训练轮数')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    datapath = "test"
    train_dataset, test_dataset, scaler, dates, input_size = StockDataset.load_from_directory(datapath+"/train", sequence_length,0)
    train_datasetx, test_datasetx, scalerx, datesx, input_sizex = StockDataset.load_from_directory(datapath+"/test", sequence_length,0)
    train_loader = DataLoader(
        train_dataset,
        batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True)

    # 👇 新增：测试集 DataLoader（不 shuffle，不 drop_last）
    test_loader = DataLoader(
        train_datasetx,
        batch_size=batch_size,
        shuffle=False,
        num_workers=16,  # 验证不需要太多 worker
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True,
        drop_last=False  # 避免丢数据
    )

    model = PytorchStockLSTM02(input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout).to(
        device)
    if torch.cuda.device_count() > 1:
        logger.info(f"🎉 使用 {torch.cuda.device_count()} 个 GPU 进行训练！")
        model = nn.DataParallel(model)  # 自动并行化

    logger.info("开始训练模型...")
    train_losses, val_losses = train_model(model, train_loader, test_loader, nn.MSELoss(),
                                           optim.Adam(model.parameters(), lr=learning_rate), device, epochs=args.epochs)

    # ========== 📈 绘制训练和验证损失曲线 ==========
    plt.figure(figsize=(12, 6))
    epochs_range = range(1, len(train_losses) + 1)
    val_epochs = range(10, len(train_losses) + 1, 10)  # 每10轮有验证点

    plt.plot(epochs_range, train_losses, label='Training Loss', color='blue', linewidth=2)
    plt.plot(val_epochs, val_losses, label='Validation Loss', color='orange', marker='o', linestyle='--', linewidth=2)

    plt.title('Model Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (MSE)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.savefig('/home/cat/result/training_validation_loss.png', dpi=300, bbox_inches='tight')
    logger.info("📊 训练与验证损失曲线已保存为 'training_validation_loss.png'")


if __name__ == "__main__":
    main()
