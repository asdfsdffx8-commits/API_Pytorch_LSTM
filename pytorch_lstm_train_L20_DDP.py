import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from pytorch.LSTM.model.PytorchStockLSTM03 import PytorchStockLSTM03
from pytorch.LSTM.utils.data_utils import StockDataset
import argparse
from pytorch.LSTM.utils.logger import logger

# ==================== 🌍 环境优化 ====================
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# CUDA 优化环境变量（提前设置）
os.environ["CUDA_LAUNCH_BLOCKING"] = "0"
os.environ["TORCH_CUDNN_V8_API_ENABLED"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
torch.backends.cudnn.benchmark = True      # 自动寻找最优算法
torch.backends.cudnn.deterministic = False # 关闭以提速（如无需完全可复现）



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


# ==================== 🧠 训练函数 ====================
def train_model(model, train_loader,test_dataset, criterion, optimizer, scheduler, device, epochs):
    model.train()
    train_losses = []
    val_losses = []  # 👈 新增：记录验证损失
    total_time = 0.0
    scaler = torch.amp.GradScaler('cuda')
    start_time = time.time()
    for epoch in range(epochs):
        running_loss = 0.0
        # ===== 训练阶段 =====
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data = data.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda'):
                outputs = model(data)
                loss = criterion(outputs, target)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()  # OneCycleLR 每 batch 更新

            running_loss += loss.item()

        epoch_loss = running_loss / len(train_loader)
        train_losses.append(epoch_loss)

        # ===== 验证阶段（每10轮）=====
        if (epoch + 1) % 10 == 0:
            val_loss = validate_model(model, test_dataset, criterion, device)
            val_losses.append(val_loss)  # 👈 保存验证损失
        else:
            val_loss = None  # 不验证时设为 None，避免绘图错位

        # 每10轮打印一次
        if (epoch + 1) % 10 == 0:
            epoch_time = time.time() - start_time
            start_time = time.time()
            total_time += epoch_time
            current_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            current_lr = optimizer.param_groups[0]['lr']
            log_msg = f'[{current_time}] Epoch [{epoch + 1}/{epochs}], Loss: {epoch_loss:.6f}'
            if val_loss is not None:
                log_msg += f', val Loss: {val_loss:.6f}'  # 👈 打印验证损失
            log_msg += f', Epoch Time: {epoch_time:.2f}s, Total Time: {total_time:.2f}s | LR: {current_lr:.2e}'
            logger.info(log_msg)

            # 每100轮保存一次
            if (epoch + 1) % 100 == 0:
                model_to_save = model.module if hasattr(model, 'module') else model
                torch.save(model_to_save.state_dict(), f"/home/cat/result/stock_lstm_model_{100000+epoch + 1}.pth")


    return train_losses , val_losses

# ==================== 🚀 主函数 ====================
def main():
    logger.info("🚀 开始训练股票预测 LSTM 模型...")

    # ========== 🎛️ 超参数 ==========
    sequence_length = 60
    batch_size = 4096           # L20 显存大，可开到 2048~4096
    hidden_size = 128
    num_layers = 2
    dropout = 0.2
    learning_rate = 0.001       # OneCycleLR 会自动调度
    test_size = 0.2

    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=2000, help='训练轮数')
    args = parser.parse_args()

    # ========== 🖥️ 设备设置 ==========
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")

    # ========== 📊 数据加载 ==========

    datapath = "API_Pytorch_LSTM_MOE/LSTM模型_V93"
    train_dataset, test_dataset, scaler, dates, input_size = StockDataset.load_from_directory(datapath + "/train",
                                                                                              sequence_length, 0)
    train_datasetx, test_datasetx, scalerx, datesx, input_sizex = StockDataset.load_from_directory(datapath + "/test",
                                                                                                   sequence_length, 0)


    logger.info(f"数据加载完成，样本数量：{len(train_dataset)},输入维度：{input_size}")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=32,           # 根据 CPU 核心数调整（建议 32~64）
        pin_memory=True,          # 加速 GPU 传输
        prefetch_factor=4,        # 预加载 4 个 batch
        persistent_workers=True,  # 保持 worker 持续运行
        drop_last=True            # 避免最后一个不完整 batch 影响并行效率
    )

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
    # ========== 🧠 模型构建 ==========
    model = PytorchStockLSTM03(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        num_experts=input_size  # 新增：指定专家数量（可作为超参数传入）
    )

    # 多GPU支持（DataParallel）
    if torch.cuda.device_count() > 1:
        logger.info(f"🎉 使用 {torch.cuda.device_count()} 个 GPU 进行训练！")
        model = nn.DataParallel(model)
    model = model.to(device)

    # ✅ PyTorch 2.0+ 编译模型（提速10~30%）
    # if hasattr(torch, 'compile'):
    #     logger.info("⚡ 启用 torch.compile 加速模型...")
    #     model = torch.compile(model)

    # ========== 🧪 损失函数与优化器 ==========
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)  # 👈 推荐 AdamW

    # ✅ 使用 OneCycleLR 替代 ReduceLROnPlateau（收敛更快）
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=learning_rate,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,           # 前10% epoch 升温
        div_factor=10,           # 初始 lr = max_lr / 10
        final_div_factor=100,    # 最终 lr = max_lr / 100
        anneal_strategy='cos'    # 余弦退火
    )

    # ========== 🏁 开始训练 ==========
    logger.info("开始训练模型...")
    train_losses ,val_losses = train_model(
        model, train_loader,test_loader, criterion, optimizer, scheduler, device, epochs=args.epochs
    )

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