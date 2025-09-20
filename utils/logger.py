# utils/logger.py
import logging
import os
from datetime import datetime

def setup_logger(name, log_file, level=logging.INFO):
    """设置 logger，同时输出到控制台和文件"""
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # 创建文件处理器
    # file_handler = logging.FileHandler(log_file, encoding='utf-8')
    # file_handler.setFormatter(formatter)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    # 创建 logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.propagate = False  # ✅ 阻止重复！
    return logger

# 创建全局 logger 实例
LOG_DIR = "logs"
# os.makedirs(LOG_DIR, exist_ok=True)

# 日志文件名按运行时间命名，避免覆盖
LOG_FILE = os.path.join(LOG_DIR, f"train_{datetime.now().strftime('%Y%m%d')}.log")

logger = setup_logger("StockLSTM", LOG_FILE, level=logging.INFO)