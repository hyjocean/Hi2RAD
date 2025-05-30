import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import yaml
import logging
import random
import os

def seed_set(SEED: int = None) -> int:
    """设置全局随机种子以确保实验的可重复性。

    为Python内置random、NumPy、PyTorch等模块设置相同的随机种子，
    并配置CUDA相关的确定性设置。

    Args:
        SEED (int, optional): 随机种子值. Defaults to None.
            如果为None，则随机生成一个种子值。

    Returns:
        int: 使用的随机种子值
    """
    if not SEED:
        SEED = np.random.randint(0, 10000)
    random.seed(SEED)  
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(SEED)
    # torch.use_deterministic_algorithms(True)
    return SEED

def load_config(config_path: str) -> dict:
    """从YAML文件加载配置。

    读取并解析YAML格式的配置文件。

    Args:
        config_path (str): 配置文件的路径

    Returns:
        dict: 包含配置信息的字典
    """
    with open(config_path, 'r') as config_file:
        config = yaml.safe_load(config_file)
    return config

def configure_logger(log_file: str, log_level: int = logging.INFO) -> logging.Logger:
    """配置日志记录器。

    设置一个同时输出到文件和控制台的日志记录器，
    可以分别控制文件和控制台的日志级别。

    Args:
        log_file (str): 日志文件路径
        log_level (int, optional): 日志级别. Defaults to logging.INFO.

    Returns:
        logging.Logger: 配置好的日志记录器
    """
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    
    # 文件处理器（记录详细日志）
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    
    # 控制台处理器（记录重要信息）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 设置日志格式
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

def save_checkpoint(model: nn.Module, optimizer: optim.Optimizer, scheduler, epoch: int, config: dict, PATH: str):
    """保存模型检查点。

    保存模型的完整状态，包括：
    - 模型参数
    - 优化器状态
    - 学习率调度器状态
    - 随机数生成器状态
    - 训练配置
    - 当前轮次

    Args:
        model (nn.Module): 要保存的模型
        optimizer (optim.Optimizer): 优化器
        scheduler: 学习率调度器
        epoch (int): 当前训练轮次
        config (dict): 训练配置
        PATH (str): 保存检查点的路径
    """
    # 保存随机数生成器状态
    state = {
        'random_state': random.getstate(),
        'np_random_state': np.random.get_state(),
        'torch_random_state': torch.random.get_rng_state(),
        'torch_cuda_random_state': torch.cuda.get_rng_state_all()
    }

    # 创建检查点字典
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'config': config,
        'state': state,
    }

    torch.save(ckpt, PATH)
