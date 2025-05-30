# 导入必要的Python标准库
import numpy as np  # 用于数值计算
import networkx as nx  # 用于图形处理
import os
import re  # 用于正则表达式
import time  # 用于时间相关操作
import copy  # 用于对象的深浅拷贝
import random  # 用于随机数生成
import wandb  # 用于实验跟踪和可视化
import argparse  # 用于命令行参数解析
import torch  # PyTorch深度学习框架

# 导入自定义模块
from ENV.ware import Ware  # 仓库环境模拟器
from model.feature_model import ActorNet  # Actor网络模型
from utils.utils import load_config, seed_set, configure_logger  # 工具函数

# 导入第三方库组件
from timm.optim import create_optimizer_v2, optimizer_kwargs  # 优化器创建工具
from timm.scheduler import create_scheduler  # 学习率调度器
from types import SimpleNamespace  # 用于创建简单的命名空间对象
from pathlib import Path  # 用于路径操作
from collections import deque  # 用于创建双端队列
from utils.rl_tools import EpisodeBuffer, ExperienceBuffer  # 强化学习工具
from tabulate import tabulate  # 用于表格输出

"""
A2C Algorithm Implementation for Multi-Agent Warehouse Environment

This file implements a multi-agent path planning system based on the A2C (Advantage Actor-Critic) algorithm.
Main functionalities include:
1. Model Testing (test_a2c): Evaluates trained model performance in multi-agent environments
2. Configuration Loading (config_loading): Handles experiment configurations and parameter settings
3. Main Program (main): Coordinates the entire testing process

Key Components:
- Environment: Uses Ware class to simulate multi-agent warehouse environment
- Model: Implements decision network based on A2C using ActorNet
- Tools: Includes features like experience replay, logging, and parameter configuration

Usage:
python main.py [--gpu_id GPU_ID] [--map_size MAP_SIZE] [--PROB PROB] 
               [--num_agents NUM_AGENTS] [--imi_prob IMI_PROB] [--wandb_log]
               [--obs_size OBS_SIZE] [--render_mode RENDER_MODE]
               [--config_file CONFIG_FILE] [--ckpt CKPT]
"""

def test_a2c(env: Ware, actor_net: ActorNet, config: dict) -> tuple:
    """Test A2C model performance in multi-agent warehouse environment.

    Uses trained Actor network to evaluate agent path planning performance in warehouse environment.

    Args:
        env (Ware): Warehouse environment instance
        actor_net (ActorNet): Trained Actor network model
        config (dict): Configuration dictionary containing:
            - LOG: Logging configuration
            - device: Running device
            - DEFALT_PROB_IMITATION: Imitation learning probability
            - EXPERIENCE_BUFFER_SIZE: Experience replay buffer size
            - EPISODE_BUFFER_SIZE: Episode buffer size
            - Other environment and training related configurations

    Returns:
        tuple: Contains the following test metrics:
            - total_length (float): Total path length of all agents
            - total_task (int): Total number of completed tasks
            - total_time (float): Total execution time
            - steps (int): Total number of steps
            - numComplete (int): Number of agents that completed tasks
            - exe_time_makespan (float): Execution time span (longest execution time)
            - exe_time_flowtime (float): Total flow time (sum of all execution times)
    """
    # 从配置中获取必要参数和初始化缓冲区
    logger                   = config['LOG']['logger']  # 获取日志记录器
    device                   = config['device']  # 获取运行设备
    DEFALT_PROB_IMITATION    = config['DEFALT_PROB_IMITATION']  # 获取模仿学习概率
    EXPERIENCE_BUFFER_SIZE   = config['EXPERIENCE_BUFFER_SIZE']  # 获取经验回放缓冲区大小
    EPISODE_REWARD_MEAN_STOP = config['EPISODE_REWARD_MEAN_STOP']  # 获取停止条件阈值
    EXPERIENCE_BUFFER        = ExperienceBuffer(EXPERIENCE_BUFFER_SIZE)  # 创建经验回放缓冲区
    EPISODE_BUFFER_SIZE      = config['EPISODE_BUFFER_SIZE']  # 获取回合缓冲区大小
    EPISODE_BUFFER           = EpisodeBuffer(EPISODE_BUFFER_SIZE, config['ENV']['num_agents'])  # 创建回合缓冲区

    # 初始化评估指标
    episode_rewards_mean = deque(maxlen=1000)  # 用于存储最近1000个回合的平均奖励
    done_flag            = 0  # 完成标志
    mem_use_prob         = 1.0  # 记忆使用概率
    
    # 初始化环境和模型状态
    obses, infos = env.reset(options=config['map_dict'])  # 重置环境
    actor_net.eval()  # 将模型设置为评估模式
    
    # 初始化模型状态和动作空间
    init_state = actor_net.get_initial_state()  # 获取初始状态
    state      = [s.unsqueeze(0).expand(len(obses.keys()), -1, -1).to(device) for s in init_state]  # 扩展状态维度并移至指定设备
    action_list = np.array([0 for _ in range(env.num_agents)])  # 初始化动作列表
    action_dict = {}  # 初始化动作字典
    
    # 保存环境初始状态
    world_map = env.world.state.copy()  # 复制世界地图状态
    agent_pos = [agent.position for agent in env.agents.values()]  # 获取所有智能体位置
    agent_goal = [agent.goal for agent in env.agents.values()]  # 获取所有智能体目标
    agent_name = [agent.id_label for agent in env.agents.values()]  # 获取所有智能体标识
    optimal_steps = 1.  # 初始化最优步数
    time0 = time.time()  # 记录开始时间

    # 主循环：环境交互
    while not env.finished: 
        # 获取智能体状态
        agent_positions = np.array([env.agents[f"agent_f{i}"].position for i in range(1, env.num_agents + 1)])  # 获取所有智能体当前位置
        agent_speeds = np.array([env.agents[f"agent_f{i}"].speed for i in range(1, env.num_agents + 1)])  # 获取所有智能体当前速度

        # 判断智能体状态：是否在网格中心点且静止
        is_center = np.all(agent_positions % 1 == 0, axis=1)  # 检查是否在网格中心点
        is_stationary = agent_speeds == 0  # 检查是否静止
        mask = torch.tensor(is_center & is_stationary)  # 合并条件，创建掩码
        
        cur_obs = obses  # 获取当前观察
        next_avai_actions = np.array([agent.next_available_actions for agent in env.agents.values()], dtype=object)  # 获取可用动作
        
        # 对需要决策的智能体进行动作选择
        if any(mask):
            with torch.no_grad():  # 不计算梯度
                # 准备输入数据
                maps = torch.tensor(np.stack(list(cur_obs[agent_name]['maps'] for agent_name, _ in env.agents.items()))).unsqueeze(0).to(device)
                goal_vector = torch.tensor(np.stack(list(cur_obs[agent_name]['goal_vector'] for agent_name, _ in env.agents.items()))).unsqueeze(0).to(device)
                map_in = maps[:,mask,...]
                goal_vin = goal_vector[:,mask,...]

                # 获取策略和状态
                policy, state_o = actor_net({'obs':{'maps':map_in,'goal_vector':goal_vin}}, 
                                          [state[0][mask,...], state[1][mask,...]], 
                                          seq_lens=torch.tensor([1 for _ in range(map_in.shape[1])]))
                vf = actor_net.value_function()

            # 根据可用动作过滤策略
            train_valid   = np.zeros_like(policy.detach().cpu().numpy())  # 创建有效动作掩码
            for i, va in enumerate(next_avai_actions[mask,...]): 
                for j in va:
                    train_valid[i][j] += 1  # 标记有效动作

            # 更新策略并选择动作
            policy       = (policy.detach().cpu() * torch.tensor(train_valid))  # 应用动作掩码
            policy      /= policy.sum(dim=1, keepdim=True)  # 归一化策略
            a            = np.argmax(policy.detach().cpu().numpy(), axis=1)  # 选择最优动作

            # 更新动作列表和字典
            action_list[mask] = a
            action_dict  = {f'agent_f{i+1}': a for i, a in enumerate(action_list)}
        
        # 执行动作并获取反馈
        step_obs, step_r, step_d, step_trunc, step_infos = env.step(action_dict)
        
        # 更新观察和信息
        obses.update(step_obs)
        infos = step_infos

        # 更新状态
        if np.random.rand() < mem_use_prob:  # 根据概率决定是否使用记忆
            if any(mask):
                state[0][mask,...] = state_o[0].permute(1, 0, 2)
                state[1][mask,...] = state_o[1].permute(1, 0, 2)
        else:  # 重置状态
            init_state = actor_net.get_initial_state()
            state      = [s.unsqueeze(0).expand(len(obses.keys()), -1, -1).to(device) for s in init_state]
        
        # 检查是否需要终止
        if step_trunc['__all__']:
            break
    
    # 计算性能指标
    total_length = np.ceil([agent.path_length for agent in env.agents.values()]).sum()  # 计算总路径长度
    total_task = np.ceil([agent.num_tasks for agent in env.agents.values()]).sum()  # 计算总任务数
    total_time = time.time() - time0  # 计算总执行时间
    exe_time_makespan = np.ceil([agent.spend_time for agent in env.agents.values()]).max()  # 计算最长执行时间
    exe_time_flowtime = np.ceil([agent.spend_time for agent in env.agents.values()]).sum()  # 计算总流时间
    numComplete = infos['__common__']['numComplete']  # 获取完成任务的智能体数量
    
    # 返回评估指标
    return total_length, total_task, total_time, env.steps, numComplete, exe_time_makespan, exe_time_flowtime


def config_loading(args: argparse.Namespace, config_file: str) -> dict:
    """Load and configure experiment parameters.

    Set up experiment environment based on command line arguments and configuration file,
    including device, random seed, logging, etc.

    Args:
        args (argparse.Namespace): Command line arguments containing:
            - gpu_id: GPU device ID
            - map_size: Map dimensions
            - PROB: Obstacle density
            - num_agents: Number of agents
            - imi_prob: Imitation learning probability
            - obs_size: Observation range size
            - render_mode: Rendering mode
        config_file (str): Configuration file path

    Returns:
        dict: Complete configuration dictionary containing:
            - device: Running device
            - SEED: Random seed
            - PATH: Path configurations
            - LOG: Logging configurations
            - ENV: Environment configurations
            - SAVE: Saving configurations
    """
    # 加载基础配置
    config = load_config(args.config_file)  # 从文件加载基础配置
    
    # 设置运行设备（GPU/CPU）
    device = torch.device(f"cuda:{args.gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    config['device'] = device
    
    # 设置随机种子，确保实验可重复性
    seed           = seed_set(config['SEED'])
    config['SEED'] = seed
    
    # 设置日志文件路径和配置
    current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())  # 获取当前时间戳
    file_path    = Path(__file__).parent  # 获取当前文件所在目录
    config['PATH']['path_id'] = f"path_{current_time}"  # 设置路径ID
    config['LOG']['log_path'] = Path(f"{file_path}/logs/log_{current_time}_{seed}.log")  # 设置日志文件路径
    logger                    = configure_logger(config['LOG']['log_path'])  # 配置日志记录器
    config['LOG']['logger']   = logger

    # 更新环境配置
    config.update({'DEFALT_PROB_IMITATION': args.imi_prob})  # 更新模仿学习概率
    config["ENV"]["num_agents"]          = args.num_agents  # 设置智能体数量
    config["ENV"]['obs_size']            = args.obs_size  # 设置观察范围大小
    config["ENV"]["max_steps"]           = config["EPISODE_BUFFER_SIZE"] + 1  # 设置最大步数
    config["ENV"]["OPTIONS"]["map_size"] = (args.map_size, args.map_size) if args.map_size > 0 else config['ENV']["OPTIONS"]['map_size']  # 设置地图大小
    config["ENV"]["OPTIONS"]["PROB"]     = f'(0, {args.PROB})'  # 设置障碍物密度

    # 设置模型保存路径
    config['SAVE']['file'] = Path(f"params/{args.map_size}_obstacle_{args.PROB}_imiprob_{args.imi_prob}_{config['SEED']}")  # 设置保存目录
    config['SAVE']['file'].mkdir(parents=True, exist_ok=True)  # 创建保存目录
    config['SAVE']['best_model'] = Path(f"{config['SAVE']['file']}") / Path('best_model_episode_mean_reward.pth')  # 设置最佳模型保存路径
    config['SAVE']['ckpt']       = Path(f"{config['SAVE']['file']}") / Path('save_ckpt.pth')  # 设置检查点保存路径

    # 记录配置信息到日志
    logger.info(f"MODEL SEED: {config['SEED']}")  # 记录随机种子
    logger.info(f"DEVICE: {device}")  # 记录运行设备
    logger.info(f"CONFIG: {config}")  # 记录完整配置
    return config


def parse_args() -> argparse.Namespace:
    """Parse command line arguments for the MAPF training program.

    Returns:
        argparse.Namespace: Parsed command line arguments containing:
            - gpu_id (int): GPU device ID
            - map_size (int): Map size
            - PROB (float): Obstacle density of map
            - num_agents (int): Number of agents
            - imi_prob (float): Imitation probability
            - wandb_log (bool): Whether to log to wandb
            - obs_size (int): The range of observation
            - render_mode (str): Rendering mode ('rgb_array' or 'human')
            - config_file (str): Configuration file path
            - ckpt (str): Checkpoint path
    """    
    parser = argparse.ArgumentParser(description='Train A2C on MAPF')
    
    # 添加命令行参数
    parser.add_argument('--gpu_id', 
                       type=int, 
                       default=0, 
                       help='gpu id')
    
    parser.add_argument('--map_size', 
                       type=int, 
                       default=10, 
                       help='map size')
    
    parser.add_argument('--PROB', 
                       type=float, 
                       default=0.01, 
                       help='obstacke density of map')
    
    parser.add_argument('--num_agents', 
                       type=int, 
                       default=1, 
                       help='number of agents')
    
    parser.add_argument('--imi_prob', 
                       type=float, 
                       default=0.2, 
                       help='imitation probability')
    
    parser.add_argument('--wandb_log', 
                       action='store_true', 
                       help='log to wandb')
    
    parser.add_argument('--obs_size', 
                       type=int, 
                       default=10, 
                       help='the range of observation')
    
    parser.add_argument('--render_mode', 
                       type=str, 
                       default='human', 
                       help='rgb_array or human')
    
    parser.add_argument('--config_file', 
                       type=str, 
                       default='config.yml', 
                       help='config file')
    
    parser.add_argument('--ckpt', 
                       type=str, 
                       default="params/-1_obstacle_0.3_imiprob_0.2_9846/best_model_episode_mean_reward.pth", 
                       help='checkpoint path')
    
    parser.add_argument('--map_demo',
                        type=str,
                        default='random_40',
                        help='chose one from [warehouse, random_40, random_80, random_160]')
    
    args = parser.parse_args()
    parent_path = os.getcwd()
    args.config_file = os.path.join(parent_path, args.config_file)

    return args

def main(case_pth: str = None, args: dict = None) -> tuple:
    """Main function for running multi-agent warehouse environment tests.

    Set up parameters, load model, run tests, and return performance metrics.
    Main workflow includes:
    1. Parse command line arguments
    2. Load pre-trained model (if specified)
    3. Configure environment and model parameters
    4. Run tests and collect performance metrics

    Args:
        case_pth (str, optional): Test case configuration file path. Defaults to None.

    Returns:
        tuple: Test results containing:
            - length: Total path length
            - task: Total number of tasks
            - timeconsume: Total time consumption
            - steps: Total number of steps
            - numcomplete: Number of completed tasks
            - exe_time_makespan: Execution time span
            - exe_time_flowtime: Total flow time
    """
    # 解析命令行参数
    # parser = argparse.ArgumentParser(description='Train A2C on MAPF')  # 创建参数解析器
    # # 添加命令行参数
    # parser.add_argument('--gpu_id', type=int, default=0, help='gpu id')  # GPU设备ID
    # parser.add_argument('--map_size', type=int, default=10, help='map size')  # 地图大小
    # parser.add_argument('--PROB', type=float, default=0.01, help='obstacke density of map')  # 障碍物密度
    # parser.add_argument('--num_agents', type=int, default=1, help='number of agents')  # 智能体数量
    # parser.add_argument('--imi_prob', type=float, default=0.2, help='imitation probability')  # 模仿学习概率
    # parser.add_argument('--wandb_log', action='store_true', help='log to wandb')  # 是否使用wandb记录日志
    # parser.add_argument('--obs_size', type=int, default=10, help='the range of observation')  # 观察范围大小
    # parser.add_argument('--render_mode', type=str, default='rgb_array', help='rgb_array or human')  # 渲染模式
    # parser.add_argument('--config_file', type=str, default='/home/bld/HK_RL/RLagents_v12/config.yml', help='config file')  # 配置文件路径
    # parser.add_argument('--ckpt', type=str, default="params/-1_obstacle_0.3_imiprob_0.2_9846/best_model_episode_mean_reward.pth", help='checkpoint path')  # 检查点路径
    
    # args = parser.parse_args()  # 解析命令行参数

    # 加载预训练模型
    if args.ckpt:
        # 加载检查点
        checkpoint = torch.load(args.ckpt)  # 加载模型检查点
        config = checkpoint['config']  # 获取配置信息
        
        # 更新配置
        current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())  # 获取当前时间戳
        file_path = Path(__file__).parent  # 获取当前文件路径

        # 从测试用例文件加载地图配置
        map_dict = load_config(case_pth)  # 加载地图配置
        config["ENV"]["OPTIONS"]['map_shape'] = map_dict.get('map_size', '(16,214)')  # 设置地图形状
        config["ENV"]['num_agents'] = map_dict.get('num_agents', 80)  # 设置智能体数量
        config["ENV"]['OPTIONS']['PROB'] = str((0, map_dict.get('PROB', 0.0001)))  # 设置障碍物密度
        config["ENV"]['training'] = False
        config['map_dict'] = map_dict  # 保存地图配置

        config["ENV"]['max_steps'] = np.inf  # 设置最大步数为无限

        # 设置路径和日志
        file_folder = os.getcwd()
        config['PATH']['path_id'] = f"path_{current_time}"  # 设置路径ID
        config['PATH']['ref_path_file'] = os.path.join(file_folder, 'lMRP_paths/input_map')  # 设置参考路径文件
        config['PATH']['cbs_file'] = os.path.join(file_folder, 'libMultiRobotPlanning/build/cbs')  # 设置CBS算法文件
        Path(f"{file_path}/logs").mkdir(parents=True, exist_ok=True)
        config['LOG']['log_path'] = Path(f"{file_path}/logs/log_{current_time}_{config['SEED']}.log")  # 设置日志路径
        
        # 设置视频保存路径
        config['SAVE']['video_path'] = Path(f"demo_frames/{config['PATH']['path_id']}")  # 设置视频保存路径
        config['SAVE']['video_path'].mkdir(parents=True, exist_ok=True)  # 创建视频保存目录
        
        # 设置环境渲染模式和日志记录器
        config["ENV"]["render_mode"] = args.render_mode  # 设置渲染模式
        logger = configure_logger(config['LOG']['log_path'])  # 配置日志记录器
        config['LOG']['logger'] = logger

        # 初始化环境和模型
        config['start_epoch'] = checkpoint['epoch'] + 1  # 设置起始轮次
        wandb_run_id = config.get('wandb_run_id', None)  # 获取wandb运行ID
        
        # 创建环境和模型实例
        env = Ware(config)  # 创建仓库环境
        actor_net = ActorNet(env.agent_observation_space, 
                             env.action_space,
                             env.num_actions, 
                             {}, 
                             'a3cnet').to(config['device'])  # 创建Actor网络

        # 创建优化器和学习率调度器
        optimizer = create_optimizer_v2(actor_net, **optimizer_kwargs(SimpleNamespace(**config['optimal'])))  # 创建优化器
        scheduler, num_epochs = create_scheduler(SimpleNamespace(**config['optimal']), optimizer)  # 创建学习率调度器

        # 加载模型状态
        actor_net.load_state_dict(checkpoint['model_state_dict'])  # 加载模型参数
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])  # 加载优化器状态
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])  # 加载调度器状态

        # 恢复随机状态
        random.setstate(checkpoint['state']['random_state'])  # 恢复Python随机数生成器状态
        np.random.set_state(checkpoint['state']['np_random_state'])  # 恢复NumPy随机数生成器状态
        torch.random.set_rng_state(checkpoint['state']['torch_random_state'])  # 恢复PyTorch CPU随机数生成器状态
        torch.cuda.set_rng_state_all(checkpoint['state']['torch_cuda_random_state'])  # 恢复PyTorch GPU随机数生成器状态

        # 运行测试并返回结果
        res = test_a2c(env, actor_net, config)  # 执行测试
        return res  # 返回测试结果


if __name__ == '__main__':
    args = parse_args()
    map_demo = args.map_demo
    # 设置测试用例路径
    case_folder = os.getcwd()
    if map_demo == 'warehouse':
        case_pth = os.path.join(case_folder, 'CASE/warehouse/16_214_2_100_N1.yaml')
    elif map_demo == 'random_40':
        case_pth = os.path.join(case_folder, 'CASE/random-map/40_40_0_128_N1.yml')
    elif map_demo == 'random_80':
        case_pth = os.path.join(case_folder, 'CASE/random-map/80_80_0_512_N1.yml')
    elif map_demo == 'random_160':
        case_pth = os.path.join(case_folder, 'CASE/random-map/160_160_0_1024_N1.yml')
    else:
        raise ValueError('map_demo should be one of [warehouse, random_40, random_80, random_160]')
    
    length, task, timeconsume, steps, numcomplete, exe_time_makespan, exe_time_flowtime = main(case_pth, args)  
    from tabulate import tabulate
    to_print = []
    to_print.append([case_pth, task, timeconsume, steps, length, numcomplete, exe_time_makespan, exe_time_flowtime])
    print(tabulate(to_print, headers=["File", "Task", "Time Consume", "Steps", "Length", "Num Complete", "Exe Time Makespan", "Exe Time Flowtime"]))
    
    # 获取所有符合条件的YAML文件
    # yaml_files = []
    # for f in os.listdir(case_pth):
    #     if (f.endswith('.yaml') or f.endswith('.yml')):
    #         if f.startswith('16_214_2_100_N1'):
    #             yaml_files.append(os.path.join(case_pth, f))
    
    # for f in yaml_files:
        # yaml_path = os.path.join(case_pth, f)
    # yaml_path = 'CASE/warehouse/16_216_2_100_N1.yaml' 
    # yaml_path = '/home/bld/HK_RL/RLagents_v13/CASE/160_160_0_1024_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/40_40_0_128_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/20_20_0_4_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/20_20_0_32_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/40_40_0_64_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/80_80_0_512_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/160_160_0_2048_N1.yml'
    # yaml_path ='/home/bld/HK_RL/RLagents_v17/CASE/warehouse/64_216_2_400_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/warehouse/32_216_2_400_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/160_160_0_512_N1.yaml'
    # yaml_path = '/home/bld/HK_RL/RLagents_v17/CASE/warehouse/16_216_2_100_N1.yaml'
    # yaml_path ='/home/bld/HK_RL/RLagents_v17/CASE/warehouse/64_216_2_400_N1.yaml'
    # from tabulate import tabulate
    # to_print = []
    # for file in yaml_files:
    #     print(file)  # 打印当前测试文件
    #     # 执行测试并收集结果
    #     length, task, timeconsume, steps, numcomplete, exe_time_makespan, exe_time_flowtime = main(file, args)
    #     # 添加结果到打印列表
    #     to_print.append([file, task, timeconsume, steps, length, numcomplete, exe_time_makespan, exe_time_flowtime])
    #     # 打印当前结果表格
    #     print(tabulate(to_print, headers=["File", "Task", "Time Consume", "Steps", "Length", "Num Complete", "Exe Time Makespan", "Exe Time Flowtime"]))

    # # 打印最终结果表格
    # print(tabulate(to_print, headers=['file', 'task', 'timeconsume', 'steps', 'length','numcomplete', 'exe_time_makespan', 'exe_time_flowtime']))

    
