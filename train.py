# Import standard Python libraries
import numpy as np  # For numerical computations
import time  # For time-related operations
import random  # For random number generation
import wandb  # For experiment tracking and visualization
import argparse  # For command-line argument parsing
import torch  # PyTorch deep learning framework
import torch.nn.functional as F  # PyTorch neural network functions
import os 
# Import custom modules
from ENV.ware import Ware  # Warehouse environment simulator
from model.feature_model import ActorNet  # Actor network model
from utils.utils import load_config, seed_set, configure_logger  # Utility functions
from utils.utils import save_checkpoint  # Model saving function
from utils.map2nxG import lmrp_generate_path  # Path generation tool
from main import test_a2c  # Testing function

# Import third-party components
from timm.optim import create_optimizer_v2, optimizer_kwargs  # Optimizer creation tools
from timm.scheduler import create_scheduler  # Learning rate scheduler
from types import SimpleNamespace  # For creating simple namespace objects
from pathlib import Path  # For path operations
from collections import deque  # For creating double-ended queues
from utils.rl_tools import EpisodeBuffer, ExperienceBuffer  # Reinforcement learning tools

"""
A2C Algorithm Implementation for Multi-Agent Warehouse Environment

This file implements a multi-agent path planning system based on the A2C (Advantage Actor-Critic) algorithm.
Main functionalities include:
1. Model Training (train_a2c): Train agents using A2C algorithm, combining imitation learning and reinforcement learning
2. Configuration Management (config_loading): Handle experiment configuration and parameter settings
3. Experiment Tracking (wandb_set): Use wandb for experiment logging and visualization
4. Main Program (main): Coordinate the entire training process

Training Features:
- Hybrid Learning Strategy: Combines imitation learning and reinforcement learning
- Multi-Agent Collaboration: Supports simultaneous training of multiple agents
- Experience Replay: Uses experience buffers to improve training efficiency
- Adaptive Learning: Dynamically adjusts learning rate and entropy coefficient

Usage:
python train.py [--gpu_id GPU_ID] [--map_size MAP_SIZE] [--PROB PROB] 
                [--num_agents NUM_AGENTS] [--imi_prob IMI_PROB] [--wandb_log]
                [--obs_size OBS_SIZE] [--render_mode RENDER_MODE]
                [--config_file CONFIG_FILE] [--ckpt CKPT]

Key Components:
- Environment: Uses Ware class to simulate multi-agent warehouse environment
- Model: Implements A2C-based decision network using ActorNet
- Optimizer: Uses timm library's optimizer and learning rate scheduler
- Tools: Includes experience replay, logging, parameter configuration, etc.
"""

def train_a2c(env, actor_net, optimizer, scheduler, config, imi_epoch=10):
    logger                   = config['LOG']['logger']
    device                   = config['device']
    DEFALT_PROB_IMITATION    = config['DEFALT_PROB_IMITATION']
    EXPERIENCE_BUFFER_SIZE   = config['EXPERIENCE_BUFFER_SIZE']
    EPISODE_REWARD_MEAN_STOP = config['EPISODE_REWARD_MEAN_STOP']
    EXPERIENCE_BUFFER        = ExperienceBuffer(EXPERIENCE_BUFFER_SIZE)
    EPISODE_BUFFER_SIZE      = config['EPISODE_BUFFER_SIZE']
    EPISODE_BUFFER           = EpisodeBuffer(EPISODE_BUFFER_SIZE, config['ENV']['num_agents'])

    episode_rewards_mean = deque(maxlen=1000)
    done_flag = 0
    model_update_count = 0
    for epoch in range(config['start_epoch'], config['num_epochs']):
        if len(episode_rewards_mean) >= episode_rewards_mean.maxlen and np.mean(episode_rewards_mean) > EPISODE_REWARD_MEAN_STOP:
            break
        obses, infos = env.reset(options={'render_mode': 'human'}) 

        if epoch < imi_epoch or np.random.rand() < DEFALT_PROB_IMITATION:
           
            # imitation with cbs
            obses, optimal_actions, seq_lens = {'maps':[],'goal_vector':[]}, [], []
            while len(optimal_actions) < 5000:
                imi_obses, imi_infos = env.reset(options={'render_mode': 'rgb_array'}) 
                agents_list  = list(env.agents.values())
                agents_num   = env.num_agents
                agents_pos   = [agent.position for agent in agents_list]
                agents_goal  = [agent.goal for agent in agents_list]
                agents_name  = [agents.id_label for agents in agents_list]
                world_state  = env.world.state.copy()
                padded_paths = lmrp_generate_path(world_state, agents_pos, agents_goal, agents_name, config['PATH']) # lmrp find path
                if padded_paths == 0 or len(padded_paths) == 1: # 0 means no path, len(padded_paths) == 1 means init_agent_pos on it's goal.
                    continue
                # 现在padded_paths是一个新的二维列表，所有子列表长度一致
                # print(f'padded_paths:{padded_paths}')
                seq_len = len(padded_paths) - 1
                result  = env.parse_path(padded_paths, config['PATH'])
            
                for agents in result:
                    for maps, goal_vector, action in agents:
                        obses['maps'].append(maps)
                        obses['goal_vector'].append(goal_vector)
                        optimal_actions.append(action)
                seq_lens.append(seq_len)
            assert len(optimal_actions) == sum(seq_lens), f"optimal_actions: {len(optimal_actions)} != sum(seqs_lens): {sum(seq_lens)}"
            obses['maps']        = np.stack(obses['maps'])
            obses['goal_vector'] = np.stack(obses['goal_vector'])
            optimal_actions      = np.concatenate(optimal_actions,axis=0)
            assert len(optimal_actions) == sum(seq_lens), f"optimal_actions: {len(optimal_actions)} != sum(seq_lens): {sum(seq_lens)}"
            optimizer.zero_grad()
            init_state    = actor_net.get_initial_state()
            B             = len(seq_lens)
            init_state    = [s.unsqueeze(0).expand(B, -1, -1).to(config['device']) for s in init_state]
            obses_for_imi = {"obs": {'maps': torch.tensor(obses['maps']).to(device), 'goal_vector': torch.tensor(obses['goal_vector']).to(device)}}
            
            policy, state_out      = actor_net(obses_for_imi, init_state, seq_lens=torch.tensor(seq_lens)) # [B*seq_lens, n_actions]
            v_l = actor_net.value_function()
            
            imi_loss = F.cross_entropy(policy, torch.tensor(optimal_actions).to(device))
            imi_loss.backward()
            
            optimizer.step()
            scheduler.step(epoch+1, 0)
            if epoch % config['LOG']['print_interval'] == 0:
                logger.info(f"Epoch: {epoch}, imi loss: {imi_loss.detach().cpu().numpy()}")
                wandb.log({"imi_loss": imi_loss.detach().item()})
                
        else:
            init_state     = actor_net.get_initial_state()
            episode_reward = {agents_key: 0 for agents_key in obses.keys()}
            state          = [s.unsqueeze(0).expand(len(obses.keys()), -1, -1).to(device) for s in init_state]
            while not env.finished: 
                
                maps = torch.tensor(np.stack([obs['maps'] for agents_key, obs in obses.items()], axis=0)).to(device)
                goal_vector = torch.tensor(np.stack([obs['goal_vector'] for agents_key, obs in obses.items()], axis=0)).to(device)
                
                with torch.no_grad():
                    policy, state_o = actor_net({'obs': {'maps':maps, 'goal_vector':goal_vector}}, state, seq_lens=torch.tensor([1 for _ in range(config['ENV']['num_agents'])]))
                    vf = actor_net.value_function()
                
                train_valid = np.zeros_like(policy.detach().cpu().numpy()) # [B/A, 5]
                valid_actions = [agent.next_available_actions for agent in env.agents.values()]
                for i, va in enumerate(valid_actions):
                    for j in va:
                        train_valid[i][j] +=1
                policy = (policy.detach().cpu() * torch.tensor(train_valid))
                policy /= policy.sum(dim=1, keepdim=True)

                a = torch.distributions.Categorical(policy).sample().cpu().numpy()
                action_dict = {agents_key: a[i] for i, agents_key in enumerate(obses.keys())}

                step_obs, step_r, step_d, step_trunc, step_infos = env.step4train(action_dict)                
                episode_reward = {agents_key: episode_reward[agents_key] + step_r[agents_key] for agents_key in obses.keys()}
                
                for agents_key in action_dict.keys():
                    EPISODE_BUFFER.add(
                        agent_id          = int(agents_key[-1])-1,
                        observation       = obses[agents_key],
                        available_actions = valid_actions[int(agents_key[-1])-1],
                        action            = action_dict[agents_key],
                        reward            = step_r[agents_key],
                        done              = step_d[agents_key],
                        vf                = vf,
                    )

                obses = step_obs
                infos = step_infos
                state = [s.permute(1,0,2) for s in state_o]

                if step_d['__all__'] and done_flag == 0:
                    # 记录成功的例子
                    logger.debug(f"map_size: {env.map_size}, map_obstacle: {np.where(env.world.state==-1)}")
                    agents_acts = EPISODE_BUFFER.get_all_actions()
                    for agent in env.agents.values(): 
                        logger.debug(f"{agent}, action: {agents_acts[agent.id_label-1]}")
                    # 对完成任务的episode多获得一次obs
                    done_flag    += 1
                    env.finished  = False
                    continue
                if done_flag > 0:
                    episode_reward    = {agents_key: episode_reward[agents_key] - step_r[agents_key] for agents_key in obses.keys()}
                    step_d['__all__'] = True
                    env.finished      = True
                    done_flag         = 0
                    
                # episode ends?
                if step_trunc['__all__'] or step_d['__all__']:
                    # episode 结束时，记录 episode 的奖励
                    EXPERIENCE_BUFFER.add(EPISODE_BUFFER.buffer.copy(), (sum(episode_reward.values())/len(episode_reward)))
                    EPISODE_BUFFER.clear()

                    for agent_key in episode_reward.keys():
                        wandb.log({f'{agent_key}/episode_reward': episode_reward[agents_key]})
                        wandb.log({f'{agent_key}/episode_length': env.steps})
                        wandb.log({f'{agent_key}/episode_reward_per_step': (episode_reward[agents_key]/(env.steps+1))})
                        wandb.log({f'{agent_key}/value': vf[int(agent_key[-1])-1]})

                    wandb.log({f"all_agents/episode_reward": sum(episode_reward.values())/len(episode_reward)})
                    wandb.log({f"all_agents/episode_length": env.steps})
                    wandb.log({f"all_agents/episode_reward_per_step": (sum(episode_reward.values())/len(episode_reward)/(env.steps+1))})
                    wandb.log({f"all_agents/value": vf.mean()})
                    
                    episode_rewards_mean.append(sum(episode_reward.values())/len(episode_reward))
                    
                    if np.mean(episode_rewards_mean) >= config["max_episode_reward_mean"] and epoch > 1000:
                        config["max_episode_reward_mean"] = np.mean(episode_rewards_mean)
                        save_checkpoint(actor_net, optimizer, scheduler, epoch, config, config['SAVE']['best_model'])
                        logger.info(f"\n\n======Save model parameters with current max_episode_reward {np.mean(episode_rewards_mean)} in {config['SAVE']['best_model']} with logfile {config['LOG']['log_path']}======\n\n")
                    
                    if (epoch+1)%config['SAVE']['save_ckpt_freq'] == 0:
                        save_checkpoint(actor_net, optimizer, scheduler, epoch, config, config['SAVE']['ckpt'])
                        logger.info(f"\n\n===Save checkpoint at {epoch} epoch at {config['SAVE']['ckpt']}======\n\n")
                    
                    logger.info(f"Epoch: {epoch}, episode_reward_mean: {np.mean(episode_rewards_mean)}, episode_length: {env.steps}, Finish Task? {step_d['__all__']}")
                    
                    
                    # model update/training
                    if (epoch+1) % config['update_freq'] == 0:
                        model_update_count += 1
                        maps, goal_vectors, acts, disc_rews, advs, seq_lens = EXPERIENCE_BUFFER.sample(batch_size=config['batch_size']//(EPISODE_BUFFER_SIZE*config['ENV']['num_agents'])) # [B, *] sum(seq_lens) == B

                        optimizer.zero_grad()

                        assert torch.isnan(actor_net.cnn[0].weight).any() == False, f"Epoch: {epoch} at rl "
                        init_state      = actor_net.get_initial_state()
                        B               = len(seq_lens)
                        init_state      = [s.unsqueeze(0).expand(B, -1, -1).to(config['device']) for s in init_state]
                        obses_for_train = {"obs": {'maps': torch.tensor(maps).to(device), 'goal_vector': torch.tensor(goal_vectors).to(device)}}
                        
                        policy, state_out      = actor_net(obses_for_train, init_state, seq_lens=torch.tensor(seq_lens)) # [B, n_actions]
                        v_l = actor_net.value_function()

                        value_loss = F.mse_loss(v_l, torch.tensor(disc_rews, dtype=torch.float32).to(v_l.device))
                        
                        action_onehot = torch.zeros_like(policy) # [B, n_actions]
                        action_onehot.scatter_(dim=1, index=torch.tensor(acts).unsqueeze(-1).to(action_onehot.device), value=1.0)
                        responsible_out = torch.sum(policy * action_onehot, dim=1) #[B]
                        policy_loss     = -torch.log(responsible_out+1e-10) * torch.tensor(advs, dtype=torch.float32).to(responsible_out.device)
                        policy_loss     = policy_loss.mean()
                        
                        entropy = - policy * torch.log(policy) # [B, n_actions]
                        entropy = entropy.mean() # [B]
                        
                        if model_update_count % config['ENTROPY_DECAY_FREQ'] == 0:
                            config['ENTROPY_COEFF'] = max(config['ENTROPY_MIN'], config['ENTROPY_COEFF'] * config['ENTROPY_COEFF_DECAY'])
                        loss = policy_loss + 0.5*value_loss - config['ENTROPY_COEFF']*entropy
                        loss.backward()
                        # dot = make_dot(loss, params=dict(actor_net.named_parameters()))
                        # dot.render("simple_model_graph", format="png")
                        torch.nn.utils.clip_grad_norm_(actor_net.parameters(), max_norm=1.0)
                        optimizer.step()
                        scheduler.step(epoch+1, 0)
                        assert torch.isnan(actor_net.cnn[0].weight.grad).any() == False, f"Epoch: {epoch}, grad seems to be nan at rl,  "
                        assert torch.isnan(actor_net.cnn[0].weight).any() == False, f"Epoch: {epoch}, weight seems to be nan at rl "

                        EXPERIENCE_BUFFER.clear()
                        logger.info(f"\n===Epoch: {epoch}, loss: {loss.detach().item()}, policy_loss: {policy_loss.detach().item()}, value_loss: {value_loss.detach().item()}, entropy: {entropy.detach().item()}===\n")
                        wandb.log({'loss': loss.detach().item(), 'epoch': epoch})
                        wandb.log({'policy_loss': policy_loss.detach().item(), 'epoch': epoch})
                        wandb.log({'value_loss': value_loss.detach().item(), 'epoch': epoch})
                        wandb.log({'entropy': entropy.detach().item(), 'epoch': epoch})

                    break
    
    save_checkpoint(actor_net, optimizer, scheduler, epoch, config, config['SAVE']['best_model'])
    logger.info(f"The model reached the target metric {EPISODE_REWARD_MEAN_STOP} with {np.mean(episode_rewards_mean)} after {epoch} epochs.")

    # test
    # suc = 0
    # for _ in range(100):
    #     test_a2c(env, actor_net, config)
    # logger.info(f"Success rate: {suc/100}")


def wandb_set(args, config, run_id=None):
    notes = f"map_size: {args.map_size}x{args.map_size}, map_density: {args.PROB}, imi_prob: {args.imi_prob}, seed: {config['SEED']}"
    mode = 'disabled' if not args.wandb_log else 'online'
    if run_id is not None:
        wandb.login()
        wandb.init(id=run_id, 
                   resume  = "allow",
                   mode    = 'online',
                   project = "v9_single",
                   notes   = notes,
                   config  = config,
                   )
        return wandb.run.id
    else:
        wandb.login()
        wandb.init(
            # set the wandb project where this run will be logged
            project = "v9_single",
            notes   = notes,
            # track hyperparameters and run metadata
            config = config,
            mode   = mode,
        )
        return wandb.run.id


def config_loading(args, config_file):
    # config
    config = load_config(args.config_file)
    # device
    device           = torch.device(f"cuda:{args.gpu_id}") if torch.cuda.is_available() else torch.device("cpu")
    config['device'] = device
    # seed
    seed           = seed_set(config['SEED'])
    config['SEED'] = seed
    # logname
    current_time = time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())
    file_path    = Path(__file__).parent
    # log set
    config['PATH']['path_id'] = f"path_{current_time}"
    config['LOG']['log_path'] = Path(f"{file_path}/logs/log_{current_time}_{seed}.log")
    logger                    = configure_logger(config['LOG']['log_path'])
    config['LOG']['logger']   = logger

    # config update
    config.update({'DEFALT_PROB_IMITATION': args.imi_prob})
    config["ENV"]["num_agents"]          = args.num_agents
    config["ENV"]['obs_size']            = args.obs_size
    config["ENV"]["render_mode"]         = args.render_mode
    config["ENV"]["max_steps"]           = config["EPISODE_BUFFER_SIZE"] + 1
    config["ENV"]["OPTIONS"]["map_size"] = (args.map_size, args.map_size) if args.map_size > 0 else config['ENV']["OPTIONS"]['map_size']
    config["ENV"]["OPTIONS"]["PROB"]     = f'(0, {args.PROB})'
    config["ENV"]['training'] = True 

    config['SAVE']['file'] = Path(f"params/{args.map_size}_obstacle_{args.PROB}_imiprob_{args.imi_prob}_{config['SEED']}")
    config['SAVE']['file'].mkdir(parents=True, exist_ok=True)
    config['SAVE']['best_model'] = Path(f"{config['SAVE']['file']}") / Path('best_model_episode_mean_reward.pth')
    config['SAVE']['ckpt']       = Path(f"{config['SAVE']['file']}") / Path('save_ckpt.pth')
    
    # log info
    logger.info(f"MODEL SEED: {config['SEED']}")
    logger.info(f"DEVICE: {device}")
    logger.info(f"CONFIG: {config}")
    return config


def parse_args() -> argparse.ArgumentParser:
    """创建并配置命令行参数解析器。
    
    Returns:
        argparse.ArgumentParser: 配置好的参数解析器，包含以下参数：
            - gpu_id: GPU设备ID
            - map_size: 地图大小
            - PROB: 障碍物密度
            - num_agents: 智能体数量
            - imi_prob: 模仿学习概率
            - wandb_log: 是否使用wandb记录日志
            - obs_size: 观察范围大小
            - render_mode: 渲染模式
            - config_file: 配置文件路径
            - ckpt: 检查点路径
    """
    parser = argparse.ArgumentParser(description='Train A2C on MAPF')
    
    # GPU相关参数
    parser.add_argument('--gpu_id', 
                       type=int, 
                       default=0, 
                       help='gpu id')
    
    # 环境相关参数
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
    
    parser.add_argument('--obs_size', 
                       type=int, 
                       default=10, 
                       help='the range of observation')
    
    # 训练相关参数
    parser.add_argument('--imi_prob', 
                       type=float, 
                       default=0.2, 
                       help='imitation probability')
    
    # 日志相关参数
    parser.add_argument('--wandb_log', 
                       action='store_true', 
                       help='log to wandb')
    
    # 渲染相关参数
    parser.add_argument('--render_mode', 
                       type=str, 
                       default='human', 
                       help='rgb_array or human')
    
    # 文件路径相关参数
    parser.add_argument('--config_file', 
                       type=str, 
                       default='config.yml', 
                       help='config file')
    
    parser.add_argument('--ckpt', 
                       type=str, 
                       default=None, 
                    #    description="params/-1_obstacle_0.3_imiprob_0.2_9846/best_model_episode_mean_reward.pth",
                       help='None for training from scratch, checkpoint path')
    
    args = parser.parse_args()
    parent_path = os.getcwd()
    args.config_file = os.path.join(parent_path, args.config_file)

    return args


def main(args):
    if args.ckpt:
        checkpoint              = torch.load(args.ckpt)
        config                  = checkpoint['config']
        logger                  = configure_logger(config['LOG']['log_path'])
        config['LOG']['logger'] = logger

        config['start_epoch'] = checkpoint['epoch'] + 1
        wandb_run_id          = config.get('wandb_run_id', None)

        env                   = Ware(config)
        actor_net             = ActorNet(env.agent_observation_space, env.action_space, env.num_actions, {}, 'a3cnet').to(config['device'])
        optimizer             = create_optimizer_v2(actor_net, **optimizer_kwargs(SimpleNamespace(**config['optimal'])))
        scheduler, num_epochs = create_scheduler(SimpleNamespace(**config['optimal']), optimizer)
        actor_net.load_state_dict(checkpoint['model_state_dict'])  # 加载模型参数
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])  # 加载优化器状态
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])  # 加载调度器状态

        random.setstate(checkpoint['state']['random_state'])  # 恢复Python随机数生成器状态
        np.random.set_state(checkpoint['state']['np_random_state'])  # 恢复NumPy随机数生成器状态
        torch.random.set_rng_state(checkpoint['state']['torch_random_state'])  # 恢复PyTorch CPU随机数生成器状态
        torch.cuda.set_rng_state_all(checkpoint['state']['torch_cuda_random_state'])  # 恢复PyTorch GPU随机数生成器状态

        wandb_set(args, config, wandb_run_id)
        
        train_a2c(env, actor_net, optimizer, scheduler, config, imi_epoch=0)
        wandb.finish()

    else:
        config                 = config_loading(args, args.config_file)
        wandb_run_id           = wandb_set(args, config)
        config['wandb_run_id'] = wandb_run_id
        env                    = Ware(config)

        actor_net       = ActorNet(env.agent_observation_space, env.action_space, env.num_actions, {}, 'a3cnet').to(config['device'])
        actor_optimizer = create_optimizer_v2(actor_net, **optimizer_kwargs(SimpleNamespace(**config['optimal'])))
        actor_scheduler, num_epochs  = create_scheduler(SimpleNamespace(**config['optimal']), actor_optimizer)
        config['start_epoch']  = 0
        config['num_epochs']   = num_epochs
        train_a2c(env, actor_net, actor_optimizer, actor_scheduler, config)
        wandb.finish()

if __name__ == '__main__':
    args = parse_args()
    main(args)