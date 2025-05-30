from collections import deque
import scipy.signal as signal
import torch
import numpy as np
def discount(x, gamma):
    return signal.lfilter([1], [1, -gamma], x[::-1], axis=0)[::-1]

def good_discount(x, gamma):
    return discount(x, gamma)



class EpisodeBuffer:
    def __init__(self, max_size, num_agents):
        """
        初始化多智能体 buffer。

        :param max_size: 缓冲区的最大容量。
        :param num_agents: 智能体的数量。
        """
        self.max_size = max_size+1
        self.num_agents = num_agents
        self.buffer = [deque(maxlen=self.max_size) for _ in range(num_agents)]

    def add(self, agent_id, observation, available_actions, action, reward, done,vf):
        """
        向 buffer 中添加一条经验数据。

        :param agent_id: 智能体的 ID。
        :param observation: 观测。
        :param action: 动作。
        :param reward: 奖励。
        :param next_observation: 下一时刻的观测。
        :param done: 是否终止。
        """
        self.buffer[agent_id].append([observation, available_actions, action, reward, done, vf[agent_id].item()])

    def get_all_actions(self):
        actss = []
        for i in range(len(self.buffer)):
            acts = []
            for j, step_ctx in enumerate(self.buffer[i]):
                acts.append(step_ctx[2])
            actss.append(acts)
        return actss
    @staticmethod
    def sample(gamma, buffer):
        """
        从 buffer 中随机采样一批经验数据。

        :param batch_size: 采样的批次大小。
        :return: 采样的经验数据。
        """
        maps      = []
        goal_vectors = []
        available_actions = []
        actions    = []
        rewards    = []
        dones      = []
        vfs        = []
        advantages = []
        seq_lens = []
        dis_rew = []
        adv = []
        for i in range(len(buffer)):
            for j, step_ctx in enumerate(buffer[i]):
                # single agent experience in one episode
                maps.append(step_ctx[0]['maps'])
                goal_vectors.append(step_ctx[0]['goal_vector'])
                available_actions.append(step_ctx[1])
                actions.append(step_ctx[2])
                rewards.append(step_ctx[3])
                dones.append(step_ctx[4])
                vfs.append(step_ctx[5])

            discounted_rewards = discount(rewards, gamma)[:-1]
            advantages = rewards[:-1] + gamma * np.array(vfs[1:]) - np.array(vfs[:-1])
            advantages = discount(advantages, gamma)
            seq_lens.append(j)
            
            maps.pop(-1)
            goal_vectors.pop(-1)
            available_actions.pop(-1)
            actions.pop(-1)
            dones.pop(-1)

            rewards = []
            vfs = []
            dis_rew.extend(discounted_rewards)
            adv.extend(advantages)

        if maps == []:
            return None, None, None, None, None, None
        else:
            return np.stack(maps, axis=0), np.stack(goal_vectors, axis=0), np.stack(actions, axis=0), dis_rew, adv, seq_lens

    def __len__(self):
        """
        返回 buffer 中存储的经验数据数量。
        """
        return len(self.buffer[0])
    
    def is_full(self):
        return len(self) == self.max_size
    
    def clear(self):
        self.buffer.clear()
        self.buffer = [deque(maxlen=self.max_size) for _ in range(self.num_agents)]

    
def softmax(x, temperature=10.0):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp((x - np.max(x)) / temperature)
    return e_x / e_x.sum(axis=0)

class ExperienceBuffer:
    def __init__(self, max_size):
        """
        初始化多智能体 buffer。

        :param max_size: 缓冲区的最大容量。
        :param num_agents: 智能体的数量。
        """
        self.max_size = max_size
        self.buffer = deque(maxlen=max_size)
        self.episode_reward = deque(maxlen=max_size)

    def add(self, episode_buffer, episode_reward):
        """
        向 buffer 中添加一条经验数据。

        :param agent_id: 智能体的 ID。
        :param observation: 观测。
        :param action: 动作。
        :param reward: 奖励。
        :param next_observation: 下一时刻的观测。
        :param done: 是否终止。
        """
        self.buffer.append(episode_buffer)
        self.episode_reward.append(episode_reward)
    
    def sample(self, batch_size):
        """
        从 buffer 中随机采样一批经验数据。

        :param batch_size: 采样的批次大小。
        :return: 采样的经验数据。
        """
        
        if batch_size < len(self.buffer): 
            ew = (np.array(self.episode_reward) - min(self.episode_reward))
            probability = softmax(ew)
            index = np.random.choice(len(self.buffer), size=batch_size, replace=False, p=probability)
        else: 
            index = np.array(range(len(self.buffer)))
        
        mapss     = []
        goal_vectorss = []
        disc_rewss = []
        advss      = []
        actss      = []
        seq_lenss  = [] 
        for id in index: 
            maps, goal_vectors, actions, disc_rews, advs, seq_lens = EpisodeBuffer.sample(0.9, self.buffer[id])
            if maps is None:
                continue
            mapss.append(maps)
            goal_vectorss.append(goal_vectors)
            actss.append(actions)
            disc_rewss.extend(disc_rews)
            advss.extend(advs)
            seq_lenss.extend(seq_lens)

        mapss = np.concatenate(mapss, axis=0)
        goal_vectorss = np.concatenate(goal_vectorss, axis=0)
        actss = np.concatenate(actss, axis=0)
        assert mapss.shape[0] == sum(seq_lenss) == len(disc_rewss) == len(advss) == actss.shape[0] == goal_vectorss.shape[0], "The maps/vector number error"


        return mapss, goal_vectorss, actss, disc_rewss, advss, np.array(seq_lenss)

    def __len__(self):
        """
        返回 buffer 中存储的经验数据数量。
        """
        return len(self.buffer)

    def clear(self):
        self.buffer.clear()
        self.episode_reward.clear()
        self.buffer = deque(maxlen=self.max_size)
        self.episode_reward = deque(maxlen=self.max_size)
