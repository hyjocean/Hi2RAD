import numpy as np
import torch
import os
import re
import time
import pygame
import seaborn as sns
import gymnasium as gym
import random
from typing import List, Optional, Tuple, Union
from utils.map2nxG import lmrp_generate_path
from gymnasium import spaces
from collections import OrderedDict
from ENV.agent import Agent
from utils.utils import seed_set
from ENV.world import State, setWorld, setWorld4train
from ray.rllib.env.multi_agent_env import MultiAgentEnv
from datetime import datetime

"""Warehouse Environment class implementing a multi-agent warehouse scheduling simulation environment.

This class inherits from Ray's RLLib MultiAgentEnv class and implements a custom environment
where multiple agents navigate in a grid-based warehouse to reach their respective goals.

Attributes:
    opposite_actions (dict): Dictionary mapping actions to their opposite actions
    dirDict (dict): Dictionary mapping actions to direction vectors
    actionDict (dict): Dictionary mapping direction vectors to actions
"""

class Ware(MultiAgentEnv):
    """
    A multi-agent environment for warehouse simulation.
    This class extends the MultiAgentEnv class from Ray's RLLib and implements a custom environment
    where multiple agents navigate a grid-based warehouse to reach their goals.
    """

    opposite_actions = {0: -1, 1: 3, 2: 4, 3: 1, 4: 2, 5: 7, 6: 8, 7: 5, 8: 6}
    dirDict = {0: (0, 0), 1: (0, 1), 2: (1, 0), 3: (0, -1),
               4: (-1, 0), 5: (1, 1), 6: (1, -1), 7: (-1, -1), 8: (-1, 1)}
    actionDict = {v: k for k, v in dirDict.items()}

    def __init__(self, config):
        """
        Initializes the warehouse environment with the given configuration.

        Args:
            config (dict): Configuration dictionary containing environment settings.
        """
        super().__init__()
        self.config      = config
        self.num_actions = config["ENV"]["num_actions"]
        self.num_agents  = config["ENV"]["num_agents"]
        self.obs_size    = config["ENV"]["obs_size"]
        self.max_steps   = config["ENV"]["max_steps"]
        self.options     = config["ENV"]["OPTIONS"]
        
        self.training    = config["ENV"]["training"]
        self.steps       = 0
        self.finished    = False
        self.truncated   = False
        self.render_mode = config["ENV"]["render_mode"]
        self.shuffled_agents_name = None
        self.warn_poss = {}
        self.agents_further_view = {}
        self.stop_flag = {}
        self.max_num_complete = 0
        self.timecomplete = time.time()

        self.action_space = gym.spaces.Discrete(self.num_actions)
        self.agent_observation_space = gym.spaces.Dict(
            OrderedDict(
                maps=spaces.Box(-2, np.inf,
                                shape=(4, self.obs_size, self.obs_size),
                                dtype=np.float32),
                goal_vector=spaces.Box(-2, np.inf,
                                       shape=(1, 3),
                                       dtype=np.float32),
            ))
        self.observation_space = gym.spaces.Dict(
            {f"agent_f{i+1}": self.agent_observation_space for i in range(self.num_agents)})

        self.truncated_dict = {f'agent_f{i+1}': False for i in range(self.num_agents)}
        self.viewer = None
        

    def reset(self, seed=None, options=None):
        """
        Resets the environment to its initial state.

        Args:
            seed (int, optional): Seed for random number generation. Defaults to None.
            options (dict, optional): Additional options for resetting the environment. Defaults to None.

        Returns:
            tuple: A tuple containing observations and infos.
        """
        self.steps     = 0
        self.finished  = False
        self.truncated = False
        self.agents_further_view = {}
        if self.training:
            self.render_mode = options['render_mode']
        shuffle_agent_index_map = [-1]*self.num_agents
        # if options == {} or options is None:
        self.options.update(options)
        self._create_world(seed, self.options)
        
        self.shuffled_agents_name = [item[0] for item in sorted(self.agents.items(), key=lambda item: item[1].num_occupy)]
        
            # shuffle_agent_index_map[]s
        time0 = time.time()
        obs = {name: OrderedDict(self._observe(self.agents[name].id_label, 0, True)) for idx,name in enumerate(self.shuffled_agents_name)}
        # next_available_actions = [self._listNextValidActions(agent.id_label) for key, agent in self.agents.items()]
        infos = {'__common__':{'mask': torch.tensor([True]*self.num_agents)}}
        # infos = {f'agent_f{i+1}': {'next_available_actions':next_available_actions[i]} for i in range(len(next_available_actions))}
        # all agents' observations {'agent_f1': {'maps': np.array, 'goal_vector': np.array}, 'agent_f2': {'maps': np.array, 'goal_vector': np.array}, ...}
        if self.render_mode == "human":
            self.render()
        return obs, infos

    def _create_world(self, seed, options):
        """
        Creates the world based on the given options.

        Args:
            seed (int): Random seed for world generation
            options (dict): Configuration options for world creation, including:
                - map_size: Size of the map
                - world: World layout
                - agents: Initial positions of agents
                - goals: Goal positions of agents
                - PROB: Probability for obstacle generation
                - pickup_lots: List of pickup point positions
                - dropoff_lots: List of dropoff point positions
                - parking_lots: List of parking spot positions
        """
        if isinstance(options['map_size'], tuple):
            SIZE = options['map_size']
        else:
            SIZE = eval(options['map_size'])

        if not self.training:
            
            self.map_size = SIZE
            self.map_shape = eval(options['map_shape'])
            h, w = self.map_shape

            if h == w:
                specify_wolrd = np.array(eval(options['world']))
                world, goals = np.zeros((h, w)), np.zeros((h, w),  dtype=object)
                world[specify_wolrd=='-1'] = -1
                for idx, (start,goal) in enumerate(zip(options['agents'],options['goals'])):
                    world[eval(start)] = idx+1
                    goals[eval(goal)] = [idx+1]
                # for i in range(0, h):
                #     for j in range(0, w):
                #         if specify_wolrd[i, j].startswith('a'):
                #             world[i, j] = int(specify_wolrd[i, j][2:])
                #         elif specify_wolrd[i, j].startswith('g'):
                #             goals[i, j] = [int(specify_wolrd[i, j][2:])]
                self.world = setWorld({"PROB": (0, options["PROB"]),
                                       "SIZE": self.map_size,
                                       "DIAGONAL_MOVEMENT": False,
                                       "num_agents": self.num_agents,
                                       "map_shape": eval(options["map_size"]),
                }, world0=world, goals0=goals, blank_world=False)
            elif h != w:
                pickup_lots = options.get('pickup_lots', [(h-1, i) for i in range(1, w, 2)])
                dropoff_lots = options.get('dropoff_lots', [(0, i) for i in range(0, w, 2)])
                parking_lots = options.get('parking_lots', [])
                pickup_lots = [eval(i) for i in pickup_lots]
                dropoff_lots = [eval(i) for i in dropoff_lots]

                if parking_lots == []:
                    for i in range(3, h-3, 2):
                        for j in range(3, w-3, 2):
                            parking_lots.append((i, j))

                parking_lots = [eval(i) for i in parking_lots]
                # parking_lots = [(h//2-3, i) for i in range(w//8, (w//8) *7, 3)] +[(h//2, i) for i in range(w//8, (w//8) *7, 3)]+[(h//2 + 3, i) for i in range(w//8, (w//8) *7, 3)]
                assert len(parking_lots) >= self.num_agents, "Parking lots are not enough"
                self.world = setWorld({"PROB": (0, options.get("PROB", 0.0001)),
                                       "SIZE": self.map_size,
                                       "DIAGONAL_MOVEMENT": False,
                                       "num_agents": self.num_agents,
                                       "map_shape": eval(options["map_shape"]),
                                       "pickup_lots": pickup_lots,
                                       "dropoff_lots": dropoff_lots,
                                       "parking_lots": parking_lots,
                                       "agents_locs": options.get('agents', None),
                                       })
        else:
            self.map_size = np.random.choice(
            [SIZE[0], SIZE[0]*.5+SIZE[1]*.5, SIZE[1]], p=[.25, .25, .5])
            self.world = setWorld4train({"PROB": eval(options["PROB"]),
                               "SIZE": self.map_size,
                               "DIAGONAL_MOVEMENT": options["DIAGONAL_MOVEMENT"],
                               "num_agents": self.num_agents})
            # self.world = setWorld({"PROB": (0, options.get("PROB", 0.0001)),
            #                            "SIZE": self.map_size,
            #                            "DIAGONAL_MOVEMENT": False,
            #                            "num_agents": self.num_agents,
            #                            "map_shape": eval(options["map_size"]),
            #                            "pickup_lots": options.get('pickup_lots', None),
            # })
        a = []
        for agent in self.agents.values():
            a.append((agent.start_pos == agent.goal).all())
        if sum(a) == len(a):
            self._create_world(seed, options)

    @property
    def agents(self):
        """
        Returns the agents in the environment.

        Returns:
            dict: A dictionary of agents.
        """
        return self.world.agents

        
    def get_forward_positions(self, agent: Agent, direction: int) -> Tuple[Tuple[int, int], ...]:
        """Get the forward positions for an agent.

        Calculates the positions in front of the agent in a given direction, including:
        1. First cell in front
        2. Second cell in front
        3. Left side cell
        4. Right side cell
        5. Back cell

        Args:
            agent (Agent): The agent to calculate forward positions for
            direction (int): Movement direction, where:
                0: Stationary
                1: Right
                2: Down
                3: Left
                4: Up

        Returns:
            tuple: A tuple containing the forward positions.
        """
        # 方向向量映射
        direction_vectors = {
            1: [0, 1],   # 右
            2: [1, 0],    # 下
            3: [0, -1],    # 左
            4: [-1, 0],    # 上
        }
        cur_pos = tuple(agent.grid_pos)
        forward_pos1 = cur_pos
        forward_pos2 = cur_pos
        occupy_pos3 = cur_pos
        occupy_pos4 = cur_pos
        occupy_pos5 = cur_pos
        if agent.done_goals:
            return forward_pos1, forward_pos2, occupy_pos3, occupy_pos4, occupy_pos5
        # 获取方向向量
        if direction == 0 or agent.speed == 0:
            # 原地不动，上下左右和自己为禁区
            forward_pos1 = (cur_pos[0]+1, cur_pos[1]+0)
            forward_pos2 = (cur_pos[0]+0, cur_pos[1]+1)
            occupy_pos3 = (cur_pos[0]+0, cur_pos[1]-1)
            occupy_pos4 = (cur_pos[0]-1, cur_pos[1]+0)
            return forward_pos1, forward_pos2, occupy_pos3, occupy_pos4, occupy_pos5
        else:
            dir_vector = direction_vectors[direction]
            cur_pos = agent.grid_pos
            cur_position = agent.position
            # 计算前方两个位置
            forward_pos1 = (
                cur_pos[0] + dir_vector[0],
                cur_pos[1] + dir_vector[1]
            )

            forward_pos2 = (
            cur_pos[0] + 2 * dir_vector[0],
            cur_pos[1] + 2 * dir_vector[1]
            )
            
            # 后方禁区边界
            if agent.speed == 0:
                if direction == 1:
                    dir_vector = direction_vectors[3]
                    occupy_pos5 = (cur_pos[0]+dir_vector[0], cur_pos[1]+dir_vector[1])
                if direction == 2:
                    dir_vector = direction_vectors[4]
                    occupy_pos5 = (cur_pos[0]+dir_vector[0], cur_pos[1]+dir_vector[1])
                if direction == 3:
                    dir_vector = direction_vectors[1]
                    occupy_pos5 = (cur_pos[0]+dir_vector[0], cur_pos[1]+dir_vector[1])
                if direction == 4:
                    dir_vector = direction_vectors[2]
                    occupy_pos5 = (cur_pos[0]+dir_vector[0], cur_pos[1]+dir_vector[1])
            else:
                occupy_pos5 = (cur_pos[0]+dir_vector[0], cur_pos[1]+dir_vector[1])
            return forward_pos1, forward_pos2, occupy_pos3, occupy_pos4, occupy_pos5

    def update_further_view(self, agent: Agent) -> None:
        """Update the agent's extended field of view.

        Updates the agent's perception of the surrounding environment, including:
        1. Get forward positions
        2. Update warning positions
        3. Update agent's extended field of view
        4. Adjust speed mode

        Args:
            agent (Agent): The agent whose field of view needs to be updated
        """
        heading = agent.heading
        
        # 获取前后左右五个坐标
        forward_pos1, forward_pos2, occupy_pos3, occupy_pos4, occupy_pos5 = self.get_forward_positions(agent, heading)        
        self.warn_poss.update({agent.name: set((tuple(forward_pos1), tuple(forward_pos2), tuple(occupy_pos3), tuple(occupy_pos4), tuple(occupy_pos5)))})
        
        for pos in set((tuple(forward_pos1), tuple(forward_pos2), tuple(occupy_pos3), tuple(occupy_pos4), tuple(occupy_pos5))):
            if pos in self.agents_further_view:
                self.agents_further_view[pos].append(agent.id_label)
            else:
                self.agents_further_view[pos] = [agent.id_label]
        
        if agent.speed_mode == [0.4, 0.3, 0.2]: # agent处于加速状态，且前方第二个格子已被占据，则应改为减速状态。
            if forward_pos2 in self.agents_further_view and self.agents_further_view[forward_pos2][0] != agent.id_label:
                agent.speed_mode = [0, 0.1, 0.2, 0.2, 0.2, 0.2]
            # pass

        if agent.speed_mode == [0, 0.1, 0.2, 0.2, 0.2, 0.2]:
            if self.agents_further_view[forward_pos2][-1] == agent.id_label:
                self.agents_further_view[forward_pos2].pop()
                if self.agents_further_view[forward_pos2] == []:
                   del self.agents_further_view[forward_pos2]

    
    def step4train(self, action_dict):
        """
        action_dict: {agent_id: action}
        """
        self.steps += 1
        action_list = list(action_dict.values())
        action_statuss = [self.world.act(action, i+1)
                          for i, action in enumerate(action_list)]
        for agent in self.agents.values():
            agent.position = agent.grid_pos

        rew, blk = zip(*[self.reward(index, action, action_status) for index,
                       (action, action_status) in enumerate(zip(action_list, action_statuss))])
        numComplete = self.world.done()
        self.finished = numComplete == self.num_agents
        finish_reward = self.config['REWARD']['FINISH_REWARD'] if self.finished else 0
        reward_dict = {f"agent_f{i+1}": r +
                       finish_reward for i, r in enumerate(list(rew))}
        bloking_dict = {f"agent_f{i+1}": b for i, b in enumerate(list(blk))}

        next_obs_dict = {f'{key}': OrderedDict(self._observe(
            agent.id_label, agent.action_history[-1], True)) for key, agent in self.agents.items()}
        valid_actions = np.asarray(action_statuss) >= 0
        next_available_actions = [self._listNextValidActions(
            self.agents[key].id_label, action) for key, action in action_dict.items()]

        truncated_dict = {
            f"agent_f{i+1}": not valid_actions[i] for i in range(len(valid_actions))}
        dones_dict = {
            f"{key}": True if self.finished else False for key, agent in self.agents.items()}
        truncated_dict["__all__"] = any(truncated_dict.values())
        dones_dict["__all__"] = self.finished

        infos = {}
        for key, agent in self.agents.items():
            assert action_dict.keys() == self.agents.keys(
            ), f"Agent keys not equal to action_dict keys {action_dict.keys()}"
            infos[key] = {"position": agent.position,
                          "next_available_actions": next_available_actions[int(key[-1])-1],
                          "prev_action": action_dict[key],
                          "collioion": action_statuss[int(key[-1])-1] < 0,
                          "reward": reward_dict[key],
                          "done": agent.position == agent.goal, }
        infos["__common__"] = {"finished": self.finished,
                               "max_steps": self.max_steps,
                               "curr_steps": self.steps,
                               }

        assert dones_dict["__all__"] == self.finished, "Agent Dones not equal to world done"

        if self.steps >= self.max_steps:
            infos["__common__"] = {"finished": self.finished,
                                   "max_steps": self.max_steps,
                                   "curr_steps": self.steps,
                                   "time_limit": True}
            truncated_dict["__all__"] = True
        
        if self.render_mode == "human":
            self.render()
        return next_obs_dict, reward_dict, dones_dict, truncated_dict, infos


    def _observe(self, agent_id: int, action: int, is_observe: bool) -> dict:
        """Get observation information for a specified agent.

        Args:
            agent_id (int): Agent ID
            action (int): Current action being executed
            is_observe (bool): Whether to recalculate observation information

        Returns:
            dict: Dictionary containing observation information:
                - maps: Array containing position map, goal map, other agents' goal map, and obstacle map
                - goal_vector: Goal vector [dx, dy, mag]
        """
        # print("agent_id:", agent_id)
        # agent_id = int(agent_id[-1]) if agent_id.startswith('agent') else agent_id
        assert (agent_id > 0)
        agent = self.agents[f'agent_f{agent_id}']
        agent.speed_history.append(agent.speed)
        if agent.speed_history[0] == 0 and agent.speed_history[-1] == 0:
            grid_num = np.ceil(sum(agent.speed_history))
            self.compute_grid_time(agent, grid_num)
        top_left       = (self.world.getPos(agent_id)[0]-self.obs_size//2, self.world.getPos(agent_id)[1]-self.obs_size//2)
        bottom_right   = (top_left[0]+self.obs_size, top_left[1]+self.obs_size)
        obs_shape      = (self.obs_size, self.obs_size)

        goal_map       = np.zeros(obs_shape)
        poss_map       = np.zeros(obs_shape)
        oth_pos_map    = np.zeros(obs_shape)
        goals_map      = np.zeros(obs_shape)
        obs_map        = np.zeros(obs_shape)
        agent_further_map = np.zeros(obs_shape)

        visible_agents = []
        # dx,dy,mag =0,0,0
        if is_observe:
            for i in range(top_left[0], top_left[0]+self.obs_size):
                for j in range(top_left[1], top_left[1]+self.obs_size):
                    if i >= self.world.state.shape[0] or i < 0 or j >= self.world.state.shape[1] or j < 0:
                        # out of bounds, just treat as an obstacle
                        obs_map[i-top_left[0], j-top_left[1]] = 1
                        continue
                    state_value = self.world.state[i, j]
                    if state_value == -1:
                        # obstacles
                        obs_map[i-top_left[0], j-top_left[1]] = 1
                    elif state_value == agent_id:
                        # agent's position
                        poss_map[i-top_left[0], j-top_left[1]] = 1
                    elif state_value > 0:
                        # other agents' positions
                        visible_agents.append(self.world.state[i, j])
                        oth_pos_map[i-top_left[0], j-top_left[1]] = 1

                    goal_value = self.world.goals[i, j]
                    if (goal_value != 0) and (agent_id in goal_value):
                        goal_map[i-top_left[0], j-top_left[1]] = 1
                    if (i, j) in self.agents_further_view:
                            agent_further_map[i-top_left[0], j-top_left[1]] = 1

            for agent in visible_agents:
                x, y = self.world.getGoal(agent)
                min_node = (max(top_left[0], min(top_left[0] + self.obs_size - 1, x)),
                            max(top_left[1], min(top_left[1] + self.obs_size - 1, y)))
                goals_map[min_node[0] - top_left[0], min_node[1] - top_left[1]] = 1


            dx = self.world.getGoal(agent_id)[0]-self.world.getPos(agent_id)[0]
            dy = self.world.getGoal(agent_id)[1]-self.world.getPos(agent_id)[1]
            mag = (dx**2+dy**2)**.5
            if mag != 0:
                dx = dx/mag
                dy = dy/mag
            if 200 < mag:
                mag = 200
            elif mag > 100:
                mag = 100
            # 当前agent的相对位置，目标的相对位置，所有agent目标的相对位置，和障碍物相对位置
            # print('time1', time.time()-time0)

            occupy_map = obs_map + oth_pos_map
            occupy_map[occupy_map>1] = 1
            # num_occupy = np.log1p(occupy_map[4:7, 4:7].sum()) + poss_map.sum()
            num_occupy = np.log1p(occupy_map.sum()) + poss_map.sum()
            num_occupy1 =np.log1p(occupy_map[4:7, 4:7].sum()) + poss_map.sum()
            self.agents[f'agent_f{agent_id}'].num_occupy = [num_occupy, num_occupy1]
            obs_map = obs_map + agent_further_map + oth_pos_map
            obs_map[obs_map>1] = 1

        # time2 = time.time()
        self.agents[f'agent_f{agent_id}'].next_available_actions = self._listNextValidActions(agent_id, 0 if self.agents[f'agent_f{agent_id}'].done_goals else action)
        # print('time3', time.time()-time2)
        # time3 = time.time()
        # print(self.steps, f'agent_f{agent_id}', self.agents[f'agent_f{agent_id}'].next_available_actions)
        self.update_further_view(self.agents[f'agent_f{agent_id}'])
        # print('time4', time.time()-time3)

        if is_observe:
            observation = {'maps': np.stack([poss_map, goal_map, goals_map, obs_map], axis=0, dtype=np.float32), 'goal_vector': np.array([[dx, dy, mag]], dtype=np.float32)}
            self.agents[f'agent_f{agent_id}'].last_obs = observation
        else:
            observation = self.agents[f'agent_f{agent_id}'].last_obs
        # print('time4', time.time()-time3)
        return observation

    def reward(self, index: int, action: int, action_status: int, path_cfg=None) -> Tuple[float, bool]:
        """Calculate the reward value for an agent.

        Args:
            index (int): Agent index
            action (int): Action being executed
            action_status (int): Status of the executed action
            path_cfg: Path configuration (optional)

        Returns:
            Tuple[float, bool]: Returns a tuple containing:
                - float: Reward value
                - bool: Flag indicating if the agent is blocked
        """
        blocking = False
        if action == 0:  # staying still
            if action_status == 1:  # stayed on goal
                reward = self.config['REWARD']['GOAL_REWARD']
                # x=self.get_blocking_reward(index+1, path_cfg)
                # reward+=x
                # if x<0:
                #     blocking=True
            elif action_status == 0:  # stayed off goal
                reward = self.config['REWARD']['IDLE_COST']
        else:  # moving
            if (action_status == 1):  # reached goal
                reward = self.config['REWARD']['GOAL_REWARD']
            elif (action_status == -3 or action_status == -2 or action_status == -1):  # collision
                reward = self.config['REWARD']['COLLISION_REWARD']
            elif (action_status == 2):  # left goal
                reward = self.config['REWARD']['ACTION_COST']
            else:
                reward = self.config['REWARD']['ACTION_COST']
        return reward, blocking
    
    def shufle_agents(self) -> List[str]:
        """Prioritize agents based on specific criteria.

        Sort agents according to the following conditions:
        1. Speed (descending order)
        2. Obstacle density in field of view
        3. Obstacle density in local field of view

        Returns:
            List[str]: List of agent names sorted by priority
        """
        
        shufle_name = [item[0] for item in sorted(self.agents.items(), key=lambda item: (-item[1].speed, item[1].num_occupy[0], item[1].num_occupy[1]))]
        return shufle_name
    
    
    def check_obstacle(self, agent: Agent, action: int) -> int:
        """Check if there are obstacles in front of the agent.

        Args:
            agent (Agent): The agent to check for obstacles
            action (int): The action being executed by the agent

        Returns:
            int: Returns 1 if an obstacle is present, 0 otherwise
        """
        pos = agent.position
        direction = self.world.getDir(action)
        check_pos = (int(pos[0])+2*direction[0], int(pos[1])+2*direction[1])
        if (check_pos[0] >= self.world.state.shape[0]) or (check_pos[0] < 0) or (check_pos[1] >= self.world.state.shape[1]) or (check_pos[1] < 0) :
            return 1
        if self.world.state[check_pos] == -1:
            return 1
        
        # if check_pos == tuple(agent.grid_pos):
        #     return 1
        
        if check_pos in self.agents_further_view:
            if self.agents_further_view[check_pos][0] != agent.id_label:
                return 1
            if len(self.agents_further_view[check_pos]) > 1:
                return 1
            return 0

        return 0
    
    def compute_grid_time(self, agent: Agent, grid_num: float) -> None:
        """Calculate the time required for an agent to move a specified number of grid cells.

        Args:
            agent (Agent): The agent to calculate movement time for
            grid_num (float): Number of grid cells to move

        """
        grid_dis = 0.25 #(m)
        acc = 4.5 #(m/s2)
        max_v = 1.5 # (m/s)
        distance = grid_dis * grid_num 
        if grid_num == 0: # stay加一个固定值
            time = 1/27 # 1s/27
        elif 0 < grid_num <= 2: # 加速并减速
            time = np.sqrt(distance / acc)
        elif grid_num > 2:
            time0 = np.sqrt(2*grid_dis / acc)
            time1 = (grid_num-2)*grid_dis / max_v 
            time = time0 + time1   

        agent.spend_time += time
        agent.speed_history = [0]


    def check_turn(self, agent: Agent, action: int) -> int:
        """检查智能体是否需要转向。

        Args:
            agent (Agent): 要检查的智能体
            action (int): 智能体的动作

        Returns:
            int: 如果需要转向返回1，否则返回0
        """
        cur_pos = agent.position
        direction = self.world.getDir(action)
        next_pos1 = (int(cur_pos[0]+direction[0]), int(cur_pos[1]+direction[1]))
        next_pos2 = (int(cur_pos[0]+2*direction[0]), int(cur_pos[1]+2*direction[1]))

        goal_pos = tuple(agent.goal)
        dis_pos1_goal = (next_pos1[0]-goal_pos[0])**2+(next_pos1[1]-goal_pos[1])**2
        dis_pos2_goal = (next_pos2[0]-goal_pos[0])**2+(next_pos2[1]-goal_pos[1])**2
        if dis_pos1_goal < dis_pos2_goal: # 下一格与目标之间的距离小于未来抵达的第二个位置与目标之间的距离，意味着不转弯的话，会离目标更远，所以这里需要停下来判断是否转弯
            mode = 1
        else:
            mode = 0
        return mode
    
    def update_speed(self, agent: Agent) -> None:
        """Update the agent's speed.

        Updates the agent's velocity based on its state and flags, including:
        - Speed updates in stationary state
        - Acceleration process
        - Deceleration process
        - Constant velocity motion

        Args:
            agent (Agent): The agent whose speed needs to be updated
        """
        if agent.stop_flag:
            if agent.speed == 0 and agent.speed_mode == []:
                agent.speed_mode = [0, 0.1, 0.2, 0.2, 0.2, 0.2, 0.1] # 行动一格
                agent.speed = agent.speed_mode.pop()
            elif agent.speed in [0.4, 0.5] and agent.speed_mode == []:
                agent.speed_mode = [0, 0.1, 0.2, 0.3, 0.4] # 减速
                agent.speed = agent.speed_mode.pop()
            # elif agent.speed == 0.1 and agent.speed_mode == 
            else:
                agent.speed = agent.speed_mode.pop()
            
        else:
            if agent.speed == 0 and agent.speed_mode == []:
                agent.speed_mode = [0.4, 0.3, 0.2, 0.1] # 加速
                agent.speed = agent.speed_mode.pop()
            elif agent.speed in [0.4, 0.5] and agent.speed_mode == []:
                agent.speed_mode = [0.5, 0.5] # 匀速
                agent.speed = agent.speed_mode.pop()
            else:
                agent.speed = agent.speed_mode.pop()

        # print('agent speed:', self.steps, agent.id_label, agent.speed_mode)
    def act(self, agent: Agent, action: int) -> None:
        """Execute the agent's action.

        Args:
            agent (Agent): The agent executing the action
            action (int): The action to be executed

        Note:
            - Updates the agent's position, heading, and path length
            - Handles grid position updates
        """
        if action == 0 and agent.done_goals == 0:
            agent.speed = 0
            agent.speed_mode = []
        direction = self.world.getDir(action)
        ax, ay = agent.position
        dx, dy = direction
        agent.position = (round(ax+dx*agent.speed,1), round(ay+dy*agent.speed,1))
        new_x, new_y = agent.position
        agent.heading = action
        agent.path_length += agent.speed

        if new_x.is_integer() and new_y.is_integer() and agent.speed != 0:
            self.world.act(action, agent.id_label)
            agent.grid_pos = (int(new_x), int(new_y))

    
    def step(self, action_dict: dict) -> Tuple[dict, dict, dict, dict, dict]:
        """Environment step function.

        Args:
            action_dict (dict): Dictionary containing actions for each agent

        Returns:
            Tuple[dict, dict, dict, dict, dict]: Returns a tuple containing:
                - next_obs_dict: Next observation state
                - reward_dict: Reward values
                - dones_dict: Completion status
                - truncated_dict: Truncation status
                - infos: Additional information
        """
        if self.steps == 0:
            self.time1 = time.time()
            print(self.time1)

        self.steps += 1
        print(self.steps)
        reward_dict = {}
        blocking_dict = {}
        shuffle_idx = 0
        # print(self.steps, action_dict)
        time_step0 = time.time()
        # a = self.build_dependency_graph(self.agents_further_view)
        # b = self.build_trees(a)
        # print(len(b), max(list(map(lambda x: len(x), b))))
        for seq_idx, name in enumerate(self.shuffled_agents_name):

            x,y = self.agents[name].position
            
            if (x.is_integer() and y.is_integer()): # 处于格子中心状态，计算下一格是否需要停下来转向，下两格是否存在障碍物，更新stop_flag
                # 是否存在障碍物:
                mode = self.check_obstacle(self.agents[name], action_dict[name])
                if mode == 0: # 不存在障碍物，检查前方下一格是否需要停下来转向
                    mode = self.check_turn(self.agents[name], action_dict[name])
                self.agents[name].stop_flag = True if mode == 1 else False
            self.update_speed(self.agents[name])
            self.act(self.agents[name], action_dict[name])
            
        
        timespeedact = time.time()-time_step0
        self.agents_further_view = {}

        
        numComplete = self.world.done()
        self.finished = numComplete == self.num_agents
        # if numComplete>self.max_num_complete:
        #     self.max_num_complete = numComplete
        #     self.timecomplete = time.time()
        # else:
        #     if time.time()-self.timecomplete>15:
        #         self.finished = True
        #         finished_time = self.timecomplete - self.time1
        #         print('finished_time', finished_time, numComplete)
        
        if self.finished:
            self.time2 = time.time()
            print('during_time', self.time2-self.time1)
        if self.steps % 5000 == 0:
            print(self.steps, numComplete, sum([len(agent.goal_list) for agent in self.agents.values()]), time.time()-self.time1)

        self.shuffled_agents_name = self.shufle_agents()
        agent_positions = np.array([self.agents[name].position for name in self.shuffled_agents_name])
        agent_speeds = np.array([self.agents[name].speed for name in self.shuffled_agents_name])
        agent_done = np.array([self.agents[name].done_goals for name in self.shuffled_agents_name])
        # 判断是否在格子中心
        is_center = np.all(agent_positions % 1 == 0, axis=1)
        # 判断速度是否为0
        is_stationary = agent_speeds == 0
        # 综合掩码
        shuffle_mask = (is_center & is_stationary & (1-agent_done))
        timex2 = time.time()
        next_obs_dict = {f'{name}': OrderedDict(self._observe(self.agents[name].id_label, action_dict[name], shuffle_mask[idx])) for idx, name in enumerate(self.shuffled_agents_name)}
        
        self.truncated_dict            = {name: 1<0 for name, v in action_dict.items()}
        dones_dict                     = {f"{key}": True if self.finished else False for key, agent in self.agents.items()}
        self.truncated_dict["__all__"] = any(self.truncated_dict.values())
        self.truncated                 = self.truncated_dict["__all__"]
        dones_dict["__all__"]          = self.finished

        infos = {}
        for key, agent in self.agents.items():
            agent.action_history.append(action_dict[key])
            agent.pos_history.append(agent.position)
            assert action_dict.keys() == self.agents.keys(), f"Agent keys not equal to action_dict keys {action_dict.keys()}"
            infos[key] = {"position": agent.position,
                          #   "next_available_actions": agent.next_available_actions,
                          "prev_action": action_dict[key],
                        #   "collioion": action_statuss[key] < 0,
                        #   "reward": reward_dict[key],
                          "done": agent.done_goals, } # 重置done_goals
            agent.done_goals = 0
        infos["__common__"] = {"finished": self.finished,
                               "max_steps": self.max_steps,
                               "curr_steps": self.steps,
                            #    'mask':mask,
                               "numComplete": self.max_num_complete,
                               }
        if self.render_mode == "human":
            self.render()
            
        assert dones_dict["__all__"] == self.finished, "Agent Dones not equal to world done"

        if self.steps >= self.max_steps:
            infos["__common__"] = {"finished": self.finished,
                                   "max_steps": self.max_steps,
                                   "curr_steps": self.steps,
                                   "time_limit": True,
                                   "numComplete": self.max_num_complete}
            self.truncated_dict["__all__"] = True

        return next_obs_dict, reward_dict, dones_dict, self.truncated_dict, infos

    def _listNextValidActions(self, agent_id: int, prev_action: int) -> List[int]:
        """List the next valid actions for an agent.

        Args:
            agent_id (int): Agent ID
            prev_action (int): Previously executed action

        Returns:
            List[int]: List of available actions
        """
        available_actions = [0]  # staying still always allowed
        agent_pos = self.world.getPos(agent_id)
        ax, ay = agent_pos[0], agent_pos[1]
        n_moves = self.num_actions

        for action in range(1, n_moves):
            direction = self.world.getDir(action)
            dx, dy = direction[0], direction[1]
            # out of bounds
            if (ax+dx >= self.world.state.shape[0] or ax+dx < 0 or ay+dy >= self.world.state.shape[1] or ay+dy < 0):
                continue
            if (self.world.state[ax+dx, ay+dy] < 0):  # collide with static obstacle
                continue
            if (self.world.state[ax+dx, ay+dy] > 0):  # collide with robot
                continue
            if (ax+dx, ay+dy) in self.agents_further_view:
                if agent_id not in self.agents_further_view[(ax+dx, ay+dy)]:
                    self.agents[f'agent_f{agent_id}'].stop_flag = 1
                    continue
            # check for diagonal collisions
            if (n_moves == 9):
                if self.world.diagonalCollision(agent_id, (ax+dx, ay+dy)):
                    continue
            # otherwise we are ok to carry out the action
            
            # if self.world.state[ax+dx, ay+dy]>0:
            #     continue
            
            available_actions.append(action)
                
            
        # if self.opposite_actions[prev_action] in available_actions:
        #     available_actions.remove(self.opposite_actions[prev_action])
        if self.agents[f'agent_f{agent_id}'].done_goals:
            available_actions = [0]
        return available_actions


    def parse_path(self, path: List[List[Tuple[int, int]]], path_cfg: dict) -> List[List[List]]:
        """Parse the path generated by the M* algorithm.

        Args:
            path (List[List[Tuple[int, int]]]): Path generated by M* algorithm
            path_cfg (dict): Path configuration

        Returns:
            List[List[List]]: List of trajectories for each agent, each containing:
                - Observation information
                - Goal vector
                - Optimal actions
        """
        result = [[] for _ in range(self.num_agents)]
        
        for t in range(len(path[:-1])):
            move_queue = list(range(self.num_agents))  
            observations = [self._observe(i, self.agents[f'agent_f{i}'].action_history[-1], True ) for i in range(1, self.num_agents+1)]
            steps = 0
            while len(move_queue) > 0:
                steps += 1
                i = move_queue.pop(0)
                o = observations[i]
                poss, newPos = path[t], path[t+1]
                directions = [(newPos[i][0]-poss[i][0], newPos[i][1]-poss[i][1]) for i in range(self.num_agents)]
                a_s = [self.world.getAction(directions[i]) for i in range(self.num_agents)]
                action_dict = {f'agent_f{i+1}': a_s[i] for i in range(self.num_agents)}
                next_obs_dict, reward_dict, dones_dict, truncated_dict, infos = self.step4train(action_dict)
                if steps > self.num_agents**2:
                    # if we have a very confusing situation where lots of agents move
                    # in a circle (difficult to parse and also (mostly) impossible to learn)
                    return None
                if truncated_dict[f"agent_f{i+1}"]:
                    # the tie must be broken here
                    move_queue.append(i)
                    continue
                
                result[i].append([o['maps'], o['goal_vector'], a_s])

        return result
    
    def render(self) -> None:
        """Render the current state of the environment.

        Uses Pygame for visualization, displaying:
        - Map layout
        - Agent positions and orientations
        - Goal locations
        - Step count information
        - Grid lines
        """
        BLACK = (0, 0, 0)
        WHITE = (255, 255, 255)
        # GREY = (100, 100, 100)
        GRAY = (128, 128, 128)#或者 (169, 169, 169)
        GREEN = (50, 200, 0)
        # YELLOW = (200, 200, 0)
        PINK = (255, 182, 193)
        BLUE = (173, 216, 230)
        YELLOW =  (255, 255, 0)
        RED = (255, 0, 0)
        default_palette = sns.color_palette("hls", n_colors=self.num_agents)
        def color2256(color):
            return tuple([int(c*255) for c in color])
        
        mapp = self.world.state.copy()
        h, w = mapp.shape

        if self.render_mode == "human":
            # world
            if self.steps == 0:
                pygame.init()
                info = pygame.display.Info()
                # monitor_width = info.current_w - 200
                # monitor_height = info.current_h - 300
                # monitor_width, monitor_height = info.current_w, info.current_h
                monitor_width, monitor_height = 1920, 1080
                self.pixel_size = min(monitor_width // w , monitor_height // h)
                self.WINDOW_HEIGHT, self.WINDOW_WIDTH = h*self.pixel_size, w*self.pixel_size
                # self.WINDOW_WIDTH, self.WINDOW_HEIGHT = monitor_width, monitor_height
                # self.pixel_size = self.WINDOW_WIDTH // self.map_size
                # window_x = (monitor_width - WINDOW_WIDTH) // 15
                # window_y = (monitor_height - WINDOW_HEIGHT) // 15
                window_x = 1
                window_y = monitor_height // 4
                
                os.environ['SDL_VIDEO_WINDOW_POS'] = f"{window_x},{window_y}"

                self.screen = pygame.display.set_mode((self.WINDOW_WIDTH, self.WINDOW_HEIGHT))
                pygame.display.set_caption("Warehouse")
                self.screen.fill((0, 0, 0))
                
            WINDOW_WIDTH, WINDOW_HEIGHT = self.WINDOW_WIDTH, self.WINDOW_HEIGHT
            pixel_size = self.pixel_size
            for x in range(mapp.shape[0]):
                for y in range(mapp.shape[1]):
                    cell_value = mapp[x, y]
                    rect = pygame.Rect(y*pixel_size, x*pixel_size, pixel_size, pixel_size)
                    if cell_value == 0:
                        pygame.draw.rect(self.screen, WHITE, rect)
                    elif cell_value == -1:
                        pygame.draw.rect(self.screen, BLACK, rect)
                    else:#agent's pos
                        pygame.draw.rect(self.screen, WHITE, rect)
        
            radius = pixel_size // 2.5
            circle_center = (pixel_size // 2, pixel_size // 2)
            for key in self.agents.keys():
                goal_x, goal_y = self.agents[key].goal
                pygame.draw.rect(self.screen, color2256(default_palette[int(re.search(r'\d+', key).group())-1]), (goal_y*pixel_size, goal_x*pixel_size, pixel_size, pixel_size))

            for key, agent in self.agents.items():
                pos, goal, heading = agent.position, agent.goal, agent.heading
                pos_x, pos_y = pos
                goal_x, goal_y = goal
                
                agent_image = pygame.Surface((pixel_size, pixel_size), pygame.SRCALPHA)
                # if self.num_agents != int(re.search(r'\d+', key).group()): 
                pygame.draw.circle(agent_image, color2256(default_palette[int(re.search(r'\d+', key).group())-1]), circle_center, radius)
                pygame.draw.circle(agent_image, WHITE, circle_center, radius // 10)
                # else:
                #     pygame.draw.rect(self.screen, BLUE, (goal_y*pixel_size, goal_x*pixel_size, pixel_size, pixel_size))
                #     pygame.draw.circle(agent_image, BLUE, circle_center, radius)
                #     pygame.draw.circle(agent_image, WHITE, circle_center, radius // 10)
                
                font = pygame.font.Font(None, 20)
                text_surface = font.render(re.search(r'\d+', key).group(), True, BLACK)
                text_rect = text_surface.get_rect(center=(agent_image.get_width() // 2, agent_image.get_height() // 4))
                agent_image.blit(text_surface, text_rect)

                # agent_image.set_colorkey((0, 0, 0))
                h = heading  # 0， 1，2，3，4， 静止，右，下，左，上
                if h == 1:
                    pygame.draw.line(agent_image, BLACK, circle_center, (circle_center[0]+radius, circle_center[1]))
                elif h == 2:
                    pygame.draw.line(agent_image, BLACK, circle_center, (circle_center[0], circle_center[1]+radius))
                elif h == 3:
                    pygame.draw.line(agent_image, BLACK, circle_center, (circle_center[0]-radius, circle_center[1]))
                elif h == 4:
                    pygame.draw.line(agent_image, BLACK, circle_center, (circle_center[0], circle_center[1]-radius))
                
                self.screen.blit(agent_image, (pos_y*pixel_size, pos_x*pixel_size))
            
            
                if self.truncated_dict[key]:
                    explode_img_pth = os.path.join("expo.png")
                    explode_img = pygame.image.load(explode_img_pth).convert_alpha()
                    explode_img = pygame.transform.scale(explode_img, (pixel_size, pixel_size))

                    self.screen.blit(explode_img, (pos_y*pixel_size, pos_x*pixel_size))

            for x in range(0, WINDOW_WIDTH, int(pixel_size)):
                pygame.draw.line(self.screen, GRAY, (x, 0), (x, WINDOW_HEIGHT), 2)
            for y in range(0, WINDOW_HEIGHT, int(pixel_size)):
                pygame.draw.line(self.screen, GRAY, (0, y), (WINDOW_WIDTH, y), 2)

            step_font = pygame.font.Font(None, 28)
            step_text_surface = step_font.render(f"steps: {self.steps/10:.1f}", True, BLACK)
            step_text_rect = step_text_surface.get_rect(center=(self.screen.get_width() // 12, agent_image.get_height() // 8))
            self.screen.blit(step_text_surface, step_text_rect)

            pygame.display.flip()
            if not self.training:
                frame_filename = f"frame_{self.steps}.png"  # 使用步骤数作为文件名
                pygame.image.save(self.screen, self.config['SAVE']['video_path'].joinpath(frame_filename))  # 保存当前屏幕为图片
            # time.sleep(1)