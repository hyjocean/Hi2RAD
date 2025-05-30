import numpy as np
import random
from collections import deque
import yaml
import os
import itertools


def generate_grid_world(size, prob):
    """生成随机网格世界，包含障碍物"""
    m, n = size
    world = np.full(size, '0', dtype='<U6')  # 初始化为全是'0'
    obstacles = (np.random.rand(m, n) < prob).astype(int)  # 生成障碍物
    world[obstacles == 1] = '-1'  # 将障碍物位置设置为'-1'
    return world

def is_valid_move(world, pos):
    """检查移动是否有效"""
    m, n = world.shape
    x, y = pos
    return 0 <= x < m and 0 <= y < n and world[x, y] =='0'

def bfs(world, start, goal):
    """使用广度优先搜索检查起始位置和目标位置之间的可达性"""
    queue = deque([start])
    visited = set()
    visited.add(start)

    while queue:
        current = queue.popleft()
        if current == goal:
            return True
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # 上下左右移动
            neighbor = (current[0] + dx, current[1] + dy)
            if is_valid_move(world, neighbor) and neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    return False

def place_agents(world, num_agents):
    """随机放置代理的起始位置和目标位置"""
    m, n = world.shape
    agents = []
    used_positions = set()
    
    while len(agents) < num_agents:
        start = (random.randint(0, m - 1), random.randint(0, n - 1))
        goal = (random.randint(0, m - 1), random.randint(0, n - 1))
        
        if (world[start] == '0' and world[goal] == '0' and bfs(world, start, goal) and start not in used_positions and goal not in used_positions):
            agents.append((start, goal))
            world[start] = f'a_{len(agents)}'
            world[goal] = f'g_{len(agents)}'
            
            used_positions.add(start)  # 将起始位置添加到已使用的位置集合
            used_positions.add(goal)    # 将目标位置添加到已使用的位置集合

    return agents

def main(size, prob, num_agents):
    map_m, map_n = size
    world = generate_grid_world(size, prob)
    agents = place_agents(world, num_agents)
    
    
    instance = {
    'map_size': str(size),
    'PROB': prob,
    'num_agents': num_agents,
    'agents': [str(agent[0]) for agent in agents],
    'goals': [str(agent[1]) for agent in agents],
    'world': str(world.tolist())
    }


    save_dict_to_yaml(instance, f'./CASE/{map_m}_{map_n}_{prob}_{num_agents}_N1.yml')

    print("生成的地图：")
    print(world)
    print("代理的起始和目标位置：", agents)


def save_dict_to_yaml(data, base_filename):
    filename = base_filename
    counter = 1

    while os.path.exists(filename):
        counter += 1
        filename = f"{base_filename.rsplit('_',1)[0]}_N{counter}.yml"  # 生成新的文件名
    
    with open(filename, 'w', encoding='utf-8') as file:
        yaml.dump(data, file, allow_unicode=True)


def load_yaml_to_dict(filename):
    """加载 YAML 文件并转换为字典"""
    with open(filename, 'r', encoding='utf-8') as file:
        data_dict = yaml.safe_load(file)  # 使用 safe_load 以确保安全性
    return data_dict

def is_valid_paras(size, prob, num_agents):
    # 在这里添加合法性检查的逻辑
    if size == 20 and num_agents > 32:
            return False
    elif size == 40 and num_agents > 128:
            return False
    elif size == 80 and num_agents > 512:
            return False

    return True 


########======== random map ============
# # 示例用法
# size = [20,40,80,160]
# prob = [0, 0.2]
# num_agents = [4,8,16,32,64,128,256,512,1024, 2048]
# casenum_per_case = 10

# for s, p, n in itertools.product(size, prob, num_agents):
#     if is_valid_paras(s, p, n):
#         for _ in range(casenum_per_case):
#             main((s,s), p, n)
# for num_ag in num_agents[4:-1]:
#     for _ in range(casenum_per_case):
#         main((320, 320), 0, num_ag)
# load_yaml_to_dict('./CASE/20_20_0_4_N1.yaml')



#### =========== generate warehouse ============
import random

def gen_warehouse_empty(size, interval, num_agents):
    m, n=size
    world=np.full(size, '0', dtype='<U6')
    parking_lots = []
    cnt = 1
    for i in range(3, m-3, interval):
        for j in range(3, n-3, interval):
            world[i, j] = f'p_{cnt}'
            parking_lots.append((i, j))
            cnt += 1
    
    pickup_lots = [(0, i) for i in range(0, n, 2)]
    dropoff_lots = [(m-1, i) for i in range(1, n, 2)]
    agents_pos = random.sample(parking_lots, num_agents)

    map_dict = {
        'map_size': str(size),
        'interval': interval,
        'num_agents': num_agents,
        'agents': [str(agent) for agent in agents_pos],
        'pickup_lots': [str(lot) for lot in pickup_lots],
        'dropoff_lots': [str(lot) for lot in dropoff_lots],
        'parking_lots':  [str(lot) for lot in parking_lots],
    }

    save_dict_to_yaml(map_dict, f'./CASE/warehouse/{m}_{n}_{interval}_{num_agents}_N1.yaml')
    


def is_valid_ware_paras(size, interval, num_agents):
    m, n=size
    avialable_park = ((m - 6) // interval) * ((n - 6) // interval)
    if avialable_park < num_agents:
        return False
    return True


ware_size = [(16, 214)]
# interval = [2,3,4]
interval = [2]
num_agents = [100, 200]

# for s, i, n in itertools.product(ware_size, interval, num_agents):
    # if is_valid_ware_paras(s, i, n):
    #     gen_warehouse_empty(s, i, n)

s = (16,214)
i = 2
n = 100
if is_valid_ware_paras(s, i, n):
    gen_warehouse_empty(s, i, n)
##### ======== generate domain-A map ==========

# def gen_domainA_empty(size, num_agents, w,h):
#     # agents_num固定为100
#     m, n=size
#     parking_lots = [(m-1, i) for i in range(1, n, 2)]

#     pickup_lots = []
#     for i in range(3, m-3, 4):
#         for j in range(4, n-4, 7):
#             for row in range(i, i+h):
#                 for col in range(j, j+w):
#                     pickup_lots.append((row, col))

#     dropoff_lots = [(0, i) for i in range(0, n, 2)]
#     agents = random.sample(parking_lots, num_agents)

#     map_dict = {
#         'map_size': str(size),
#         'num_agents': num_agents,
#         'agents': [str(lot) for lot in agents],
#         'pickup_lots': [str(lot) for lot in pickup_lots],
#         'dropoff_lots': [str(lot) for lot in dropoff_lots],
#         'parking_lots':  [str(lot) for lot in parking_lots],
#     }

#     save_dict_to_yaml(map_dict, f'./CASE/domainA/{m}_{n}_N1.yaml')

# h,w = 2,5
# size = [(16, 216), (32, 332), (48, 648), (64, 864)]
# num_agents = [100,200,300]
# # for s, n in itertools.product(size, num_agents):
# #     # gen_domainA_empty(s, n, w, h)
# #     gen_domainA_empty((48, 648), n, w, h)
# # for n in num_agents:
# #     gen_domainA_empty((32, 332), n, w, h)

# gen_domainA_empty((32, 432), 200, w, h)