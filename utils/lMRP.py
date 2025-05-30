import numpy as np
import pandas as pd 
import yaml
import os
import subprocess
from pathlib import Path


def write_file(world_state: np.ndarray, agents_pos: list, agents_goal: list, agents_name: list, path_dict: dict):
    """将多智能体路径规划问题写入YAML配置文件。

    将世界状态、智能体位置、目标位置等信息写入YAML文件，用于后续的路径规划。

    Args:
        world_state (np.ndarray): 世界状态矩阵，-1表示障碍物
        agents_pos (list): 智能体初始位置列表
        agents_goal (list): 智能体目标位置列表
        agents_name (list): 智能体名称列表
        path_dict (dict): 路径配置字典，包含：
            - ref_path_file: 参考路径文件目录
            - path_id: 路径ID
    """
    file_name = Path(path_dict['ref_path_file']).joinpath(f"{path_dict['path_id']}.yaml")
    map_size = world_state.shape
    obstacles = np.transpose(np.where(world_state == -1))
    with open(file_name, 'w') as file:
        file.write(f"agents:\n")
        for pos, goal, name in zip(agents_pos, agents_goal, agents_name):
            file.write(f"-   goal: {str(list(goal))}\n")
            file.write(f"    name: agent_{name}\n")
            file.write(f"    start: {str(list(pos))}\n")
            
        file.write(f"map:\n")
        file.write(f"    dimensions: {str(list(map_size))}\n")
        file.write(f"    obstacles: \n")
        if obstacles is not None:
            for obstacle in obstacles:
                file.write(f"    - {str(list(obstacle))}  \n")

        file.close()

def imrp_pathfinding(path_dict: dict) -> Path:
    """使用CBS（Conflict-Based Search）算法进行多智能体路径规划。

    调用外部CBS可执行文件进行路径规划，处理输入YAML文件并生成输出结果。

    Args:
        path_dict (dict): 路径配置字典，包含：
            - ref_path_file: 参考路径文件目录
            - path_id: 路径ID
            - cbs_file: CBS可执行文件路径

    Returns:
        Path: 输出结果文件的路径
    """
    in_f = Path(path_dict['ref_path_file']).joinpath(f"{path_dict['path_id']}.yaml")
    out_f = Path(path_dict['ref_path_file']).joinpath(f"{path_dict['path_id']}_out.yaml")
    command = [path_dict['cbs_file'],
            "-i", in_f,
            "-o", out_f]
    
    res = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return out_f

def get_res(res_file: Path) -> dict:
    """读取CBS算法的路径规划结果。

    从YAML文件中读取路径规划的结果，包含每个智能体的路径和统计信息。

    Args:
        res_file (Path): 结果文件路径

    Returns:
        dict: 包含路径规划结果的字典，包括：
            - statistics: 统计信息
            - schedule: 每个智能体的路径计划
    """
    with open(res_file, 'r') as file:
        res = yaml.load(file, Loader=yaml.FullLoader)
    return res

def lmrp_find_path(world_state: np.ndarray, agents_pos: list, agents_goal: list, agents_name: list, path_dict: dict) -> list:
    """执行完整的多智能体路径规划流程。

    整合了写入配置、执行规划和结果处理的完整流程。

    Args:
        world_state (np.ndarray): 世界状态矩阵
        agents_pos (list): 智能体初始位置列表
        agents_goal (list): 智能体目标位置列表
        agents_name (list): 智能体名称列表
        path_dict (dict): 路径配置字典

    Returns:
        list: 时间步列表，每个时间步包含所有智能体在该时刻的位置
    """
    write_file(world_state, agents_pos, agents_goal, agents_name, path_dict)
    out_f = imrp_pathfinding(path_dict)
    res = get_res(out_f)
    max_span = res['statistics']['makespan']
    path = [[] for _ in range(max_span+1)]
    for keys in res['schedule']:
        single_agent = res['schedule'][keys]
        for i in range(max_span+1):
            path[i].append((single_agent[i]['x'],single_agent[i]['y']) if i < len(single_agent) else (single_agent[-1]['x'],single_agent[-1]['y']))
    return path

