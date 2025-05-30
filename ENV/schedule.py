import random
import math
import numpy as np

def generate_tasks(pickup_lots, dropoff_lots, num_tasks):
    """
    从给定的pickup_lots和dropoff_lots中随机生成指定数量的任务
    """
    tasks = []
    for i in range(1, num_tasks + 1):
        pickup_position = random.choice(pickup_lots)
        dropoff_position = random.choice(dropoff_lots)
        tasks.append({
            "task_id": i,
            "pickup_position": pickup_position,
            "dropoff_position": dropoff_position
        })
    return tasks

def select_optimal_task_vectorized(tasks, agent_current_position, agent_current_goal):
    # 将agent位置和目标转换为numpy数组
    agent_pos = np.array(agent_current_position)
    agent_goal = np.array(agent_current_goal)
    
    # 计算agent当前位置到当前目标的距离
    agent_to_goal_distance = np.linalg.norm(agent_pos - agent_goal)
    
    # 提取所有任务的pickup位置并转换为numpy数组
    pickup_positions = np.array([task["pickup_position"] for task in tasks])
    
    # 向量化计算所有pickup位置到agent目标的距离
    pickup_to_goal_distances = np.linalg.norm(pickup_positions - agent_goal, axis=1)
    
    # 计算总距离和
    total_distances = pickup_to_goal_distances + agent_to_goal_distance
    
    # 找出最小距离对应的索引
    min_index = np.argmin(total_distances)
    
    # 获取选中的任务
    selected_task = tasks[min_index]
    
    # 更新任务列表
    updated_tasks = tasks.copy()
    updated_tasks.pop(min_index)
    
    return selected_task, updated_tasks



def main():
    # 示例输入
    pickup_lots = [(0, 0), (1, 1), (2, 2)]  
    dropoff_lots = [(3, 3), (4, 4), (5, 5)]  
    num_tasks = 3  
    
    agents = [  
        {"agent_id": "A1", "current_position": (0, 1), "goal_list": [(1, 1), (2, 2)]},  
        {"agent_id": "A2", "current_position": (1, 0), "goal_list": [(3, 3)]},  
        {"agent_id": "A3", "current_position": (2, 2), "goal_list": []},  
        {"agent_id": "A4", "current_position": (3, 3), "goal_list": [(4, 4)]}  
    ]
    
    # 生成任务
    tasks = generate_tasks(pickup_lots, dropoff_lots, num_tasks)
    
    # 输出生成的任务
    print("Generated Tasks:", tasks)
    print()
    
    # 分配任务给agents并更新agent的goal_list
    _, assignments, updated_agents = select_optimal_task_vectorized(tasks, agents)
    
    # 输出分配结果
    print("Task Assignments:")
    for task_id, agent_id in assignments:
        print(f"{task_id} -> {agent_id}")

    print("\nUpdated Agent Goal Lists:")
    for agent in updated_agents:
        print(f"{agent['agent_id']}: {agent['goal_list']}")

if __name__ == "__main__":
    # 设置随机种子以便结果可复现（实际使用时可以删除此行）
    random.seed(42)
    main()