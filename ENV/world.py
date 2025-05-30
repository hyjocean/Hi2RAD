import sys
import random
import numpy as np
from typing import List, Tuple, Dict, TYPE_CHECKING, Optional
from ENV.agent import Agent
from ENV.schedule import select_optimal_task_vectorized, generate_tasks
def setWorld4train(config, world0=None, goals0=None,blank_world=False):
    #blank_world is a flag indicating that the world given has no agent or goal positions 
    PROB = config['PROB']
    SIZE = config['SIZE']
    DIAGONAL_MOVEMENT = config['DIAGONAL_MOVEMENT']
    num_agents = config['num_agents']
    def getConnectedRegion(world,regions_dict,x,y):
        sys.setrecursionlimit(1000000)
        '''returns a list of tuples of connected squares to the given tile
        this is memoized with a dict'''
        if (x,y) in regions_dict:
            return regions_dict[(x,y)]
        visited=set()
        sx,sy=world.shape[0],world.shape[1]
        work_list=[(x,y)]
        while len(work_list)>0:
            (i,j)=work_list.pop()
            if(i<0 or i>=sx or j<0 or j>=sy):#out of bounds, return
                continue
            if(world[i,j]==-1):
                continue#crashes
            if world[i,j]>0:
                regions_dict[(i,j)]=visited
            if (i,j) in visited:continue
            visited.add((i,j))
            work_list.append((i+1,j))
            work_list.append((i,j+1))
            work_list.append((i-1,j))
            work_list.append((i,j-1))
        regions_dict[(x,y)]=visited
        return visited
    #defines the State object, which includes initializing goals and agents
    #sets the world to world0 and goals, or if they are None randomizes world
    if not (world0 is None):
        if goals0 is None and not blank_world:
            raise Exception("you gave a world with no goals!")
        if blank_world:
            #RANDOMIZE THE POSITIONS OF AGENTS
            agent_counter = 1
            agent_locations=[]
            while agent_counter<=num_agents:
                x,y       = np.random.randint(0,world0.shape[0]),np.random.randint(0,world0.shape[1])
                if(world0[x,y] == 0):
                    world0[x,y]=agent_counter
                    agent_locations.append((x,y))
                    agent_counter += 1   
            #RANDOMIZE THE GOALS OF AGENTS
            goals0 = np.zeros(world0.shape).astype(int)
            goal_counter = 1
            agent_regions=dict()  
            while goal_counter<=num_agents:
                agent_pos=agent_locations[goal_counter-1]
                valid_tiles=getConnectedRegion(world0,agent_regions,agent_pos[0],agent_pos[1])#crashes
                x,y  = random.choice(list(valid_tiles))
                if(goals0[x,y]==0 and world0[x,y]!=-1):
                    goals0[x,y]    = goal_counter
                    goal_counter += 1
            initial_world = world0.copy()
            initial_goals = goals0.copy()
            world = State(initial_world,initial_goals,DIAGONAL_MOVEMENT,num_agents)
            return
        initial_world = world0
        initial_goals = goals0
        world = State(world0,goals0,DIAGONAL_MOVEMENT,num_agents)
        return world
    #otherwise we have to randomize the world
    #RANDOMIZE THE STATIC OBSTACLES
    prob=np.random.triangular(PROB[0],.33*PROB[0]+.66*PROB[1],PROB[1])
    size=SIZE
    world     = -(np.random.rand(int(size),int(size))<prob).astype(int)
    #RANDOMIZE THE POSITIONS OF AGENTS
    agent_counter = 1
    agent_locations=[]
    while agent_counter<=num_agents:
        x,y       = np.random.randint(0,world.shape[0]),np.random.randint(0,world.shape[1])
        if(world[x,y] == 0):
            world[x,y]=agent_counter
            agent_locations.append((x,y))
            agent_counter += 1        
    
    #RANDOMIZE THE GOALS OF AGENTS
    goals = np.zeros(world.shape,dtype=object)
    goal_counter = 1
    agent_regions=dict()     
    while goal_counter<=num_agents:
        agent_pos=agent_locations[goal_counter-1]
        valid_tiles=getConnectedRegion(world,agent_regions,agent_pos[0],agent_pos[1])
        x,y  = random.choice(list(valid_tiles))
        if(goals[x,y]==0 and world[x,y]!=-1):
            goals[x,y]    = [goal_counter]
            goal_counter += 1
    initial_world = world
    initial_goals = goals
    world = State(world, goals, DIAGONAL_MOVEMENT,num_agents=num_agents)
    return world

# ========    for warehouse   ================================
def setWorld(config, world0=None, goals0=None, blank_world=False):
    """Create and initialize the warehouse environment.

    Creates a new warehouse environment based on configuration parameters or initializes it from an existing world state.

    Args:
        config (dict): Environment configuration dictionary containing:
            - PROB: Obstacle generation probability
            - SIZE: Map size
            - map_shape: Map dimensions (m, n)
            - DIAGONAL_MOVEMENT: Whether diagonal movement is allowed
            - num_agents: Number of agents
            - pickup_lots: List of pickup point locations
            - dropoff_lots: List of dropoff point locations
            - parking_lots: List of parking spot locations
        world0 (np.ndarray, optional): Predefined world state matrix. Defaults to None.
        goals0 (np.ndarray, optional): Predefined goal state matrix. Defaults to None.
        blank_world (bool, optional): Whether to create an empty world. Defaults to False.

    Returns:
        State: Initialized warehouse environment state object
    """
    PROB              = config['PROB']
    SIZE              = config['SIZE']
    map_shape         = config['map_shape']
    DIAGONAL_MOVEMENT = config['DIAGONAL_MOVEMENT']
    num_agents        = config['num_agents']    
    if world0 is not None:
        world = world0.copy()
        goals = goals0.copy()
        return State(world, goals, DIAGONAL_MOVEMENT,num_agents=num_agents, config=config)
    
    pickup_lots       = config['pickup_lots'].copy()
    dropoff_lots      = config['dropoff_lots'].copy()
    parking_lots      = config['parking_lots'].copy()
    
    m, n = map_shape
    prob = 0
    world = -(np.random.rand(int(m),int(n))<prob).astype(int)
    agent_counter = num_agents
    agent_locations = config.get('agents_locs', [])
    
    assert len(parking_lots) >= num_agents, "停车位数量不足以容纳所有agent"
    
    if agent_locations == []:
        while agent_counter > 0:
            parking_spot_idx = np.random.randint(0, len(parking_lots))
            x, y = parking_lots.pop(parking_spot_idx)

            if world[x, y] == 0:
                world[x, y] = agent_counter
                agent_locations.append((x, y))
                agent_counter -= 1
    else:
        while agent_counter > 0:
            x, y = eval(agent_locations[agent_counter-1])
            if world[x, y] == 0:
                world[x, y] = agent_counter
                agent_counter -= 1
    
    goals_world = np.zeros(world.shape, dtype=object)
    goals_counter = num_agents
    if num_agents >= 500:
        defalut_prob = 0.5
    else:
        defalut_prob = 1.

    while goals_counter > 0:
        if np.random.rand() < defalut_prob:
            goal_spot_idx = np.random.randint(0, len(pickup_lots)) 
            x, y = pickup_lots[goal_spot_idx] 
        else:
            goal_spot_idx = np.random.randint(0, len(dropoff_lots))
            x, y = dropoff_lots[goal_spot_idx]

        if world[x,y]!=-1 :
            if goals_world[x, y] == 0:
                goals_world[x, y] = [goals_counter]
            elif isinstance(goals_world[x, y], list):
                goals_world[x, y].append(goals_counter)

            goals_counter -= 1

    initial_world = world
    initial_goals = goals_world
    world = State(initial_world, initial_goals, DIAGONAL_MOVEMENT,num_agents=num_agents, config=config)

    return world


class State(object):
    """Warehouse environment state class.

    Implemented using two 2D numpy arrays:
    1. state array:
        - Static obstacles: -1
        - Empty positions: 0
        - Agents: Positive integers (agent_id)
    2. goals array:
        - Agent goals: Positive integers (agent_id)

    Attributes:
        ACTION_COST (float): Cost of movement actions
        IDLE_COST (float): Cost of staying still
        GOAL_REWARD (float): Reward for reaching goal
        COLLISION_REWARD (float): Penalty for collisions
        FINISH_REWARD (float): Reward for completing task
        BLOCKING_COST (float): Penalty for blocking other agents
        opposite_actions (dict): Mapping of opposite actions
        JOINT (bool): Whether to jointly estimate rewards for nearby agents
        dirDict (dict): Mapping from actions to direction vectors
        actionDict (dict): Mapping from direction vectors to actions
    """
    ACTION_COST, IDLE_COST, GOAL_REWARD, COLLISION_REWARD,FINISH_REWARD,BLOCKING_COST = -0.3, -.5, 0.0, -2.,20.,-1.
    opposite_actions = {0: -1, 1: 3, 2: 4, 3: 1, 4: 2, 5: 7, 6: 8, 7: 5, 8: 6}
    JOINT = False # True for joint estimation of rewards for closeby agents
    dirDict = {0:(0,0),1:(0,1),2:(1,0),3:(0,-1),4:(-1,0),5:(1,1),6:(1,-1),7:(-1,-1),8:(-1,1)}
    actionDict={v:k for k,v in dirDict.items()}

    def __init__(self, world0, goals, diagonal, num_agents=1, config=None):
        """Initialize warehouse environment state.

        Args:
            world0 (np.ndarray): Initial world state matrix
            goals (np.ndarray): Goal state matrix
            diagonal (bool): Whether diagonal movement is allowed
            num_agents (int, optional): Number of agents. Defaults to 1.
            config (dict, optional): Environment configuration. Defaults to None.
        """
        assert(len(world0.shape) == 2 and world0.shape==goals.shape)
        self.config = config
        self.state                    = world0.copy()
        self.goals                    = goals.copy()
        self.num_agents               = num_agents
        self.agents = self.scanForAgents()
        self.diagonal=diagonal
        assert(len(self.agents) == num_agents)

    def _gen_task(self, agent: Agent) -> List[Tuple[int, int]]:
        """Generate task sequence for an agent.

        Generates a series of pickup and delivery tasks based on the agent's initial position and goal location.

        Args:
            agent (Agent): Agent to generate tasks for

        Returns:
            List[Tuple[int, int]]: Sequence of task locations, each element being (x, y) coordinates
        """
        dropoff_lots = self.config['dropoff_lots'].copy()
        pickup_lots = self.config['pickup_lots'].copy()

        task_list = []
        task_list.append(tuple(agent.position))# 将agent的最后的停止位置添加到任务列表中
        
        if agent.goal[0] == 0:
            task_list.append(tuple(dropoff_lots[np.random.randint(0, len(dropoff_lots))]))
            for _ in range(agent.num_tasks):
                task_list.append(tuple(pickup_lots[np.random.randint(0, len(pickup_lots))]))
                task_list.append(tuple(dropoff_lots[np.random.randint(0, len(dropoff_lots))]))
                # if np.random.rand() < 0.3:
                #     task_list.append(tuple(agent.position))
            task_list.append(tuple(agent.goal)) # 将agent的第一个goal添加到任务列表中
        else:
            task_list.append(tuple(pickup_lots[np.random.randint(0, len(pickup_lots))]))
            for _ in range(agent.num_tasks):
                task_list.append(tuple(dropoff_lots[np.random.randint(0, len(dropoff_lots))]))
                task_list.append(tuple(pickup_lots[np.random.randint(0, len(pickup_lots))]))
                if np.random.rand() < 0.3:
                    task_list.append(tuple(agent.position))
            task_list.append(tuple(agent.goal))
            # task_list.append(tuple(agent.goal)) # 将agent的第一个goal添加到任务列表中
            
        # if np.random.rand() < 0.5:
        #     for _ in range(random.randint(50, 100)):
        #         task_list.append(tuple(agent.position))

        return task_list
        

    def scanForAgents(self) -> Dict[str, Agent]:
        """扫描并初始化所有智能体。

        扫描世界状态矩阵，找到所有智能体的位置和目标，并初始化它们的属性。

        Returns:
            Dict[str, Agent]: 智能体字典，键为智能体名称，值为Agent对象
        """
        agents = [Agent(world=self.state, id_label=i+1, name=f'agent_f{i+1}') for i in range(self.num_agents)]
        expand_state = np.zeros((self.state.shape[0]+10, self.state.shape[1]+10)) - 1
        expand_state[5:-5,5:-5] = self.state
        map_shape = self.state.shape

        for i in range(self.state.shape[0]):
            for j in range(self.state.shape[1]):
                if(self.state[i,j]>0):
                    agent_index = self.state[i,j]-1
                    agents[int(agent_index)].position = np.asarray((i,j))
                    agents[int(agent_index)].grid_pos = np.asarray((i,j))
                    agents[int(agent_index)].start_pos = np.asarray((i,j))
                    agents[int(agent_index)].last_pos = np.asarray((i,j))
                    agents[int(agent_index)].pos_history.append(agents[int(agent_index)].position)
                    agents[int(agent_index)].num_occupy = np.count_nonzero(expand_state[i:i+11,j:j+11] == -1) + np.count_nonzero(expand_state[i:i+11,j:j+11] > 0)
                    
                if (self.goals[i,j]!=0):
                    goals_agents = self.goals[i,j]
                    for agent_ind in goals_agents:
                        agent_index = agent_ind - 1 
                        agents[agent_index].goal = np.array(tuple([i,j]))
                        agents[agent_index].goal_list = []
                        agents[agent_index].num_tasks = random.randint(1, 5)
                        
                        # agents[agent_index].num_tasks = int(500 / self.num_agents)
                        agents[agent_index].done_goals = 0

        for agent in agents:
            if map_shape[0] != map_shape[1]:
            #     agent.goal_list = self._gen_task(agent)
            # elif use_schedule:
                self.tasks = generate_tasks(pickup_lots=self.config['pickup_lots'].copy(), 
                                       dropoff_lots=self.config['dropoff_lots'].copy(), 
                                       num_tasks=200)
                selected_task, new_tasks = select_optimal_task_vectorized(tasks=self.tasks, 
                                                                        agent_current_position=agent.position, 
                                                                        agent_current_goal=agent.goal)
                agent.goal_list = [selected_task['dropoff_position'], selected_task['pickup_position']]
                self.goals[tuple(agent.goal)].remove(agent.id_label)
                if self.goals[tuple(agent.goal)] == []:
                    self.goals[tuple(agent.goal)] = 0
                agent.goal = np.array(agent.goal_list.pop())
                if self.goals[tuple(agent.goal)] == 0:
                    self.goals[tuple(agent.goal)] = [agent.id_label]
                else:
                    self.goals[tuple(agent.goal)].append(agent.id_label)
                self.tasks = new_tasks
            else:
                agent.goal_list = []

            
        assert np.all([isinstance(agent.position, np.ndarray) and isinstance(agent.goal, np.ndarray) and isinstance(agent.last_pos, np.ndarray) for agent in agents])
        agents = {f"agent_f{i+1}": agent for i, agent in enumerate(agents)}
        return agents

    def getPos(self, agent_id: int) -> np.ndarray:
        """Get current grid position of specified agent.

        Args:
            agent_id (int): Agent ID

        Returns:
            np.ndarray: Agent's grid coordinates [x, y]
        """
        return self.agents[f"agent_f{int(agent_id)}"].grid_pos

    def getPastPos(self, agent_id: int) -> np.ndarray:
        """Get previous position of specified agent.

        Args:
            agent_id (int): Agent ID

        Returns:
            np.ndarray: Agent's previous position coordinates [x, y]
        """
        return self.agents[f"agent_f{int(agent_id)}"].last_pos

    def getGoal(self, agent_id: int) -> np.ndarray:
        """Get goal position of specified agent.

        Args:
            agent_id (int): Agent ID

        Returns:
            np.ndarray: Agent's goal position coordinates [x, y]
        """
        return self.agents[f"agent_f{int(agent_id)}"].goal
    
    def diagonalCollision(self, agent_id: int, newPos: Tuple[int, int]) -> bool:
        """检查智能体的对角线移动是否会导致碰撞。

        检查智能体移动到新位置时是否会与其他智能体发生对角线碰撞。

        Args:
            agent_id (int): 要检查的智能体ID
            newPos (Tuple[int, int]): 智能体要移动到的新位置

        Returns:
            bool: 如果会发生对角线碰撞返回True，否则返回False
        """
#        def eq(f1,f2):return abs(f1-f2)<0.001
        def collide(a1,a2,b1,b2):
            '''
            a1,a2 are coords for agent 1, b1,b2 coords for agent 2, returns true if these collide diagonally
            '''
            return np.isclose( (a1[0]+a2[0]) /2. , (b1[0]+b2[0])/2. ) and np.isclose( (a1[1]+a2[1])/2. , (b1[1]+b2[1])/2. )
        assert(len(newPos) == 2)
        #up until now we haven't moved the agent, so getPos returns the "old" location
        lastPos = self.getPos(agent_id)
        for agent in range(1,self.num_agents+1):
            if agent == agent_id: continue
            aPast = self.getPastPos(agent)
            aPres = self.getPos(agent)
            if collide(aPast,aPres,lastPos,newPos): return True
        return False

    #try to move agent and return the status
    def moveAgent(self, direction: Tuple[int, int], agent_id: int) -> int:
        """Attempt to move an agent and return the movement status.

        Args:
            direction (Tuple[int, int]): Movement direction vector (dx, dy)
            agent_id (int): ID of the agent to move

        Returns:
            int: Movement status code:
                2: Action executed and left goal
                1: Action executed and reached/stayed at goal
                0: Action executed
                -1: Out of bounds
                -2: Collision with wall
                -3: Collision with other agent
        """
        ax=self.agents[f'agent_f{agent_id}'].grid_pos[0]
        ay=self.agents[f'agent_f{agent_id}'].grid_pos[1]

        # Not moving is always allowed
        if(direction==(0,0)):
            self.agents[f'agent_f{agent_id}'].last_pos = self.agents[f'agent_f{agent_id}'].grid_pos
            return 1 if (isinstance(self.goals[ax,ay], list) and (agent_id in self.goals[ax,ay])) else 0

        # Otherwise, let's look at the validity of the move
        dx,dy = direction[0], direction[1]
        if(ax+dx>=self.state.shape[0] or ax+dx<0 or ay+dy>=self.state.shape[1] or ay+dy<0):#out of bounds
            return -1
        if(self.state[ax+dx,ay+dy]<0):#collide with static obstacle
            return -2
        if(self.state[ax+dx,ay+dy]>0):#collide with robot
            return -3
        # check for diagonal collisions
        if(self.diagonal):
            if self.diagonalCollision(agent_id,(ax+dx,ay+dy)):
                return -3
        # No collision: we can carry out the action
        self.state[ax,ay] = 0
        self.state[ax+dx,ay+dy] = agent_id
        self.agents[f'agent_f{agent_id}'].last_pos = self.agents[f'agent_f{agent_id}'].grid_pos
        self.agents[f'agent_f{agent_id}'].grid_pos = np.array((ax+dx,ay+dy))
        
        # if (ax+dx+dx>=self.state.shape[0] or ax+dx+dx<0 or ay+dy+dy>=self.state.shape[1] or ay+dy+dy<0): #agent 前方有障碍物
        #     self.agents[f'agent_f{agent_id}'].speed = 0
        # elif self.state[ax+dx+dx,ay+dy+dy] == 0: 
        #     self.agents[f'agent_f{agent_id}'].speed = 1
        # elif self.state[ax+dx+dx,ay+dy+dy] != 0:
        #     self.agents[f'agent_f{agent_id}'].speed = 0

            
        if (self.goals[ax+dx,ay+dy] != 0)  and (agent_id in self.goals[ax+dx,ay+dy]):
            return 1
        elif (self.goals[ax+dx,ay+dy] == 0 or agent_id not in self.goals[ax+dx, ay+dy]) and (self.goals[ax,ay]!= 0  and agent_id in self.goals[ax,ay]):
            return 2
        else:
            return 0

    # try to execture action and return whether action was executed or not and why
    #returns:
    #     2: action executed and left goal
    #     1: action executed and reached goal (or stayed on)
    #     0: action executed
    #    -1: out of bounds
    #    -2: collision with wall
    #    -3: collision with robot
    def act(self, action: int, agent_id: int) -> int:
        """Execute an action for the agent.

        Args:
            action (int): Action code:
                0: Stay still
                1: right 
                2: down
                3: left
                4: up
            agent_id (int): ID of the agent to execute the action

        Returns:
            int: Action execution status code, same as moveAgent return values
        """
        # 0     1  2  3  4 
        # still N  E  S  W
        # agent_id: 1,2, ..., num_agents (no 0)
        direction = self.getDir(action)
        moved = self.moveAgent(direction, agent_id)
        return moved

    def getDir(self, action: int) -> Tuple[int, int]:
        """Get direction vector for the given action.

        Args:
            action (int): Action code

        Returns:
            Tuple[int, int]: Direction vector (dx, dy)
        """
        return self.dirDict[int(action)]
    
    def getAction(self, direction: Tuple[int, int]) -> int:
        """Get action code for the given direction vector.

        Args:
            direction (Tuple[int, int]): Direction vector (dx, dy)

        Returns:
            int: Action code
        """
        return self.actionDict[direction]

    # Compare with a plan to determine job completion
    def done(self) -> int:
        """Check task completion status.

        Checks if all agents have reached their goal positions and assigns new tasks to agents who have completed their current tasks.

        Returns:
            int: Number of agents that have completed their tasks
        """
        numComplete = 0
        for i in range(1,len(self.agents)+1):
            agent_pos = tuple(self.agents[f"agent_f{i}"].position)
            agent_goal = tuple(self.agents[f"agent_f{i}"].goal)
            if agent_pos == agent_goal:
                self.agents[f"agent_f{i}"].done_goals = 1
                if self.state.shape[0]!=self.state.shape[1]:
                    if len(self.agents[f"agent_f{i}"].goal_list) <= 1:
                        agent = self.agents[f"agent_f{i}"]
                        if self.tasks != []:
                            selected_task, new_tasks = select_optimal_task_vectorized(tasks=self.tasks, 
                                                                                agent_current_position=agent.position, 
                                                                                agent_current_goal=agent.goal)
                            agent.goal_list = [selected_task['dropoff_position'], selected_task['pickup_position']] + agent.goal_list
                            self.tasks = new_tasks
                        else:
                            # 检查是否已经添加过start_pos
                            if not hasattr(agent, 'start_pos_added'):
                                agent.goal_list = [agent.start_pos] + agent.goal_list
                                agent.start_pos_added = True

                if self.agents[f"agent_f{i}"].goal_list == []:
                    numComplete += 1
                else:
                    self.goals[agent_goal].remove(i)
                    if self.goals[agent_goal] == []:
                        self.goals[agent_goal] = 0

                    self.agents[f"agent_f{i}"].goal = np.array(self.agents[f"agent_f{i}"].goal_list.pop())
                    new_goal = self.agents[f"agent_f{i}"].goal
                    if isinstance(self.goals[tuple(new_goal)], list):
                        self.goals[tuple(new_goal)].append(i)
                    else:
                        self.goals[tuple(new_goal)] = [i]

                    self.agents[f"agent_f{i}"].heading = 0
                    self.agents[f"agent_f{i}"].done_goals = 0
        return numComplete #, numComplete/float(len(self.agents))

    # def done(self):
    #     numComplete = 0
    #     for i in range(1,len(self.agents)+1):
            
    #         agent_pos = self.agents[f"agent_f{i}"].position
    #         if self.goals[agent_pos[0],agent_pos[1]] == i:
    #             numComplete += 1
    #     return numComplete==len(self.agents) #, numComplete/float(len(self.agents))