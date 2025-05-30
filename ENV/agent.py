import numpy as np
import torch 
import gymnasium as gym
from typing import List, Optional, Tuple, Union
from collections import deque


"""The Agent class implements an intelligent agent that moves in a grid world.

This class provides basic properties and behaviors of the agent, including position control,
velocity management, observation acquisition, and other functionalities.

Attributes:
    world: The world environment where the agent exists
    id_label (int): Unique identifier for the agent
    name (str): Name of the agent
    start_pos (Tuple[int, int]): Starting position coordinates
    goal (Tuple[int, int]): Goal position coordinates
    position (Tuple[float, float]): Current position coordinates
    grid_pos (Tuple[int, int]): Current grid position
    config (dict): Configuration parameter dictionary
    action_history (deque): Action history record, stores up to 2 actions
    pos_history (deque): Position history record, stores up to 3 positions
    speed_history (List[float]): Speed history record
    spend_time (float): Time spent so far
    heading (int): Heading angle, same as action
    speed (float): Current speed
    max_speed (float): Maximum speed limit
    speed_mode (List): List of speed modes
    next_available_actions (List[int]): List of available actions for the next step
    num_occupy (float): Obstacle density within the field of view
    num_tasks (int): Number of tasks the current agent needs to complete
    last_obs: Last observation result
    path_length (float): Length of the path traveled so far
"""

class Agent():
    def __init__(self, 
                 world,
                 id_label: int,
                 name: str,
                 start_pos: Optional[Tuple[int, int]] = False,
                 last_pos: Optional[Tuple[int, int]] = False,
                 goal: Optional[Tuple[int, int]] = False,
                 position: Optional[Tuple[float, float]] = False,
                 heading: int = 0,
                 speed: float = 0,  # 0.1 grid / 0.1s, assume 1step = 1s , 0.1s = 0.1step
                 max_speed: float = 0.5,  # 0.5 grid / 0.1s, --> 5 grid / 1s
                 config: Optional[dict] = None):
        """Initialize an Agent instance.

        Args:
            world: The world environment where the agent exists
            id_label (int): Unique identifier for the agent
            name (str): Name of the agent
            start_pos (Tuple[int, int], optional): Starting position. Defaults to False.
            last_pos (Tuple[int, int], optional): Previous position. Defaults to False.
            goal (Tuple[int, int], optional): Goal position. Defaults to False.
            position (Tuple[float, float], optional): Current position. Defaults to False.
            heading (float, optional): Initial heading angle. Defaults to 0.
            speed (float, optional): Initial speed. Defaults to 0.
            max_speed (float, optional): Maximum speed. Defaults to 0.5.
            config (dict, optional): Configuration parameters. Defaults to None.
        """
        
        self.world = world
        self.id_label = id_label
        self.name = name
        self.start_pos = start_pos
        
        self.goal = goal
        self.position = position
        self.grid_pos = position
        self.config = config
        self.action_history = deque(maxlen=2)
        self.action_history.append(0)
        self.pos_history = deque(maxlen=3)
        self.speed_history = []
        self.spend_time = 0

        self.heading = heading
        self.speed = speed
        self.max_speed = max_speed
        self.speed_mode = []
        self.next_available_actions = []
        self.num_occupy = 0
        self.num_tasks = 0
        self.last_obs = None
        self.path_length = 0
        
    # def get_grid_position(self) -> Tuple[int, int]:
    #     """Get the current grid position of the agent.

    #     Returns:
    #         Tuple[int, int]: Returns grid coordinates (x, y)
    #     """
    #     grid_x = int(self.position[0])  # Floor division
    #     grid_y = int(self.position[1])  # Floor division
    #     return (grid_x, grid_y)

    # def move(self) -> None:
    #     """Update the agent's position based on current speed and direction.

    #     Note:
    #         - Uses direction_map to map actions to direction vectors
    #         - Position updates allow going out of bounds, boundary checks are done in other methods
    #     """
    #     # Direction mapping
    #     direction_map = {
    #         0: (0, 0),   # Stay
    #         1: (1, 0),   # Right
    #         2: (0, 1),   # Down
    #         3: (-1, 0),  # Left
    #         4: (0, -1)   # Up
    #     }

    #     # Get current direction
    #     dx, dy = direction_map[self.last_action]

    #     # Calculate new position
    #     new_x = self.position[0] + dx * self.speed
    #     new_y = self.position[1] + dy * self.speed

    #     # Update position
    #     self.position = (new_x, new_y)  # Allows going out of bounds


    # def stop(self) -> None:
    #     """Stop the agent and ensure its position is within valid boundaries.

    #     Note:
    #         - Will round the position to the nearest grid cell center
    #         - If position is out of bounds, will constrain it within boundaries
    #     """
    #     # Ensure stopping at grid center
    #     rounded_position = (round(self.position[0]), round(self.position[1]))

    #     # Check boundaries
    #     if 0 <= rounded_position[0] < self.world.state.shape[0] and 0 <= rounded_position[1] < self.world.state.shape[1]:
    #         self.position = rounded_position  # Update position to grid center
    #     else:
    #         # If out of bounds, set position to nearest boundary
    #         self.position = (
    #             max(0, min(rounded_position[0], self.world.state.shape[0] - 1)),
    #             max(0, min(rounded_position[1], self.world.state.shape[1] - 1))
    #         )

    def __str__(self):
        return "{} {}#{}: id_{}, stpos_{}, gl_{}, curpos_{}".format(
            self.__class__.__name__, self.name, id(self) % 1000, self.id_label, self.start_pos, self.goal, self.position
        )
    
    def __repr__(self):
        return self.__str__()

    # def get_observe(self) -> Tuple[dict, np.ndarray]:
    #     """Get the agent's observation information.

    #     Returns:
    #         Tuple[dict, np.ndarray]: Returns a tuple containing:
    #             - maps (dict): Dictionary containing various map information
    #                 - pos_map: Position map
    #                 - goal_map: Goal map
    #                 - goals_map: Other agents' goals map
    #                 - obs_map: Obstacle map
    #             - goal_vector (np.ndarray): Goal vector
    #     """
    #     x,y = self.position
    #     pos_map = np.zeros_like((self.obs_shape, self.obs_shape))
    #     goal_map = np.zeros_like((self.obs_shape, self.obs_shape))
    #     goals_map = np.zeros_like((self.obs_shape, self.obs_shape))
    #     obstacle_map = np.zeros_like((self.obs_shape, self.obs_shape))
        
    #     obs_shape = self.obs_shape
    #     top_left = (x-obs_shape//2, y-obs_shape//2)
