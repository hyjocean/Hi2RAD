## Hi2RL
all commands are run under the unzip flile RLagents_v17-doc

### Step0: install related libs
```
$ pip install -r requirements.txt
```

### Step1: build libMultiRobotPlanning for imitation
```
$ cd libMultiRobotPlanning
$ mkdir build
$ cd build
$ cmake ..
$ make
```

### Step2: training model
```
$ python train.py --gpu_id=7 --map_size=-1 --PROB=0.3 --num_agents=1 --wandb_log
```
--gpu_id: Specify GPU
--map_size: Specify map size, -1 means random map size from 10 to 100, use for training mode to adapt on different map_size.
--PROB: the obstacles probability
--num_agents: Specify number of agents
--wandb_log: use wandb to log training process

the model saved in params/
### Step3: Run event_prediction
Run event_prediction
```
$ python event_pre/event.py
```

### Step4: Run warehouse demo
Run warehouse demo
```
$ python main.py --map_demo 'warehouse' --render_mode 'rgb_array'
```

--map_demo: 'warehouse' or 'random_40' or 'random_80' or 'random_160'
    'warehouse' is a warehouse map with 16 x 214 size and 100 agvs,
    'random_40' is a random map with 40 x 40 size and 128 agents, 
    'random_80' is a random map with 80 x 80 size and 512 agents, 
    'random_160' is a random map with 160 x 160 and 1024 agents.

--render_mode: 'human' or 'rgb_array'
    'human' is a human mode, you can see the map in a visual mode, and you should install pygame.
    'rgb_array' is a mode without any visual map

The images for display are stored in demo_frames/.

### Step5: generate the video of the simulation
1. change the save_dir in the video_from_fram.py
2. run the video_from_fram.py
the generated video could be found in the save_dir


## Folder 

1. 'source'/'build': Directory for Sphinx-generated documentation files in HTML format. Open 'build/index.html' to view detailed API documentation for all modules, classes, and functions.
2. 'CASE': Storage for experimental cases, including map configurations and agent setups.
3. 'demo_frames': Directory for storing simulation frame sequences (snapshots of each simulation step)
    Post-processing: Converted to video using video_from_frame.py.
4. 'logs': raining logs directory, recording key metrics and debugging information.
5. 'libMultiRobotPlanning': Multi-robot path planning library for generating reference paths used in imitation learning.
6. 'model': Network architecture definitions for the Actor-Critic (AC) model.
7. 'params': Directory for storing trained model parameters.
8. 'utils': Utility functions for common tasks.

9. 'config.yaml': Global configuration file for managing hyperparameters.
10. 'train.py': Main script for training the model.
11. 'main.py': Testing script for evaluating pretrained models.
12. 'video_from_frame.py': Tool to convert frame sequences into video.