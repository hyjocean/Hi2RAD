import os
import cv2
from tqdm import tqdm

# save_dir = '/home/bld/HK_RL/RLagents_v13/demo_frames/path_2025-01-15_13-48-26'
# save_dir = '/home/bld/HK_RL/RLagents_v13/demo_frames/path_2025-01-15_18-47-31'
folder = os.getcwd()
save_dir = os.path.join(folder,'demo_frames/path_2025-03-12_17-39-29')
frames = [f for f in os.listdir(save_dir) if f != 'motion.mp4']
frames = sorted(frames, key=lambda x: int(x.split('_')[1][:-4]))  # 按数字顺序排序

if frames:
    first_frame = cv2.imread(os.path.join(save_dir, frames[0]))
    height, width, layers = first_frame.shape
    
    video_path = os.path.join(save_dir, 'motion.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # 尝试使用不同的编码器
    video = cv2.VideoWriter(video_path, fourcc, 10, (width, height))
    
    frame_count = 0
    for frame in tqdm(frames[:], desc="Processing frames"):
        img = cv2.imread(os.path.join(save_dir, frame))
        if img is not None:  # 检查帧是否成功读取
            # img_resized = cv2.resize(img, (width, height))
            video.write(img)
            frame_count += 1  # 增加成功写入的帧计数
        else:
            print(f"Warning: {frame} could not be read.")

    video.release()
    print(f"Video saved to: {video_path}")
    print(f"Total frames processed: {frame_count}")
    print(f"Total frames: {len(frames)}")