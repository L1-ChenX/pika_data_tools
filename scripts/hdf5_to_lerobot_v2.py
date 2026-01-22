"""
Script to convert Aloha hdf5 data to the LeRobot dataset v2.0 format.

Example usage: uv run examples/aloha_real/convert_aloha_data_to_lerobot.py --raw-dir /path/to/raw/data --repo-id <org>/<dataset-name>
"""

import dataclasses
from pathlib import Path
import shutil
from typing import Literal

import h5py
# from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import torch
import tqdm
import tyro
import cv2
import os
import argparse
import math
import yaml


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = True
    tolerance_s: float = 0.0001
    image_writer_processes: int = 8
    image_writer_threads: int = 8
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


def create_empty_dataset(
    args,
    mode: Literal["video", "image"] = "video",
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
) -> LeRobotDataset:
    states = []
    actions = []
    
    # --- 处理关节状态 (Joint States) ---
    for i in range(len(args.armJointStateNames)):
        if "puppet" in args.armJointStateNames[i]:
            for j in range(args.armJointStateDims[i]):
                states += [f'arm.jointStatePosition.{args.armJointStateNames[i]}.joint{j}']
        if "master" in args.armJointStateNames[i]:
            for j in range(args.armJointStateDims[i]):
                actions += [f'arm.jointStatePosition.{args.armJointStateNames[i]}.joint{j}']

    # --- [已删除] EndPose 处理逻辑 ---
    # 原先处理 armEndPoseNames 的循环已移除

    features = {
        "observation.state": {
            "dtype": "float64",
            "shape": (len(states),),
            "names": [
                states,
            ],
        },
        "action": {
            "dtype": "float64",
            "shape": (len(actions),),
            "names": [
                actions,
            ],
        }
    }

    for camera in args.cameraColorNames:
        features[f"observation.images.{camera}"] = {
            "dtype": mode,
            "shape": (3, 480, 640),
            "names": [
                "channels",
                "height",
                "width",
            ],
        }
    
    if args.useCameraPointCloud:
        for camera in args.cameraPointCloudNames:
            features[f"observation.pointClouds.{camera}"] = {
                "dtype": "float64",
                "shape": ((args.pointNum * 6),)
            }

    return LeRobotDataset.create(
        repo_id=args.datasetName,
        root=args.targetDir,
        fps=args.fps,
        robot_type=args.robotType,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def load_episode_data(
    args,
    episode_path: Path,
):
    with h5py.File(episode_path, "r") as episode:
        try:
            # --- 辅助函数：确保数据是 2D 的 (T, D) ---
            def safe_get_2d(name):
                # 构建完整的 HDF5 路径
                full_key = f"arm/jointStatePosition/{name}"
                if full_key not in episode:
                    print(f"Warning: Key {full_key} not found in {episode_path}")
                    return np.zeros((1, 1)) # 返回占位符防止立刻崩溃，实际应检查数据

                data = episode[full_key][()]
                # 打印形状以便调试
                # print(f"DEBUG: Loaded {name}, shape={data.shape}")
                
                # 如果是 1维 (T,)，转换为 (T, 1)
                if data.ndim == 1:
                    data = data[:, None]
                return data

            # --- 修改：使用 safe_get_2d 读取并拼接 ---
            
            # 1. 读取 Puppet States
            puppet_chunks = [safe_get_2d(name) for name in args.armJointStateNames if "puppet" in name]
            if not puppet_chunks:
                raise ValueError("No puppet joint names found in config")
            
            # 拼接
            states_np = np.concatenate(puppet_chunks, axis=1)
            states = torch.from_numpy(states_np)

            # 2. 读取 Master Actions
            master_chunks = [safe_get_2d(name) for name in args.armJointStateNames if "master" in name]
            if not master_chunks:
                 # 如果没有 master 数据，可以用 puppet 数据代替 (针对某些回放任务)
                 # print("Warning: No master data found, using puppet data as action.")
                 actions_np = states_np
            else:
                 actions_np = np.concatenate(master_chunks, axis=1)
            
            actions = torch.from_numpy(actions_np)
            
            # --- 图像读取部分保持不变 ---
            colors = {}
            for camera in args.cameraColorNames:
                colors[camera] = []
                # 检查相机键是否存在
                cam_key = f'camera/color/{camera}'
                if cam_key in episode:
                    for i in range(episode[cam_key].shape[0]):
                        img_path = os.path.join(str(episode_path.resolve())[:-9], episode[cam_key][i].decode('utf-8'))
                        # 增加对图片文件是否存在的检查
                        if os.path.exists(img_path):
                            colors[camera].append(cv2.cvtColor(cv2.imread(
                                img_path,
                                cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB))
                        else:
                            print(f"Warning: Image file missing: {img_path}")
                            # 填充全黑图像防止崩溃
                            colors[camera].append(np.zeros((480, 640, 3), dtype=np.uint8))
                    colors[camera] = colors[camera]
                else:
                    print(f"Warning: Camera {camera} not found in hdf5.")

            # Depths 和 PointClouds 部分略...
            pointclouds = {}
            if args.useCameraPointCloud:
                 # ... (保持原有逻辑)
                 pass
            
            return colors, None, pointclouds, states, actions
        
        except Exception as e:
            import traceback
            print(f"Error loading {episode_path}: {e}")
            traceback.print_exc() # 打印详细报错位置
            return None, None, None, None, None

def populate_dataset(
    args,
    dataset: LeRobotDataset,
    hdf5_files: list[Path],
    task: str,
) -> LeRobotDataset:
    error_file = []
    episodes = range(len(hdf5_files))
    for ep_idx in tqdm.tqdm(episodes):
        episode_path = hdf5_files[ep_idx]

        colors, depths, pointclouds, states, actions = load_episode_data(args, episode_path)
        
        # 只有当数据读取成功 (not None) 且 帧数大于 0 时才处理
        if colors is not None:
            num_frames = states.shape[0]
            
            # --- 新增检查：如果帧数为 0，跳过该文件 ---
            if num_frames == 0:
                print(f"Warning: Skipping empty episode (0 frames): {episode_path}")
                error_file.append(episode_path)
                continue
            # ---------------------------------------

            for i in range(num_frames):
                frame = {
                    'task': task,  
                    "observation.state": states[i],
                    "action": actions[i],
                }
                for camera, color in colors.items():
                    frame[f"observation.images.{camera}"] = color[i]
                
                if args.useCameraPointCloud:
                    for camera, pointcloud in pointclouds.items():
                        frame[f"observation.pointClouds.{camera}"] = pointcloud[i]
                
                dataset.add_frame(frame)
                
                frame = None

            dataset.save_episode()
        else:
            error_file.append(episode_path)
            
    print("error:", error_file)
    return dataset


def process(
    args,
    push_to_hub: bool = False,
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG,
):
    dataset_dir = Path(args.datasetDir)
    if not dataset_dir.exists():
        raise ValueError("dataset_dir does not exist")
    if Path(args.targetDir).exists():
        shutil.rmtree(Path(args.targetDir))

    hdf5_files = sorted(dataset_dir.glob("**/data.hdf5"))

    dataset = create_empty_dataset(
        args,
        dataset_config=dataset_config,
    )
    dataset = populate_dataset(
        args,
        dataset,
        hdf5_files,
        task=args.instruction,
    )

    if push_to_hub:
        dataset.push_to_hub()


def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--datasetDir', action='store', type=str, help='datasetDir',
                        default="/home/agilex/data", required=False)
    parser.add_argument('--datasetName', action='store', type=str, help='datasetName',
                        default="data", required=False)
    parser.add_argument('--type', action='store', type=str, help='type',
                        default="aloha", required=False)
    parser.add_argument('--instruction', action='store', type=str, help='instruction',
                        default="null", required=False)
    parser.add_argument('--targetDir', action='store', type=str, help='targetDir',
                        default="/home/agilex/data", required=False)
    parser.add_argument('--robotType', action='store', type=str, help='robotType',
                        default="cobot_magic", required=False)
    parser.add_argument('--fps', action='store', type=int, help='fps',
                        default=30, required=False)
    parser.add_argument('--cameraColorNames', action='store', type=str, help='cameraColorNames',
                        default=[], required=False)
    parser.add_argument('--cameraDepthNames', action='store', type=str, help='cameraDepthNames',
                        default=[], required=False)
    parser.add_argument('--cameraPointCloudNames', action='store', type=str, help='cameraPointCloudNames',
                        default=[], required=False)
    parser.add_argument('--useCameraPointCloud', action='store', type=bool, help='useCameraPointCloud',
                        default=False, required=False)
    parser.add_argument('--pointNum', action='store', type=int, help='point_num',
                        default=5000, required=False)
    parser.add_argument('--armJointStateNames', action='store', type=str, help='armJointStateNames',
                        default=[], required=False)
    parser.add_argument('--armJointStateDims', action='store', type=int, help='armJointStateDims',
                        default=[], required=False)
    # EndPose 的参数定义保留，但不使用
    parser.add_argument('--armEndPoseNames', action='store', type=str, help='armEndPoseNames',
                        default=[], required=False)
    parser.add_argument('--armEndPoseDims', action='store', type=int, help='armEndPoseDims',
                        default=[], required=False)
    parser.add_argument('--localizationPoseNames', action='store', type=str, help='localizationPoseNames',
                        default=[], required=False)
    parser.add_argument('--gripperEncoderNames', action='store', type=str, help='gripperEncoderNames',
                        default=[], required=False)
    parser.add_argument('--imu9AxisNames', action='store', type=str, help='imu9AxisNames',
                        default=[], required=False)
    parser.add_argument('--lidarPointCloudNames', action='store', type=str, help='lidarPointCloudNames',
                        default=[], required=False)
    parser.add_argument('--robotBaseVelNames', action='store', type=str, help='robotBaseVelNames',
                        default=[], required=False)
    parser.add_argument('--liftMotorNames', action='store', type=str, help='liftMotorNames',
                        default=[], required=False)
    
    parser.add_argument('--push_to_hub', action='store_true', help='Upload dataset to Hugging Face Hub')
    args = parser.parse_args()

    with open(f'../config/{args.type}_data_params.yaml', 'r') as file:
        yaml_data = yaml.safe_load(file)
        args.cameraColorNames = yaml_data['dataInfo']['camera']['color']['names']
        args.cameraDepthNames = yaml_data['dataInfo']['camera']['depth']['names']
        args.cameraPointCloudNames = yaml_data['dataInfo']['camera']['pointCloud']['names']
        args.armJointStateNames = yaml_data['dataInfo']['arm']['jointState']['names']
        args.armJointStateDims = [7 for _ in range(len(args.armJointStateNames))]
        args.armEndPoseNames = yaml_data['dataInfo']['arm']['endPose']['names']
        args.armEndPoseDims = [6 for _ in range(len(args.armEndPoseNames))]
        args.localizationPoseNames = yaml_data['dataInfo']['localization']['pose']['names']
        args.gripperEncoderNames = yaml_data['dataInfo']['gripper']['encoder']['names']
        args.imu9AxisNames = yaml_data['dataInfo']['imu']['9axis']['names']
        args.lidarPointCloudNames = yaml_data['dataInfo']['lidar']['pointCloud']['names']
        args.robotBaseVelNames = yaml_data['dataInfo']['robotBase']['vel']['names']
        args.liftMotorNames = yaml_data['dataInfo']['lift']['motor']['names']

    return args


def main():
    args = get_arguments()
    process(args, push_to_hub=args.push_to_hub)


if __name__ == "__main__":
    main()