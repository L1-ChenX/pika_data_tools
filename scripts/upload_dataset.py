import argparse
from pathlib import Path
# 根据你之前的代码，保持 import 路径一致
from lerobot.datasets.lerobot_dataset import LeRobotDataset 

def upload(args):
    dataset_root = Path(args.root)
    repo_id = args.repo_id

    print(f"正在加载本地数据集...")
    print(f"ROOT: {dataset_root}")
    print(f"REPO_ID: {repo_id}")

    # LeRobotDataset 会自动在 root 目录下寻找 <repo_id> 对应的文件夹
    # 例如：如果 root 是 /home/data，repo_id 是 xucx/aloha_test
    # 它会寻找 /home/data/xucx/aloha_test
    try:
        dataset = LeRobotDataset(
            repo_id=repo_id,
            root=dataset_root
        )
    except Exception as e:
        print(f"❌ 加载失败: {e}")
        print(f"请检查路径是否正确。你的数据应该位于: {dataset_root}/{repo_id}")
        return

    print("✅ 数据集加载成功，开始上传到 Hugging Face...")
    
    # 执行上传
    dataset.push_to_hub(tags=["robotics", "lerobot", "piper"])
    
    print(f"🎉 上传完成！查看地址: https://huggingface.co/datasets/{repo_id}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    # 这里的 root 应该是你之前运行转换脚本时的 targetDir
    parser.add_argument('--root', type=str, required=True, 
                        help='包含数据集文件夹的根目录 (例如 /home/agilex/data)')
    
    # 这里的 repo_id 应该是你之前运行转换脚本时的 datasetName
    parser.add_argument('--repo_id', type=str, required=True, 
                        help='Hugging Face 仓库ID (例如 xucx/aloha_wipe_v1)')
    
    args = parser.parse_args()
    upload(args)