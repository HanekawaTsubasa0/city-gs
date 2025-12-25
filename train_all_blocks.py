import os
import sys
import yaml
import subprocess

def get_camera_list(scene_root, block_dim, block_id, threshold=0.05):
    """根据 block_id 生成对应的 camera_list.txt 路径"""
    block_id_y = block_id // block_dim[0]
    block_id_x = block_id % block_dim[0]
    return os.path.join(
        scene_root,
        "partition",
        f"partitions-dim_{block_dim[0]}_{block_dim[1]}_visibility_{threshold}",
        f"{block_id_x:03d}_{block_id_y:03d}.txt"
    )

def build_cmd(dash_cfg, block_output, camera_list):
    """把 train_dash_blocks 的参数展开成命令行"""
    cmd = ["python", "train_dash_blocks.py"]  # ✅ 固定 python

    for k, v in dash_cfg.items():
        if isinstance(v, bool):
            if v:
                cmd.append(f"--{k}")
        elif isinstance(v, list):
            cmd.append(f"--{k}")
            cmd += list(map(str, v))
        else:
            cmd += [f"--{k}", str(v)]

    # 特殊覆盖
    cmd += ["-m", block_output, "--camera_list", camera_list]
    return cmd

def main():
    if len(sys.argv) < 2:
        print("用法: python train_blocks.py <config.yaml>")
        sys.exit(1)

    config_path = sys.argv[1]
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    block_cfg = config["train_blocks"]
    dash_cfg = config["train_dash_blocks"]

    scene_root = dash_cfg["source_path"]
    model_root = block_cfg["model_path"]
    block_dim = block_cfg["block_dim"]
    threshold = block_cfg.get("threshold", 0.05)

    total_blocks = block_dim[0] * block_dim[1]
    for block_id in range(total_blocks):
        print(f"\n=== 训练 Block {block_id} / {total_blocks-1} ===")

        block_output = os.path.join(model_root, f"block_{block_id}")
        os.makedirs(block_output, exist_ok=True)

        camera_list = get_camera_list(scene_root, block_dim, block_id, threshold)

        cmd = build_cmd(dash_cfg, block_output, camera_list)

        print("运行命令:", " ".join(cmd))
        subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
