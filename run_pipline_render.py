import subprocess
import sys
import os
import threading
import time
from queue import Queue

def get_available_gpus(min_memory_free=50000):
    """获取当前可用的GPU列表，基于显存空闲量"""
    try:
        output = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
            encoding='utf-8'
        )
        available_gpus = []
        for line in output.strip().split('\n'):
            if ',' not in line:
                continue
            gpu_id, memory_free = line.split(', ')
            if float(memory_free) >= min_memory_free:
                available_gpus.append(int(gpu_id))
        return available_gpus
    except Exception as e:
        print(f"Error getting available GPUs: {e}")
        return []

class GPUManger:
    """GPU管理器，支持线程安全的分配和释放"""
    def __init__(self):
        self.lock = threading.Lock()
        self.allocated_gpus = set()
    
    def get_gpu_memory_free(self, gpu_id):
        try:
            output = subprocess.check_output(
                ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits', '-i', str(gpu_id)],
                encoding='utf-8'
            )
            return float(output.strip())
        except:
            return 0

    def acquire_gpu(self):
        """获取一个可用GPU，返回GPU ID或None"""
        with self.lock:
            # 获取当前可用的GPU（显存充足且未被分配）
            available_gpus = [gpu for gpu in get_available_gpus() 
                             if gpu not in self.allocated_gpus]
            if not available_gpus:
                return None
            # 分配第一个可用GPU
            available_gpus.sort(key=lambda g: self.get_gpu_memory_free(g), reverse=True)
            gpu_id = available_gpus[0]
            self.allocated_gpus.add(gpu_id)
            return gpu_id

    def release_gpu(self, gpu_id):
        """释放GPU资源"""
        with self.lock:
            if gpu_id in self.allocated_gpus:
                self.allocated_gpus.remove(gpu_id)

def run_scene_commands(scene_commands, gpu_manager):
    """执行场景命令序列，自动管理GPU分配"""
    gpu_id = None
    while gpu_id is None:  # 等待获取可用GPU
        gpu_id = gpu_manager.acquire_gpu()
        if gpu_id is None:
            print("等待可用GPU...")
            time.sleep(5)
    
    try:
        for i, cmd in enumerate(scene_commands):
            # 设置环境变量
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            
            # 解析模型路径
            parts = cmd.split()
            try:
                m_index = parts.index('-m')
                model_path = parts[m_index + 1]
            except ValueError:
                print(f"\033[91m命令中缺少-m参数: {cmd}\033[0m")
                return

            # 处理不同阶段的日志
            log_name = ["render.log", "metrics_train.log", "metrics.log"][i]
            log_path = os.path.join(model_path, log_name)
            os.makedirs(os.path.dirname(log_path), exist_ok=True)

            print(f"\n\033[94m[{log_name.split('.')[0].upper()}] 开始处理 {model_path}，日志：{log_path}\033[0m")
            
            # 执行命令并重定向输出
            with open(log_path, 'w') as f:
                result = subprocess.run(
                    cmd,
                    shell=True,
                    env=env,
                    stdout=f,
                    stderr=subprocess.STDOUT
                )

            if result.returncode != 0:
                print(f"\033[91m命令执行失败，状态码：{result.returncode}\033[0m")
                return
    finally:
        gpu_manager.release_gpu(gpu_id)
        print(f"GPU {gpu_id} 已释放")

def worker(gpu_manager, scene_queue):
    """工作线程，处理场景队列"""
    while True:
        scene = scene_queue.get()
        if scene is None:  # 收到终止信号
            scene_queue.task_done()
            break
        run_scene_commands(scene, gpu_manager)
        scene_queue.task_done()

# 场景配置 (已移除CUDA_VISIBLE_DEVICES设置)

train_ours = [
    "python train.py -s /home/xf/workspace/data/xftest/migu_pinhole "
    "-m  /home/xf/workspace/demo/6_11GS/output/migu_ours --port 9834",
    
    "python render.py -m  /home/xf/workspace/demo/6_11GS/output/migu_ours ",
    
    "python metrics_train.py -m  /home/xf/workspace/demo/6_11GS/output/migu_ours "
]

train_sparse = [
    "python train_sparse_adam.py -s /home/xf/workspace/data/tank_add/tandt/train "
    "-m  /home/xf/workspace/demo/6_11GS/output/6_12sparse --port 9835 --optimizer_type sparse_adam",
    
    "python render.py -m  /home/xf/workspace/demo/6_11GS/output/6_12sparse ",
    
    "python metrics_train.py -m  /home/xf/workspace/demo/6_11GS/output/6_12sparse "
]

greenMan = [
    "python train.py -s /home/xf/workspace/data/4D/greenMan "
    "-m  /home/xf/workspace/demo/6_11GS/output/6_21greenMan --port 9834",
    
    "python render.py -m  /home/xf/workspace/demo/6_11GS/output/6_21greenMan ",
    
    "python metrics_train.py -m  /home/xf/workspace/demo/6_11GS/output/6_21greenMan "
]

bicycle = [
    "python train_wo_QW.py -s /home/xf/workspace/data/360_v2_add/bicycle "
    "-m  /home/xf/workspace/demo/6_11GS/output/715_bicycle_woQW --port 9834 --eval",
    
    "python render.py -m  /home/xf/workspace/demo/6_11GS/output/715_bicycle_woQW ",
    
    "python metrics.py -m  /home/xf/workspace/demo/6_11GS/output/715_bicycle_woQW "
]

garden = [
    "python train_wo_QW.py -s /home/xf/workspace/data/360_v2_add/garden "
    "-m  /home/xf/workspace/demo/6_11GS/output/715_garden_woQW --port 9835 --eval",
    
    "python render.py -m  /home/xf/workspace/demo/6_11GS/output/715_garden_woQW ",
    
    "python metrics.py -m  /home/xf/workspace/demo/6_11GS/output/715_garden_woQW "
]

sedan_CVO = [
    "python render.py -m /home/xf/workspace/demo/6_11GS/output/sedan_CVO",

    "python metrics.py -m /home/xf/workspace/demo/6_11GS/output/sedan_CVO",

    "python metrics_train.py -m /home/xf/workspace/demo/6_11GS/output/sedan_CVO"
]

sedan = [
    "python render.py -m /home/xf/workspace/demo/6_11GS/output/sedan",

    "python metrics.py -m /home/xf/workspace/demo/6_11GS/output/sedan",

    "python metrics_train.py -m /home/xf/workspace/demo/6_11GS/output/sedan"
]

if __name__ == "__main__":
    # 初始化GPU管理器
    gpu_manager = GPUManger()
    
    # 创建场景队列
    # scenes = [sc1, sc2, sc3, sc4, sc5, sc6]
    scenes = [sedan,sedan_CVO]
    scene_queue = Queue()
    for scene in scenes:
        scene_queue.put(scene)

    # 根据初始可用GPU数量创建工作线程
    initial_gpus = get_available_gpus()
    if not initial_gpus:
        print("\033[91m错误：未找到可用GPU\033[0m")
        sys.exit(1)
    
    num_workers = len(initial_gpus)
    print(f"初始化检测到 {num_workers} 个可用GPU，启动 {num_workers} 个工作线程")

    # 创建工作线程
    threads = []
    for _ in range(num_workers):
        t = threading.Thread(target=worker, args=(gpu_manager, scene_queue))
        t.start()
        threads.append(t)

    # 等待所有任务完成
    scene_queue.join()

    # 发送终止信号并等待线程结束
    for _ in range(num_workers):
        scene_queue.put(None)
    for t in threads:
        t.join()

    print("\n\033[92m所有任务已完成！\033[0m")