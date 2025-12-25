import os
import struct
import numpy as np
from bin_txt import write_images_text, read_images_binary
from utils.system_utils import find_sparse_path

def load_images_txt(file_path):
    """加载 images.txt 文件，提取每个图像的外参（旋转四元数 qvec 和位移向量 tvec），以及3D点ID"""
    images = {}
    with open(file_path, 'r') as f:
        lines = f.readlines()
        i = 0
        while i < len(lines):
            if lines[i].startswith('#'):
                i += 1
                continue
            # 第一行：包含图像ID、旋转四元数、位移向量、相机ID和图像名称
            parts = lines[i].split()
            image_id = int(parts[0])
            qvec = np.array(list(map(float, parts[1:5])))  # 旋转四元数
            tvec = np.array(list(map(float, parts[5:8])))  # 位移向量

            camera_id = int(parts[8])
            image_path = parts[9]  # 第10列是图像路径
            image_name = image_path  # 去掉目录和扩展名

            # 第二行：包含2D特征点和对应的3D点ID
            i += 1
            points_data = lines[i].split()
            # 获取与图像相关联的3D点ID
            point3D_ids = set(map(int, points_data[2::3]))

            images[image_name] = {
                'qvec': qvec,
                'tvec': tvec,
                'point3D_ids': point3D_ids,
                'camera_id': camera_id,
                'image_name': image_name
            }
            i += 1
    return images

def quaternion_to_rotation_matrix(qvec):
    """将四元数转换为旋转矩阵"""
    q0, q1, q2, q3 = qvec
    return np.array([
        [1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
        [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
        [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)]
    ])


def compute_camera_direction(qvec):
    """计算相机的视线方向（法线方向）"""
    R = quaternion_to_rotation_matrix(qvec)
    camera_direction = R @ np.array([0, 0, 1])  # 相机视线方向（假设它是Z轴方向）
    return camera_direction


def find_associated_cameras(images, num_top=10):
    """为每个相机找到与其关联最多的前 num_top 个相机"""
    associations = {}
    for image_name, image_data in images.items():
        point3D_ids = image_data['point3D_ids']
        associated_images = []
        for other_image_name, other_image_data in images.items():
            if image_name != other_image_name:
                # 计算两个图像关联的共同3D点数
                common_points = len(point3D_ids & other_image_data['point3D_ids'])
                associated_images.append((other_image_name, common_points))
        # 按照共同点数排序，选择前 num_top 个图像
        associated_images.sort(key=lambda x: x[1], reverse=True)
        associations[image_name] = [img_name for img_name, _ in associated_images[:num_top]]
    return associations


def compute_angle_between_vectors(v1, v2):
    """计算两个单位向量之间的夹角"""
    cos_angle = np.dot(v1, v2)  # 点积
    cos_angle = np.clip(cos_angle, -1.0, 1.0)  # 确保数值不超出[-1, 1]
    return np.arccos(cos_angle)


def find_max_angle_association(images, associations):
    """从每个相机的前10个关联相机中找到法线夹角最大的关联相机"""
    max_angle_association = {}
    for image_name, top_associated_images in associations.items():
        # 获取当前相机的法线方向
        camera_direction = compute_camera_direction(images[image_name]['qvec'])

        max_angle = -np.inf
        max_angle_camera = None

        for other_image_name in top_associated_images:
            # 获取其他相机的法线方向
            other_camera_direction = compute_camera_direction(images[other_image_name]['qvec'])

            # 计算两个相机法线方向的夹角
            angle = compute_angle_between_vectors(camera_direction, other_camera_direction)

            if angle > max_angle:
                max_angle = angle
                max_angle_camera = other_image_name

        max_angle_association[image_name] = max_angle_camera
    return max_angle_association

def sort_associations_by_angle(images, associations):
    """将关联相机按法线夹角从大到小排序"""
    sorted_associations = {}
    for image_name, associated_images in associations.items():
        # 获取当前相机的法线方向
        camera_direction = compute_camera_direction(images[image_name]['qvec'])
        
        # 计算每个关联相机的夹角并保存
        angle_list = []
        for other_image_name in associated_images:
            other_direction = compute_camera_direction(images[other_image_name]['qvec'])
            angle = compute_angle_between_vectors(camera_direction, other_direction)
            angle_list.append((other_image_name, angle))
        
        # 按夹角从大到小排序
        angle_list.sort(key=lambda x: x[1], reverse=True)
        
        # 仅保留相机名称
        sorted_associations[image_name] = [img[0] for img in angle_list]
    
    return sorted_associations

def generate_cemera_associations(source_path, file_path,camera_list_file=None):
    txt_path = find_sparse_path(source_path, "images.txt")
    bin_path = find_sparse_path(source_path, "images.bin")
    if os.path.exists(txt_path):
        images = load_images_txt(txt_path)
    elif os.path.exists(bin_path):
        write_images_text(read_images_binary(bin_path), txt_path)
        images = load_images_txt(txt_path)
    else:
        images = None

    assert images is not None, f"Neither {txt_path} nor {bin_path} exists."
    # 获取每个相机的前10个关联相机
    
    if camera_list_file is not None and os.path.exists(camera_list_file):
    # 读取选中的图像名
        with open(camera_list_file, 'r') as f:
            selected_cameras = set(line.strip() for line in f.readlines())
    
    # 筛选 images
        images = {name: data for name, data in images.items() if name in selected_cameras}
        
    associations = find_associated_cameras(images, 10)

    # 按夹角重新排序关联相机
    sorted_by_angle = sort_associations_by_angle(images, associations)

    with open(file_path, 'w') as f:
        for image_name, associated_cameras in sorted_by_angle.items():
            cameras_no_ext = [cam for cam in associated_cameras]
            f.write(f"Image {image_name} angle-sorted cameras: {cameras_no_ext}\n")

def load_sorted_angle_associations(file_path):
    sorted_angle_association = {}
    with open(file_path, 'r') as f:
        lines = f.readlines()
        for line in lines:
            if line.startswith("Image"):
                parts = line.split()
                image_name = str(parts[1])  # 图像名字
                camera_list_start = line.index('[')  # 找到列表的开始位置
                camera_list_end = line.index(']')  # 找到列表的结束位置
                camera_list = eval(line[camera_list_start:camera_list_end + 1])  # 解析相机列表

                sorted_angle_association[image_name] = camera_list
    return sorted_angle_association

# 主程序
# images_file = '/home/xf/workspace/data/xftest/FishEyeNeRF/FishEyeNeRF/chairs/fish/sparse/0/images.txt'

# # 加载数据
# images = load_images_txt(images_file)

# # 获取每个相机的前10个关联相机
# associations = find_associated_cameras(images, 10)

# # 找到每个相机法线方向夹角最大的关联相机
# max_angle_association = find_max_angle_association(images, associations)

# # 按夹角重新排序关联相机
# sorted_by_angle = sort_associations_by_angle(images, associations)


# with open('/home/xf/workspace/demo2/Fisheye_DO/selected_cameras_list/chairs_associations_bin.txt', 'w') as f:
#     for image_name, associated_cameras in sorted_by_angle.items():
#         image_name_no_ext = image_name.split('.png')[0]
#         cameras_no_ext = [cam.split('.png')[0] for cam in associated_cameras]
#         f.write(f"Image {image_name_no_ext} angle-sorted cameras: {cameras_no_ext}\n")