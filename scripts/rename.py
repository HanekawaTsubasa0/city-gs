def replace_jpg_in_file(input_file_path, output_file_path=None):
    """
    将txt文件中的所有"JPG"替换为"jpg"
    
    参数:
    input_file_path (str): 输入txt文件的路径
    output_file_path (str, optional): 输出txt文件的路径。如果为None，则覆盖原文件
    
    返回:
    bool: 替换成功返回True，失败返回False
    """
    try:
        # 读取文件内容
        with open(input_file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # 替换所有"JPG"为"jpg"（区分大小写）
        new_content = content.replace('JPG', 'jpg')
        
        # 写入文件
        if output_file_path:
            write_path = output_file_path
        else:
            write_path = input_file_path
            
        with open(write_path, 'w', encoding='utf-8') as file:
            file.write(new_content)
            
        print(f"成功替换文件中的JPG为jpg，文件路径: {write_path}")
        return True
        
    except FileNotFoundError:
        print(f"错误: 文件未找到 - {input_file_path}")
        return False
    except Exception as e:
        print(f"错误: 处理文件时出错 - {str(e)}")
        return False

if __name__ == "__main__":
    # 使用示例
    input_file = '/home/xf/workspace/data/reflect/sedan/sparse/images.txt'  # 请替换为你的文件路径
    output_file = '/home/xf/workspace/data/reflect/sedan/sparse/0/images.txt' # 设置为None表示覆盖原文件，或指定新文件路径
    
    replace_jpg_in_file(input_file, output_file)    