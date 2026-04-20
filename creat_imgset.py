import os
import random
import argparse


def split_dataset(image_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    划分图像数据集并生成索引文件

    参数:
        image_dir: 图像文件所在目录
        output_dir: 索引文件输出目录
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
    """
    # 确保比例之和为1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "比例之和必须为1"

    # 获取所有图像文件
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
    image_files = []

    for file in os.listdir(image_dir):
        # 检查文件扩展名是否为图像格式
        if os.path.splitext(file)[1].lower() in image_extensions:
            # 只保留文件名（不含扩展名），符合VOC格式
            image_name = os.path.splitext(file)[0]
            image_files.append(image_name)

    # 检查图像数量
    total = len(image_files)
    print(f"找到 {total} 张图像")

    if total == 0:
        print("未找到任何图像文件，请检查输入目录")
        return

    # 打乱文件顺序
    random.seed(42)  # 设置随机种子，保证结果可复现
    random.shuffle(image_files)

    # 计算划分索引
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)

    # 划分数据集
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size + val_size]
    test_files = image_files[train_size + val_size:]

    # 打印划分结果
    print(f"训练集: {len(train_files)} 张图像 ({len(train_files) / total:.2%})")
    print(f"验证集: {len(val_files)} 张图像 ({len(val_files) / total:.2%})")
    print(f"测试集: {len(test_files)} 张图像 ({len(test_files) / total:.2%})")

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 写入索引文件
    def write_file(file_list, filename):
        with open(os.path.join(output_dir, filename), 'w', encoding='utf-8') as f:
            for item in file_list:
                f.write(f"{item}\n")

    write_file(train_files, 'train.txt')
    write_file(val_files, 'val.txt')
    write_file(test_files, 'test.txt')

    # 创建trainval.txt（训练集+验证集）
    trainval_files = train_files + val_files
    write_file(trainval_files, 'trainval.txt')

    print(f"索引文件已保存到 {output_dir}")


if __name__ == "__main__":
    # 解析命令行参数，默认图片目录设为Acupoints_dataset/JPGimages
    parser = argparse.ArgumentParser(description='划分图像数据集并生成索引文件')
    parser.add_argument('--image_dir', type=str,
                        default='Acupoints_dataset/JPGimages',  # 你的图片目录
                        help='图像文件所在目录（默认：Acupoints_dataset/JPGimages）')
    parser.add_argument('--output_dir', type=str,
                        default='Acupoints_dataset/ImageSets/Main',
                        help='索引文件输出目录（默认：Acupoints_dataset/ImageSets/Main）')

    args = parser.parse_args()

    # 调用函数进行划分
    split_dataset(args.image_dir, args.output_dir)
