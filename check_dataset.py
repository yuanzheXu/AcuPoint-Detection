import os
import cv2
import random
from collections import defaultdict


def load_classes(classes_path):
    """加载加载类别文件并返回类别到索引的映射"""
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"类别文件不存在: {classes_path}")

    with open(classes_path, 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f if line.strip()]

    class2id = {name: i for i, name in enumerate(class_names)}
    print(f"成功加载类别 ({len(class_names)} 个): {class_names}")
    return class_names, class2id


def check_annotation_format(annotation_path, class2id):
    """
    检查标注文件格式
    返回：有效样本数、总样本数、错误信息列表
    """
    errors = []
    total_samples = 0
    valid_samples = 0  # 有有效标注的样本数
    class_count = defaultdict(int)  # 统计每个类别的标注数量
    empty_samples = []  # 空标注样本路径

    if not os.path.exists(annotation_path):
        errors.append(f"标注文件不存在: {annotation_path}")
        return 0, 0, errors, class_count, empty_samples

    with open(annotation_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    for line_idx, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            errors.append(f"第 {line_idx} 行: 为空行")
            continue

        total_samples += 1
        parts = line.split()

        # 检查是否有图片路径和标注
        if len(parts) < 1:
            errors.append(f"第 {line_idx} 行: 缺少图片路径")
            continue

        img_path = parts[0]
        annotations = parts[1:]

        # 检查图片文件是否存在
        if not os.path.exists(img_path):
            errors.append(f"第 {line_idx} 行: 图片不存在 -> {img_path}")
        else:
            # 检查图片是否能正常打开
            try:
                img = cv2.imread(img_path)
                if img is None:
                    errors.append(f"第 {line_idx} 行: 图片损坏或无法打开 -> {img_path}")
            except Exception as e:
                errors.append(f"第 {line_idx} 行: 打开图片出错 -> {img_path}, 错误: {str(e)}")

        # 检查标注部分
        if not annotations:
            empty_samples.append(img_path)
            continue

        valid_samples += 1
        for anno_idx, anno in enumerate(annotations, 1):
            # 检查标注格式是否为 x1,y1,x2,y2,class_id
            try:
                coords = anno.split(',')
                if len(coords) != 5:
                    errors.append(
                        f"第 {line_idx} 行 第 {anno_idx} 个标注: 格式错误，需为 x1,y1,x2,y2,class_id -> {anno}")
                    continue

                x1, y1, x2, y2, class_id = coords
                x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                class_id = int(class_id)

                # 检查坐标合理性
                if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
                    errors.append(f"第 {line_idx} 行 第 {anno_idx} 个标注: 坐标无效 -> {anno}")

                # 检查类别ID是否在有效范围内
                if class_id < 0 or class_id >= len(class2id):
                    errors.append(
                        f"第 {line_idx} 行 第 {anno_idx} 个标注: 类别ID无效 (有效范围: 0~{len(class2id) - 1}) -> {anno}")
                else:
                    class_name = list(class2id.keys())[class_id]
                    class_count[class_name] += 1

            except ValueError:
                errors.append(f"第 {line_idx} 行 第 {anno_idx} 个标注: 数值转换失败 -> {anno}")

    return valid_samples, total_samples, errors, class_count, empty_samples


def visualize_samples(annotation_path, num_samples=3):
    """随机可视化几个样本的标注"""
    with open(annotation_path, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    if not lines:
        print("没有可可视化的样本")
        return

    # 随机选择样本
    samples = random.sample(lines, min(num_samples, len(lines)))

    for line in samples:
        parts = line.split()
        img_path = parts[0]
        annotations = parts[1:]

        img = cv2.imread(img_path)
        if img is None:
            print(f"无法可视化 {img_path}: 图片不存在或损坏")
            continue

        # 绘制标注框
        for anno in annotations:
            try:
                x1, y1, x2, y2, class_id = map(int, anno.split(','))
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img, f"Class {class_id}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            except:
                continue

        # 显示图片
        cv2.imshow(f"Annotation Visualization: {os.path.basename(img_path)}", img)
        print(f"按任意键查看下一张图片 (或关闭窗口结束)")
        key = cv2.waitKey(0)
        if key == 27:  # ESC键退出
            break

    cv2.destroyAllWindows()


def main():
    # 配置文件路径
    train_annotation_path = 'Acupoints_dataset_train.txt'
    val_annotation_path = 'Acupoints_dataset_val.txt'
    classes_path = 'model_data/classes.txt'

    print("=" * 50)
    print("开始数据集检查...")
    print("=" * 50)

    # 1. 加载类别文件
    try:
        class_names, class2id = load_classes(classes_path)
    except Exception as e:
        print(f"类别文件检查失败: {str(e)}")
        return

    # 2. 检查训练集
    print("\n" + "=" * 30)
    print(f"检查训练集标注: {train_annotation_path}")
    print("=" * 30)
    train_valid, train_total, train_errors, train_class_count, train_empty = check_annotation_format(
        train_annotation_path, class2id
    )

    # 输出训练集检查结果
    print(f"\n训练集统计:")
    print(f"总样本数: {train_total}")
    print(f"有效标注样本数 (含目标): {train_valid}")
    print(f"空标注样本数 (纯背景): {len(train_empty)}")
    print(f"类别分布: {dict(train_class_count)}")

    if train_errors:
        print(f"\n训练集错误 ({len(train_errors)} 个):")
        for err in train_errors[:10]:  # 只显示前10个错误
            print(f"- {err}")
        if len(train_errors) > 10:
            print(f"- ... 还有 {len(train_errors) - 10} 个错误未显示")

    # 3. 检查验证集
    print("\n" + "=" * 30)
    print(f"检查验证集标注: {val_annotation_path}")
    print("=" * 30)
    val_valid, val_total, val_errors, val_class_count, val_empty = check_annotation_format(
        val_annotation_path, class2id
    )

    # 输出验证集检查结果
    print(f"\n验证集统计:")
    print(f"总样本数: {val_total}")
    print(f"有效标注样本数 (含目标): {val_valid}")
    print(f"空标注样本数 (纯背景): {len(val_empty)}")
    print(f"类别分布: {dict(val_class_count)}")

    if val_errors:
        print(f"\n验证集错误 ({len(val_errors)} 个):")
        for err in val_errors[:10]:  # 只显示前10个错误
            print(f"- {err}")
        if len(val_errors) > 10:
            print(f"- ... 还有 {len(val_errors) - 10} 个错误未显示")

    # 4. 可视化样本标注
    print("\n" + "=" * 30)
    visualize_choice = input("是否可视化随机样本的标注? (y/n): ").strip().lower()
    if visualize_choice == 'y':
        print("\n开始可视化训练集样本...")
        visualize_samples(train_annotation_path)

    print("\n" + "=" * 50)
    print("数据集检查完成!")
    print("=" * 50)


if __name__ == "__main__":
    main()
