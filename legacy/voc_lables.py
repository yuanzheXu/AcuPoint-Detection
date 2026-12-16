import os
import xml.etree.ElementTree as ET

# --------------------------配置参数--------------------------
xml_dir = "Acupoints_dataset/Annotations"  # xml标签文件所在文件夹
img_dir = "Acupoints_dataset/JPGimages"  # 图片所在文件夹
classes_path = "model_data/classes.txt"  # 类别文件路径
train_txt = "Acupoints_dataset_train.txt"  # 输出的训练集索引文件


# ------------------------------------------------------------

def load_class_mapping(classes_path):
    """加载类别文件，返回 类别名称->ID 的映射（ID从0开始）"""
    if not os.path.exists(classes_path):
        raise FileNotFoundError(f"类别文件不存在: {classes_path}")

    with open(classes_path, 'r', encoding='utf-8') as f:
        class_names = [line.strip() for line in f if line.strip()]

    # 建立映射：类别名称 -> ID（按classes.txt中的顺序）
    class2id = {name: i for i, name in enumerate(class_names)}
    print(f"类别映射表: {class2id}")
    return class2id


def convert_voc_to_txt(xml_dir, img_dir, classes_path, output_txt):
    """将VOC格式的xml标签转换为Faster R-CNN所需的索引文件"""
    class2id = load_class_mapping(classes_path)
    xml_files = [f for f in os.listdir(xml_dir) if f.endswith(".xml")]
    total_converted = 0

    with open(output_txt, "w", encoding="utf-8") as f_out:
        for xml_file in xml_files:
            xml_path = os.path.join(xml_dir, xml_file)
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
            except Exception as e:
                print(f"解析xml失败: {xml_file}，错误: {e}")
                continue

            # 获取图片路径
            img_name = root.find("filename").text
            img_path = os.path.join(img_dir, img_name)
            if not os.path.exists(img_path):
                print(f"图片不存在，跳过: {img_path}")
                continue

            # 收集目标标注
            annotations = []
            for obj in root.findall("object"):
                # 获取类别名称（如'three'、'1'等）
                cls_name = obj.find("name").text.strip()

                # 检查类别是否在映射表中
                if cls_name not in class2id:
                    print(f"警告: 类别 '{cls_name}' 不在 {classes_path} 中，跳过该目标")
                    continue

                # 获取类别ID（从映射表中查找）
                cls_id = class2id[cls_name]

                # 获取边界框坐标
                bndbox = obj.find("bndbox")
                x1 = bndbox.find("xmin").text.strip()
                y1 = bndbox.find("ymin").text.strip()
                x2 = bndbox.find("xmax").text.strip()
                y2 = bndbox.find("ymax").text.strip()

                # 检查坐标是否为数字
                try:
                    int(x1), int(y1), int(x2), int(y2)
                except ValueError:
                    print(f"警告: {xml_file} 中坐标不是数字，跳过该目标")
                    continue

                annotations.append(f"{x1},{y1},{x2},{y2},{cls_id}")

            # 写入索引文件（只保留有有效标注的样本）
            if annotations:
                line = f"{img_path} {' '.join(annotations)}\n"
                f_out.write(line)
                total_converted += 1

    print(f"转换完成！共处理 {len(xml_files)} 个xml文件，生成 {total_converted} 个有效样本，保存至 {output_txt}")


if __name__ == "__main__":
    convert_voc_to_txt(xml_dir, img_dir, classes_path, train_txt)
