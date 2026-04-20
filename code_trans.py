import os
from PIL import Image
import xml.etree.ElementTree as ET
from xml.dom import minidom

# -------------------------- 1. 需手动修改的参数 --------------------------
# 数据集文件夹路径（内含图像文件和YOLO的TXT标注文件，且文件名一一对应）
data_dir = "Acupoints_dataset/yolotxt"
# 图像文件后缀（根据实际情况修改，如.jpg/.png）
img_suffix = ".jpg"  
# 类别ID与类别名称的映射表（需与你的YOLO数据集类别完全对应）
class_map = {
    0: "伏兔",
    1: "鹤顶",
    2: "血海",
    3: "梁丘",
    4: "犊鼻",
    5: "内膝眼",
    6: "阴陵泉",
    7: "阳陵泉",
    9: "三阴交",
    10: "太溪",
    11: "复溜",
    12: "丰隆",
    13: "太冲",
    14: "合谷",
    16: "外关",
    17: "手三里",
    18: "曲池",
    19: "尺泽",
    20: "关元",
    21: "足三里",
    22: "中极",
    23: "气海"
}
# --------------------------------------------------------------------------

def prettify_xml(elem):
    """格式化XML文件，使其结构更清晰"""
    rough_string = ET.tostring(elem, 'utf-8')
    reparsed = minidom.parseString(rough_string)
    return reparsed.toprettyxml(indent="  ")

def yolo2voc(img_path, txt_path, xml_save_path):
    """
    单个文件的YOLO转VOC格式
    img_path: 图像文件路径
    txt_path: YOLO标注TXT文件路径
    xml_save_path: 生成的XML文件保存路径
    """
    # 1. 获取图像尺寸
    img = Image.open(img_path)
    img_width = img.size[0]
    img_height = img.size[1]
    img.close()

    # 2. 创建XML根节点
    root = ET.Element("annotation")

    # 3. 添加图像基本信息节点
    ET.SubElement(root, "folder").text = os.path.basename(data_dir)
    ET.SubElement(root, "filename").text = os.path.basename(img_path)
    ET.SubElement(root, "path").text = img_path

    # 4. 添加图像尺寸节点
    source = ET.SubElement(root, "source")
    ET.SubElement(source, "database").text = "Unknown"

    size = ET.SubElement(root, "size")
    ET.SubElement(size, "width").text = str(img_width)
    ET.SubElement(size, "height").text = str(img_height)
    ET.SubElement(size, "depth").text = "3"  # 默认RGB图像，若为灰度图可改为1

    ET.SubElement(root, "segmented").text = "0"  # 0表示未分割

    # 5. 读取YOLO TXT标注并转换为VOC格式
    if os.path.exists(txt_path):
        with open(txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                line = line.strip().split()
                if len(line) != 5:
                    continue  # 跳过格式错误的行
                
                # 解析YOLO标注（类别ID + 归一化坐标）
                class_id = int(line[0])
                if class_id not in class_map:
                    print(f"警告：类别ID {class_id} 无对应名称，已跳过")
                    continue
                class_name = class_map[class_id]
                
                # YOLO坐标：x_center, y_center, width, height（归一化）
                x_center = float(line[1])
                y_center = float(line[2])
                yolo_w = float(line[3])
                yolo_h = float(line[4])

                # 转换为VOC坐标：xmin, ymin, xmax, ymax（像素值）
                xmin = str(int((x_center - yolo_w / 2) * img_width))
                ymin = str(int((y_center - yolo_h / 2) * img_height))
                xmax = str(int((x_center + yolo_w / 2) * img_width))
                ymax = str(int((y_center + yolo_h / 2) * img_height))

                # 6. 添加目标标注节点
                object_node = ET.SubElement(root, "object")
                ET.SubElement(object_node, "name").text = class_name
                ET.SubElement(object_node, "pose").text = "Unspecified"
                ET.SubElement(object_node, "truncated").text = "0"
                ET.SubElement(object_node, "difficult").text = "0"

                bndbox = ET.SubElement(object_node, "bndbox")
                ET.SubElement(bndbox, "xmin").text = xmin
                ET.SubElement(bndbox, "ymin").text = ymin
                ET.SubElement(bndbox, "xmax").text = xmax
                ET.SubElement(bndbox, "ymax").text = ymax

    # 7. 保存XML文件
    with open(xml_save_path, 'w', encoding='utf-8') as f:
        f.write(prettify_xml(root))

def batch_convert():
    """批量转换文件夹内所有YOLO标注文件"""
    # 获取所有图像文件
    img_files = [f for f in os.listdir(data_dir) if f.endswith(img_suffix)]
    
    if len(img_files) == 0:
        print(f"错误：在 {data_dir} 中未找到 {img_suffix} 格式的图像文件")
        return

    # 遍历图像文件，匹配TXT并生成XML
    for img_file in img_files:
        img_name = os.path.splitext(img_file)[0]
        img_path = os.path.join(data_dir, img_file)
        txt_path = os.path.join(data_dir, f"{img_name}.txt")
        xml_path = os.path.join(data_dir, f"{img_name}.xml")

        # 若TXT文件不存在，生成空XML（无标注）
        if not os.path.exists(txt_path):
            print(f"提示：{txt_path} 不存在，生成空标注XML")
        
        # 执行转换
        yolo2voc(img_path, txt_path, xml_path)
        print(f"已生成：{xml_path}")

    print(f"\n转换完成！共处理 {len(img_files)} 个文件，XML文件已保存在 {data_dir} 中")

# 执行批量转换
if __name__ == "__main__":
    # 检查数据集文件夹是否存在
    if not os.path.exists(data_dir):
        print(f"错误：数据集文件夹 {data_dir} 不存在，请检查路径")
    else:
        batch_convert()
