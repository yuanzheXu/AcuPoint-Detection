import os
import random
import xml.etree.ElementTree as ET

import numpy as np

from utils.utils import get_classes

# --------------------------------------------------------------------------------------------------------------------------------#
#   annotation_mode用于指定该文件运行时计算的内容
#   annotation_mode为0代表整个标签处理过程，包括获得ImageSets里面的txt以及训练用的acupoints_train.txt、acupoints_val.txt
#   annotation_mode为1代表获得ImageSets里面的txt
#   annotation_mode为2代表获得训练用的acupoints_train.txt、acupoints_val.txt
# --------------------------------------------------------------------------------------------------------------------------------#
annotation_mode = 2
# -------------------------------------------------------------------#
#   必须要修改，用于生成acupoints_train.txt、acupoints_val.txt的目标信息
#   与训练和预测所用的classes_path一致即可
#   如果生成的文件里面没有目标信息，要检查classes是否设定正确
#   仅在annotation_mode为0和2的时候有效
# -------------------------------------------------------------------#
classes_path = 'model_data/classes.txt'
# --------------------------------------------------------------------------------------------------------------------------------#
#   trainval_percent用于指定(训练集+验证集)与测试集的比例，默认 (训练集+验证集):测试集 = 9:1
#   train_percent用于指定(训练集+验证集)中训练集与验证集的比例，默认 训练集:验证集 = 9:1
#   仅在annotation_mode为0和1的时候有效
# --------------------------------------------------------------------------------------------------------------------------------#
trainval_percent = 0.9
train_percent = 0.9
# -------------------------------------------------------#
#   指向数据集所在的文件夹
# -------------------------------------------------------#
dataset_path = 'Acupoints_dataset'

# 定义数据集划分集合
image_sets = [('Acupoints', 'train'), ('Acupoints', 'val')]
classes, _ = get_classes(classes_path)

# -------------------------------------------------------#
#   统计目标数量
# -------------------------------------------------------#
photo_nums = np.zeros(len(image_sets))
nums = np.zeros(len(classes))


def convert_annotation(dataset_name, image_id, list_file):
    # 构造标注文件路径
    in_file = open(os.path.join(dataset_name, 'Annotations', f'{image_id}.xml'), encoding='utf-8')
    tree = ET.parse(in_file)
    root = tree.getroot()

    for obj in root.iter('object'):
        difficult = 0
        if obj.find('difficult') is not None:
            difficult = obj.find('difficult').text
        cls = obj.find('name').text
        if cls not in classes or int(difficult) == 1:
            continue
        cls_id = classes.index(cls)
        xmlbox = obj.find('bndbox')
        b = (int(float(xmlbox.find('xmin').text)), int(float(xmlbox.find('ymin').text)),
             int(float(xmlbox.find('xmax').text)), int(float(xmlbox.find('ymax').text)))
        list_file.write(" " + ",".join([str(a) for a in b]) + ',' + str(cls_id))

        nums[classes.index(cls)] = nums[classes.index(cls)] + 1


if __name__ == "__main__":
    random.seed(0)
    if " " in os.path.abspath(dataset_path):
        raise ValueError("数据集存放的文件夹路径与图片名称中不可以存在空格，否则会影响正常的模型训练，请注意修改。")

    if annotation_mode == 0 or annotation_mode == 1:
        print("Generate txt in ImageSets.")
        # 标注文件所在路径
        xmlfilepath = os.path.join(dataset_path, 'Annotations')
        # 索引文件保存基础路径
        save_base_path = os.path.join(dataset_path, 'ImageSets', 'Main')
        # 确保保存路径存在
        os.makedirs(save_base_path, exist_ok=True)

        temp_xml = os.listdir(xmlfilepath)
        total_xml = []
        for xml in temp_xml:
            if xml.endswith(".xml"):
                total_xml.append(xml)

        num = len(total_xml)
        list_indices = list(range(num))
        tv = int(num * trainval_percent)
        tr = int(tv * train_percent)
        trainval = random.sample(list_indices, tv)
        train = random.sample(trainval, tr)

        print("train and val size", tv)
        print("train size", tr)
        ftrainval = open(os.path.join(save_base_path, 'trainval.txt'), 'w', encoding='utf-8')
        ftest = open(os.path.join(save_base_path, 'test.txt'), 'w', encoding='utf-8')
        ftrain = open(os.path.join(save_base_path, 'train.txt'), 'w', encoding='utf-8')
        fval = open(os.path.join(save_base_path, 'val.txt'), 'w', encoding='utf-8')

        for i in list_indices:
            name = total_xml[i][:-4] + '\n'
            if i in trainval:
                ftrainval.write(name)
                if i in train:
                    ftrain.write(name)
                else:
                    fval.write(name)
            else:
                ftest.write(name)

        ftrainval.close()
        ftrain.close()
        fval.close()
        ftest.close()
        print("Generate txt in ImageSets done.")

    if annotation_mode == 0 or annotation_mode == 2:
        print("Generate acupoints_train.txt and acupoints_val.txt for train.")
        type_index = 0
        # 数据集名称
        dataset_name = "Acupoints_dataset"
        # 定义需要处理的数据集划分
        image_sets = ['train', 'val']

        for image_set in image_sets:
            # 读取索引文件
            image_ids_path = os.path.join(dataset_name, 'ImageSets', 'Main', f'{image_set}.txt')
            with open(image_ids_path, encoding='utf-8') as f:
                image_ids = f.read().strip().split()
            # 输出的列表文件
            list_file = open(f'{dataset_name}_{image_set}.txt', 'w', encoding='utf-8')

            for image_id in image_ids:
                # 构造图片路径
                img_path = os.path.join(os.path.abspath(dataset_name), 'JPGimages', f'{image_id}.jpg')
                list_file.write(img_path)

                # 转换标注信息并写入
                convert_annotation(dataset_name, image_id, list_file)
                list_file.write('\n')

            photo_nums[type_index] = len(image_ids)
            type_index += 1
            list_file.close()

        print(f"Generate {dataset_name}_train.txt and {dataset_name}_val.txt for train done.")


        # 打印类别数量统计表格
        def print_table(list1, list2):
            for i in range(len(list1[0])):
                print("|", end=' ')
                for j in range(len(list1)):
                    print(list1[j][i].rjust(int(list2[j])), end=' ')
                    print("|", end=' ')
                print()


        str_nums = [str(int(x)) for x in nums]
        table_data = [
            classes, str_nums
        ]
        col_widths = [0] * len(table_data)
        for i in range(len(table_data)):
            for j in range(len(table_data[i])):
                if len(table_data[i][j]) > col_widths[i]:
                    col_widths[i] = len(table_data[i][j])
        print_table(table_data, col_widths)

        if photo_nums[0] <= 500:
            print("训练集数量小于500，属于较小的数据量，请注意设置较大的训练世代（Epoch）以满足足够的梯度下降次数（Step）。")

        if np.sum(nums) == 0:
            print(
                "在数据集中并未获得任何目标，请注意修改classes_path对应自己的数据集，并且保证标签名字正确，否则训练将会没有任何效果！")
            print(
                "在数据集中并未获得任何目标，请注意修改classes_path对应自己的数据集，并且保证标签名字正确，否则训练将会没有任何效果！")
            print(
                "在数据集中并未获得任何目标，请注意修改classes_path对应自己的数据集，并且保证标签名字正确，否则训练将会没有任何效果！")
            print("（重要的事情说三遍）。")