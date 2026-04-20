# test_map_simple.py
import os
import sys
import tempfile

# 添加当前目录到Python路径
sys.path.append(os.getcwd())

# 尝试导入函数
try:
    from get_map import get_map

    print("✓ 成功导入get_map函数")
except ImportError as e:
    print(f"✗ 导入get_map失败: {e}")
    # 尝试从utils.utils_map导入
    try:
        from utils.utils_map import get_map

        print("✓ 从utils.utils_map导入get_map函数")
    except ImportError as e2:
        print(f"✗ 从utils.utils_map导入也失败: {e2}")
        sys.exit(1)


def create_simple_test_data():
    """创建最简单的测试数据"""
    print("=== 创建测试数据 ===")

    with tempfile.TemporaryDirectory() as temp_dir:
        # 创建测试目录结构
        test_map_dir = os.path.join(temp_dir, 'map_test')
        gt_dir = os.path.join(test_map_dir, 'ground-truth')
        dr_dir = os.path.join(test_map_dir, 'detection-results')
        os.makedirs(gt_dir)
        os.makedirs(dr_dir)

        # 创建单个测试文件
        image_id = "test_image_1"

        # 创建ground-truth文件
        gt_content = "acupoint1 10 20 30 40\nacupoint2 50 60 70 80"
        with open(os.path.join(gt_dir, f'{image_id}.txt'), 'w') as f:
            f.write(gt_content)

        # 创建detection-results文件
        dr_content = "acupoint1 0.95 12 22 32 42\nacupoint2 0.85 52 62 72 82"
        with open(os.path.join(dr_dir, f'{image_id}.txt'), 'w') as f:
            f.write(dr_content)

        print(f"✓ 创建了测试目录: {test_map_dir}")

        # 验证文件是否创建成功且不为空
        gt_files = os.listdir(gt_dir)
        dr_files = os.listdir(dr_dir)

        if not gt_files:
            print("✗ Ground-truth目录为空")
            return None

        if not dr_files:
            print("✗ Detection-results目录为空")
            return None

        # 检查文件内容
        with open(os.path.join(gt_dir, gt_files[0]), 'r') as f:
            gt_content = f.read().strip()
            if not gt_content:
                print("✗ Ground-truth文件为空")
                return None
            else:
                print(f"✓ Ground-truth文件内容: {gt_content}")

        with open(os.path.join(dr_dir, dr_files[0]), 'r') as f:
            dr_content = f.read().strip()
            if not dr_content:
                print("✗ Detection-results文件为空")
                return None
            else:
                print(f"✓ Detection-results文件内容: {dr_content}")

        return test_map_dir


def test_map_calculation():
    """测试mAP计算"""
    print("\n=== 测试mAP计算 ===")

    test_map_dir = create_simple_test_data()
    if test_map_dir is None:
        print("✗ 创建测试数据失败")
        return False

    try:
        # 使用更宽松的参数进行测试
        print("计算mAP...")
        map_value = get_map(
            MINOVERLAP=0.3,  # 降低IOU阈值
            draw_plot=False,
            score_threhold=0.1,  # 降低置信度阈值
            path=test_map_dir
        )

        print(f"✓ mAP计算完成: {map_value}")

        # 检查结果
        if isinstance(map_value, (int, float)):
            print(f"✓ mAP值类型正确")
            if 0 <= map_value <= 1:
                print(f"✓ mAP值在合理范围内: {map_value:.4f}")
            else:
                print(f"⚠ mAP值超出常规范围: {map_value}")
            return True
        else:
            print(f"✗ mAP值类型异常: {type(map_value)}")
            return False

    except Exception as e:
        print(f"✗ mAP计算失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_real_data():
    """检查真实数据"""
    print("\n=== 检查真实数据 ===")

    # 检查目录结构
    required_dirs = [
        'Acupoints_dataset/JPGimage',
        'Acupoints/Annotations',
        'ImageSets/Main'
    ]

    for dir_path in required_dirs:
        if os.path.exists(dir_path):
            file_count = len([f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))])
            print(f"✓ {dir_path} 存在, 包含 {file_count} 个文件")
        else:
            print(f"✗ {dir_path} 不存在")

    # 检查map_out目录
    if os.path.exists('map_out'):
        gt_dir = os.path.join('map_out', 'ground-truth')
        dr_dir = os.path.join('map_out', 'detection-results')

        if os.path.exists(gt_dir) and os.path.exists(dr_dir):
            gt_files = [f for f in os.listdir(gt_dir) if f.endswith('.txt')]
            dr_files = [f for f in os.listdir(dr_dir) if f.endswith('.txt')]

            print(f"✓ map_out目录存在")
            print(f"  - Ground-truth文件: {len(gt_files)} 个")
            print(f"  - Detection-results文件: {len(dr_files)} 个")

            if gt_files and dr_files:
                # 检查文件内容
                with open(os.path.join(gt_dir, gt_files[0]), 'r') as f:
                    content = f.read().strip()
                    if content:
                        print(f"✓ Ground-truth文件有内容")
                    else:
                        print(f"✗ Ground-truth文件为空")

                return True
            else:
                print("✗ map_out目录中没有txt文件")
                return False
        else:
            print("✗ map_out目录结构不完整")
            return False
    else:
        print("✗ map_out目录不存在")
        return False


def main():
    """主函数"""
    print("开始测试mAP计算功能...")

    # 测试mAP计算
    test_success = test_map_calculation()

    # 检查真实数据
    real_data_ok = check_real_data()

    # 输出结果
    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)

    print(f"mAP计算测试: {'✓ 通过' if test_success else '✗ 失败'}")
    print(f"真实数据检查: {'✓ 通过' if real_data_ok else '✗ 失败'}")

    if test_success:
        print("\n🎉 mAP计算功能正常！")
        if real_data_ok:
            print("\n下一步:")
            print("1. 运行您的原始代码生成检测结果")
            print("2. 确保map_mode设置为0或3")
            print("3. 检查map_out目录中的文件")
            print("4. 查看mAP计算结果")
        else:
            print("\n⚠️ 但真实数据目录有问题，请检查目录结构")
    else:
        print("\n⚠️ mAP计算功能有问题，需要进一步调试")


if __name__ == "__main__":
    main()