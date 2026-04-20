import cv2
import torch
from torchvision.models.detection import fasterrcnn_resnet50_fpn
# 读取自定义类别列表（从cls_classes.txt中读取）
with open("model_data/cls_classes.txt", "r") as f:
    CLS_CLASSES = [line.strip() for line in f.readlines()]
# 加载自定义训练的权重（替换为你的权重路径）
model = fasterrcnn_resnet50_fpn(pretrained=False)  # 不加载预训练，改为加载自定义权重
model.load_state_dict(torch.load("model_data/voc_weights_resnet.pth"))  # 替换为你的权重文件路径
model.eval()  # 切换到推理模式
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动选择设备（GPU/CPU）
model.to(device)
video_path = "imagetest/test2.mp4"  # 你的输入视频路径（如项目内视频，直接写文件名）
cap = cv2.VideoCapture(video_path)  # 打开视频
# 获取视频参数（用于合成输出视频）
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# 创建视频写入器（输出为MP4格式）
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("imagetest/output_video.mp4", fourcc, fps, (width, height))
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break  # 视频读取完毕，退出循环
    # 图像预处理：转为RGB、归一化、调整维度并送入设备
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor_frame = torch.tensor(frame_rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
    tensor_frame = tensor_frame.unsqueeze(0).to(device)
    # 模型推理（关闭梯度计算加速）
    with torch.no_grad():
        predictions = model(tensor_frame)
    # 筛选有效检测结果（置信度>0.5）
    boxes = predictions[0]['boxes'].cpu().numpy()
    labels = predictions[0]['labels'].cpu().numpy()
    scores = predictions[0]['scores'].cpu().numpy()
    # 绘制检测框与类别名称
    for box, label, score in zip(boxes, labels, scores):
        if score > 0.5:  # 只显示高置信度结果
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 画绿色检测框
            # 写类别名称和置信度
            label_name = CLS_CLASSES[label - 1]  # 注意：自定义模型标签可能从1开始，需减1匹配列表索引
            text = f"{label_name}: {score:.2f}"
            cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 2)  # 黑色描边
            cv2.putText(frame, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)  # 白色文字

    # 将带检测框的帧写入输出视频
    out.write(frame)

# 释放资源
cap.release()
out.release()
cv2.destroyAllWindows()
print("自定义模型视频检测完成！")
