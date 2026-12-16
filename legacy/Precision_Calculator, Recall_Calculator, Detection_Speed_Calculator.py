import torch
import time
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt


class FasterRCNNEvaluator:
    def __init__(self, model, device, iou_threshold=0.5, score_threshold=0.5):
        self.model = model
        self.device = device
        self.iou_threshold = iou_threshold
        self.score_threshold = score_threshold
        self.reset_metrics()

    def reset_metrics(self):
        """重置所有评估指标"""
        self.all_results = []
        self.inference_times = []
        self.metrics_history = {
            'precision': [], 'recall': [], 'f1_score': [],
            'fps': [], 'epoch': [], 'avg_inference_time': []
        }

    def calculate_iou(self, box1, box2):
        """计算两个边界框的IoU"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0

    def evaluate_dataset(self, dataloader, score_threshold=None):
        """
        评估整个数据集

        Args:
            dataloader: 数据加载器
            score_threshold: 置信度阈值，如果为None则使用初始化时的阈值

        Returns:
            dict: 包含所有评估指标的字典
        """
        if score_threshold is not None:
            self.score_threshold = score_threshold

        self.model.eval()
        self.all_results = []  # 重置结果
        self.inference_times = []  # 重置时间记录

        print("开始评估数据集...")

        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(dataloader):
                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

                # 测量推理时间
                start_time = time.time()
                predictions = self.model(images)
                inference_time = time.time() - start_time
                self.inference_times.append(inference_time)

                # 处理每个预测结果
                batch_results = self._process_batch(predictions, targets)
                self.all_results.extend(batch_results)

                if (batch_idx + 1) % 10 == 0:
                    print(f'已处理批次 {batch_idx + 1}/{len(dataloader)}')

        # 计算最终指标
        final_metrics = self._calculate_final_metrics()
        return final_metrics

    def _process_batch(self, predictions, targets):
        """处理单个batch的预测结果"""
        batch_results = []

        for pred, target in zip(predictions, targets):
            # 转换预测结果格式
            pred_boxes = pred['boxes'].cpu().numpy()
            pred_scores = pred['scores'].cpu().numpy()
            pred_labels = pred['labels'].cpu().numpy()

            # 过滤低置信度预测
            keep_indices = pred_scores >= self.score_threshold
            pred_boxes = pred_boxes[keep_indices]
            pred_scores = pred_scores[keep_indices]
            pred_labels = pred_labels[keep_indices]

            # 转换真实标签格式
            target_boxes = target['boxes'].cpu().numpy()
            target_labels = target['labels'].cpu().numpy()

            batch_results.append({
                'pred_boxes': pred_boxes,
                'pred_scores': pred_scores,
                'pred_labels': pred_labels,
                'target_boxes': target_boxes,
                'target_labels': target_labels
            })

        return batch_results

    def _calculate_final_metrics(self):
        """计算最终的评估指标"""
        if not self.all_results:
            return {
                'precision': 0.0, 'recall': 0.0, 'f1_score': 0.0,
                'fps': 0.0, 'avg_inference_time': 0.0, 'total_samples': 0
            }

        # 计算精确率和召回率
        all_tp, all_fp, all_fn = 0, 0, 0

        for result in self.all_results:
            pred_boxes = result['pred_boxes']
            target_boxes = result['target_boxes']

            matched_targets = set()

            # 匹配预测框和真实框
            for pred_box in pred_boxes:
                best_iou = 0
                best_target_idx = -1

                for j, target_box in enumerate(target_boxes):
                    if j in matched_targets:
                        continue

                    iou = self.calculate_iou(pred_box, target_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_target_idx = j

                if best_iou >= self.iou_threshold:
                    all_tp += 1
                    matched_targets.add(best_target_idx)
                else:
                    all_fp += 1

            all_fn += len(target_boxes) - len(matched_targets)

        # 计算指标
        precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0
        recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        # 计算检测速度
        avg_time = np.mean(self.inference_times) if self.inference_times else 0
        fps = 1.0 / avg_time if avg_time > 0 else 0

        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score,
            'fps': fps,
            'avg_inference_time': avg_time,
            'total_samples': len(self.all_results)
        }

    def real_time_detect(self, image):
        """
        单张图片实时检测

        Args:
            image: 输入图像张量

        Returns:
            dict: 包含预测结果和性能指标的字典
        """
        self.model.eval()

        start_time = time.time()
        with torch.no_grad():
            prediction = self.model([image.to(self.device)])
        inference_time = time.time() - start_time

        return {
            'prediction': prediction[0],
            'inference_time': inference_time,
            'fps': 1.0 / inference_time
        }

    def update_training_history(self, epoch, metrics):
        """更新训练历史记录"""
        self.metrics_history['precision'].append(metrics['precision'])
        self.metrics_history['recall'].append(metrics['recall'])
        self.metrics_history['f1_score'].append(metrics['f1_score'])
        self.metrics_history['fps'].append(metrics['fps'])
        self.metrics_history['avg_inference_time'].append(metrics['avg_inference_time'])
        self.metrics_history['epoch'].append(epoch)

    def plot_metrics(self, save_path=None):
        """绘制训练指标图表"""
        if not self.metrics_history['epoch']:
            print("没有训练历史数据可绘制")
            return

        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 8))

        epochs = self.metrics_history['epoch']

        # 精确率和召回率
        ax1.plot(epochs, self.metrics_history['precision'], 'b-', label='Precision', linewidth=2)
        ax1.plot(epochs, self.metrics_history['recall'], 'r-', label='Recall', linewidth=2)
        ax1.set_title('Precision & Recall', fontsize=12)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Score')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # F1分数
        ax2.plot(epochs, self.metrics_history['f1_score'], 'g-', label='F1-Score', linewidth=2)
        ax2.set_title('F1-Score', fontsize=12)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # FPS
        ax3.plot(epochs, self.metrics_history['fps'], 'purple', label='FPS', linewidth=2)
        ax3.set_title('Detection Speed (FPS)', fontsize=12)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('FPS')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 推理时间
        ax4.plot(epochs, self.metrics_history['avg_inference_time'], 'orange', label='Inference Time', linewidth=2)
        ax4.set_title('Average Inference Time', fontsize=12)
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Seconds')
        ax4.legend()
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存到: {save_path}")

        plt.show()

    def print_metrics(self, metrics):
        """打印评估指标"""
        print("\n" + "=" * 50)
        print("模型评估结果")
        print("=" * 50)
        print(f"精确率 (Precision): {metrics['precision']:.4f}")
        print(f"召回率 (Recall):    {metrics['recall']:.4f}")
        print(f"F1分数:            {metrics['f1_score']:.4f}")
        print(f"检测速度 (FPS):    {metrics['fps']:.2f}")
        print(f"平均推理时间:      {metrics['avg_inference_time']:.4f}s")
        print(f"总样本数:          {metrics['total_samples']}")
        print("=" * 50)