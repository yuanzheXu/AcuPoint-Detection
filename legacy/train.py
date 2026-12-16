import datetime
import os
from functools import partial

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from torch.utils.data import DataLoader

from nets.frcnn import FasterRCNN
from nets.frcnn_training import (FasterRCNNTrainer, get_lr_scheduler,
                                 set_optimizer_lr, weights_init)
from utils.callbacks import EvalCallback, LossHistory
from utils.dataloader import FRCNNDataset, frcnn_dataset_collate
from utils.utils import (get_classes, seed_everything, show_config,
                         worker_init_fn)
from utils.utils_fit import fit_one_epoch

if __name__ == "__main__":
    # -------------------------------#
    #   是否使用Cuda
    #   没有GPU可以设置成False
    # -------------------------------#
    Cuda = True
    # ----------------------------------------------#
    #   Seed    用于固定随机种子
    #           使得每次独立训练都可以获得一样的结果
    # ----------------------------------------------#
    seed = 11
    # ---------------------------------------------------------------------#
    #   train_gpu   训练用到的GPU
    #               默认为第一张卡、双卡为[0, 1]、三卡为[0, 1, 2]
    # ---------------------------------------------------------------------#
    train_gpu = [0]
    # ---------------------------------------------------------------------#
    #   fp16        是否使用混合精度训练
    #               可减少约一半的显存、需要pytorch1.7.1以上
    # ---------------------------------------------------------------------#
    fp16 = False
    # ---------------------------------------------------------------------#
    #   classes_path    指向model_data下的txt，与自己训练的数据集相关
    # ---------------------------------------------------------------------#
    classes_path = 'model_data/classes.txt'
    # ----------------------------------------------------------------------------------------------------------------------------#
    #   权值文件路径设置
    # ----------------------------------------------------------------------------------------------------------------------------#
    model_path = 'model_data/voc_weights_resnet.pth'
    # ------------------------------------------------------#
    #   input_shape     输入的shape大小
    # ------------------------------------------------------#
    input_shape = [600, 600]
    # ---------------------------------------------#
    #   主干网络选择
    # ---------------------------------------------#
    backbone = "resnet50"
    # ----------------------------------------------------------------------------------------------------------------------------#
    #   是否使用主干网络的预训练权重
    # ----------------------------------------------------------------------------------------------------------------------------#
    pretrained = False
    # ------------------------------------------------------------------------#
    #   先验框大小设置
    # ------------------------------------------------------------------------#
    anchors_size = [8, 16, 32]

    # ------------------------------------------------------------------#
    #   冻结阶段训练参数
    # ------------------------------------------------------------------#
    Init_Epoch = 0
    Freeze_Epoch = 20  # 减少冻结阶段epoch，加快训练
    Freeze_batch_size = 2  # 适合多数显卡的batch_size
    # ------------------------------------------------------------------#
    #   解冻阶段训练参数
    # ------------------------------------------------------------------#
    UnFreeze_Epoch = 200
    Unfreeze_batch_size = 1  # 解冻后显存需求大，减小batch_size
    # ------------------------------------------------------------------#
    #   是否进行冻结训练
    # ------------------------------------------------------------------#
    Freeze_Train = True

    # ------------------------------------------------------------------#
    #   学习率相关参数
    # ------------------------------------------------------------------#
    Init_lr = 1e-4
    Min_lr = Init_lr * 0.01
    optimizer_type = "adam"
    momentum = 0.9
    weight_decay = 0
    lr_decay_type = 'cos'
    # ------------------------------------------------------------------#
    #   模型保存相关参数
    # ------------------------------------------------------------------#
    save_period = 5
    save_dir = 'logs'
    # ------------------------------------------------------------------#
    #   评估相关参数
    # ------------------------------------------------------------------#
    eval_flag = True
    eval_period = 5
    # ------------------------------------------------------------------#
    #   数据加载相关参数
    #   根据CPU核心数调整，避免内存溢出
    # ------------------------------------------------------------------#
    num_workers = 0  # Windows系统建议设置为0，避免多线程问题

    # ----------------------------------------------------#
    #   数据集索引文件路径（已适配你的Acupoints_dataset）
    # ----------------------------------------------------#
    train_annotation_path = 'Acupoints_dataset_train.txt'
    val_annotation_path = 'Acupoints_dataset_val.txt'

    # ----------------------------------------------------#
    #   检查文件是否存在
    # ----------------------------------------------------#
    for path in [train_annotation_path, val_annotation_path, classes_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"找不到文件: {path}，请检查路径是否正确")

    # ----------------------------------------------------#
    #   获取classes和类别数量
    # ----------------------------------------------------#
    class_names, num_classes = get_classes(classes_path)
    print(f"已加载类别: {class_names}，共 {num_classes} 个类别")

    # ------------------------------------------------------#
    #   设置用到的显卡
    # ------------------------------------------------------#
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join(str(x) for x in train_gpu)
    ngpus_per_node = len(train_gpu)
    print(f'使用的GPU数量: {ngpus_per_node}')
    seed_everything(seed)

    # ------------------------------------------------------#
    #   创建模型
    # ------------------------------------------------------#
    model = FasterRCNN(num_classes, anchor_scales=anchors_size, backbone=backbone, pretrained=pretrained)
    if not pretrained:
        weights_init(model)

    # ------------------------------------------------------#
    #   加载预训练权重
    # ------------------------------------------------------#
    if model_path != '':
        if os.path.exists(model_path):
            print(f'加载权重文件: {model_path}')
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model_dict = model.state_dict()
            pretrained_dict = torch.load(model_path, map_location=device)

            # 过滤不匹配的权重
            loadable_dict = {k: v for k, v in pretrained_dict.items() if
                             k in model_dict and model_dict[k].shape == v.shape}

            model_dict.update(loadable_dict)
            model.load_state_dict(model_dict)

            # 打印加载信息
            print(f"成功加载 {len(loadable_dict)} 个权重参数")
            miss_keys = [k for k in model_dict.keys() if k not in loadable_dict]
            if miss_keys:
                print(f"未加载的权重参数 (正常现象): {len(miss_keys)} 个")
        else:
            raise FileNotFoundError(f"权重文件不存在: {model_path}")

    # ----------------------#
    #   记录Loss
    # ----------------------#
    time_str = datetime.datetime.strftime(datetime.datetime.now(), '%Y_%m_%d_%H_%M_%S')
    log_dir = os.path.join(save_dir, "loss_" + str(time_str))
    os.makedirs(log_dir, exist_ok=True)  # 确保日志目录存在
    loss_history = LossHistory(log_dir, model, input_shape=input_shape)

    # ------------------------------------------------------------------#
    #   混合精度训练设置
    # ------------------------------------------------------------------#
    if fp16:
        try:
            from torch.cuda.amp import GradScaler as GradScaler

            scaler = GradScaler()
        except:
            print("你的PyTorch版本不支持fp16，自动禁用")
            fp16 = False
            scaler = None
    else:
        scaler = None

    # ------------------------------------------------------#
    #   模型并行化设置
    # ------------------------------------------------------#
    model_train = model.train()
    if Cuda:
        model_train = torch.nn.DataParallel(model_train)
        cudnn.benchmark = True
        model_train = model_train.cuda()

    # ---------------------------#
    #   读取数据集对应的txt
    # ---------------------------#
    with open(train_annotation_path, encoding='utf-8') as f:
        train_lines = f.readlines()
    with open(val_annotation_path, encoding='utf-8') as f:
        val_lines = f.readlines()
    num_train = len(train_lines)
    num_val = len(val_lines)
    print(f"训练集样本数: {num_train}，验证集样本数: {num_val}")

    # ------------------------------------------------------#
    #   显示配置信息
    # ------------------------------------------------------#
    show_config(
        classes_path=classes_path, model_path=model_path, input_shape=input_shape,
        Init_Epoch=Init_Epoch, Freeze_Epoch=Freeze_Epoch, UnFreeze_Epoch=UnFreeze_Epoch,
        Freeze_batch_size=Freeze_batch_size, Unfreeze_batch_size=Unfreeze_batch_size, Freeze_Train=Freeze_Train,
        Init_lr=Init_lr, Min_lr=Min_lr, optimizer_type=optimizer_type, momentum=momentum, lr_decay_type=lr_decay_type,
        save_period=save_period, save_dir=save_dir, num_workers=num_workers, num_train=num_train, num_val=num_val
    )

    # ------------------------------------------------------#
    #   检查训练配置
    # ------------------------------------------------------#
    wanted_step = 5e4 if optimizer_type == "sgd" else 1.5e4
    total_step = num_train // Unfreeze_batch_size * UnFreeze_Epoch
    if total_step <= wanted_step and num_train > 0:
        wanted_epoch = max(wanted_step // (num_train // Unfreeze_batch_size) + 1, UnFreeze_Epoch)
        print(f"\n[提示] 建议将总训练世代调整为 {wanted_epoch} 以获得更好的训练效果")

    # ------------------------------------------------------#
    #   开始训练
    # ------------------------------------------------------#
    if True:
        UnFreeze_flag = False
        # ------------------------------------#
        #   冻结一定部分训练
        # ------------------------------------#
        if Freeze_Train:
            for param in model.extractor.parameters():
                param.requires_grad = False
        # ------------------------------------#
        #   冻结bn层
        # ------------------------------------#
        model.freeze_bn()

        # -------------------------------------------------------------------#
        #   设置batch_size
        # -------------------------------------------------------------------#
        batch_size = Freeze_batch_size if Freeze_Train else Unfreeze_batch_size

        # -------------------------------------------------------------------#
        #   自适应调整学习率
        # -------------------------------------------------------------------#
        nbs = 16
        lr_limit_max = 1e-4 if optimizer_type == 'adam' else 5e-2
        lr_limit_min = 1e-4 if optimizer_type == 'adam' else 5e-4
        Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
        Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)

        # ---------------------------------------#
        #   选择优化器
        # ---------------------------------------#
        optimizer = {
            'adam': optim.Adam(model.parameters(), Init_lr_fit, betas=(momentum, 0.999), weight_decay=weight_decay),
            'sgd': optim.SGD(model.parameters(), Init_lr_fit, momentum=momentum, nesterov=True,
                             weight_decay=weight_decay)
        }[optimizer_type]

        # ---------------------------------------#
        #   获得学习率下降的公式
        # ---------------------------------------#
        lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

        # ---------------------------------------#
        #   判断每一个世代的长度
        # ---------------------------------------#
        epoch_step = num_train // batch_size
        epoch_step_val = num_val // batch_size

        if epoch_step == 0 or epoch_step_val == 0:
            raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

        # ---------------------------------------#
        #   创建数据加载器
        # ---------------------------------------#
        train_dataset = FRCNNDataset(train_lines, input_shape, train=True)
        val_dataset = FRCNNDataset(val_lines, input_shape, train=False)

        gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                         drop_last=True, collate_fn=frcnn_dataset_collate,
                         worker_init_fn=partial(worker_init_fn, rank=0, seed=seed))
        gen_val = DataLoader(val_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers, pin_memory=True,
                             drop_last=True, collate_fn=frcnn_dataset_collate,
                             worker_init_fn=partial(worker_init_fn, rank=0, seed=seed))

        # ---------------------------------------#
        #   训练工具初始化
        # ---------------------------------------#
        train_util = FasterRCNNTrainer(model_train, optimizer)
        eval_callback = EvalCallback(model_train, input_shape, class_names, num_classes, val_lines, log_dir, Cuda,
                                     eval_flag=eval_flag, period=eval_period)

        # ---------------------------------------#
        #   开始模型训练
        # ---------------------------------------#
        print("\n开始训练...")
        for epoch in range(Init_Epoch, UnFreeze_Epoch):
            # ---------------------------------------#
            #   解冻阶段
            # ---------------------------------------#
            if epoch >= Freeze_Epoch and not UnFreeze_flag and Freeze_Train:
                batch_size = Unfreeze_batch_size

                # -------------------------------------------------------------------#
                #   自适应调整学习率
                # -------------------------------------------------------------------#
                nbs = 16
                lr_limit_max = 1e-4 if optimizer_type == 'adam' else 5e-2
                lr_limit_min = 1e-4 if optimizer_type == 'adam' else 5e-4
                Init_lr_fit = min(max(batch_size / nbs * Init_lr, lr_limit_min), lr_limit_max)
                Min_lr_fit = min(max(batch_size / nbs * Min_lr, lr_limit_min * 1e-2), lr_limit_max * 1e-2)
                lr_scheduler_func = get_lr_scheduler(lr_decay_type, Init_lr_fit, Min_lr_fit, UnFreeze_Epoch)

                # ------------------------------------#
                #   解冻主干网络
                # ------------------------------------#
                for param in model.extractor.parameters():
                    param.requires_grad = True
                model.freeze_bn()

                # ------------------------------------#
                #   重新计算步数
                # ------------------------------------#
                epoch_step = num_train // batch_size
                epoch_step_val = num_val // batch_size

                if epoch_step == 0 or epoch_step_val == 0:
                    raise ValueError("数据集过小，无法继续进行训练，请扩充数据集。")

                # ------------------------------------#
                #   重新创建数据加载器
                # ------------------------------------#
                gen = DataLoader(train_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers,
                                 pin_memory=True, drop_last=True, collate_fn=frcnn_dataset_collate,
                                 worker_init_fn=partial(worker_init_fn, rank=0, seed=seed))
                gen_val = DataLoader(val_dataset, shuffle=True, batch_size=batch_size, num_workers=num_workers,
                                     pin_memory=True, drop_last=True, collate_fn=frcnn_dataset_collate,
                                     worker_init_fn=partial(worker_init_fn, rank=0, seed=seed))

                UnFreeze_flag = True
                print("已进入解冻训练阶段")

            # ---------------------------------------#
            #   设置学习率
            # ---------------------------------------#
            set_optimizer_lr(optimizer, lr_scheduler_func, epoch)

            # ---------------------------------------#
            #   训练一个世代
            # ---------------------------------------#
            fit_one_epoch(model, train_util, loss_history, eval_callback, optimizer, epoch, epoch_step, epoch_step_val,
                          gen, gen_val, UnFreeze_Epoch, Cuda, fp16, scaler, save_period, save_dir)

        loss_history.writer.close()
