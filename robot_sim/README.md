# 穴位投影机械臂仿真（robot_sim）

方案：可见光 DLP 微型投影 + 末端相机闭环（投点 → 相机看落点 → 修正投影坐标）。
本目录是上真机之前的全部仿真：Dummy V2 六轴臂建模、场景装配、视觉检测、射线反投影、
投影闭环、遮挡与 RL 跟踪。仿真栈为 MuJoCo 4.0 + Gymnasium + Stable-Baselines3；
照片级渲染与数据增广用 Blender 4.5。

## 目录

```
scripts/   仿真与实验脚本（见下表）
assets/    MuJoCo 场景与网格：cad_arm.xml（冻结臂模型）、scene_final.xml（臂+头+手+D435）
outputs/   精选结果图与 JSON（点位姿态表、反投影、闭环误差、遮挡/RL 曲线帧）
runs/      acupoint_yolo（合成数据训练的 5 点 YOLO-pose）与 RL 最终权重（SAC）
```

## 机械臂模型

- Dummy V2 固件正运动学不是标准 DH：
  `P = R0*(D_BASE,-L_BASE,0) + R02*(L_ARM,0,0) + R03*(-D_ELBOW,0,L_FOREARM) + R06*(0,0,L_WRIST)`，
  home = `[0,-90,90,0,0,0]`，J4/J5/J6 共点球腕，臂展约 0.382 m。
  `validate_dummy_fk.py` 逐行移植固件 SolveFK 并与 MuJoCo 对照（误差 ~3.8e-16）。
- 视觉用模型不直接采用固件 DH：从 Unity 导出的 CAD 网格实测 6 个关节的轴线与轴心
  （接触面法向协方差最小特征向量 + 圆拟合），冻结为 `assets/cad_arm.xml`
  （由 `fit_joint_axes.py` + `build_cad_arm.py` 生成，6 关节 12 geom）。
  验收标准：转关节后相邻零件最小距离变化 < 0.1 mm（实测 0.02–0.09 mm）。
- 人头为 Lee Perry-Smith 扫描头（带耳），人手为 Blender Studio 基网格，均为 CC0/公开示例资产。
  `assets/mujoco_menagerie-main`（2 GB 上游模型库）未随仓库上传，需要时从
  `google-deepmind/mujoco_menagerie` 获取。

## 已跑通流程

1. 观察位姿 IK → MuJoCo 导出 OBJ + 相机/投影仪参数（`export_scene_obj.py`）
2. Blender 照片级渲染（`blender_render.py`）
3. 部署模型检测（`detect_render.py`，调用穴位识别网页版的推理服务）
4. 射线反投影到 3D（`backproject.py`）→ 投影仪像素 + 遮挡判断
5. 闭环修正（`closed_loop.py`）：加 1.5°/4 mm 标定误差，初值 9–20 mm，
   3 次迭代收敛到 0.01–0.92 mm（`outputs/closed_loop.json`）
6. 视觉伺服与学习跟踪：`track_acupoints.py`、`moving_target.py`、`multi_acupoint.py`、
   `occlusion_servo.py`（基线）与 `occlusion_rl.py`（SAC 重捕获）、`eval_occl.py`、`eval_rl.py`
7. 真实模型闭环：`real_loop.py`、`real_sequence.py`（Blender 渲染 → 面部/手部检测 → 臂修正）

`outputs/acupoint_poses.csv/.json` 为逐个穴位的机械臂 6 关节位姿表
（面部 12 点 + 3 个命名穴位 + 手背 5 点，共 19 行；mm / z-up / 基座原点，q1–q6 为度；
最小二乘 IK + 多初值 + standoff 扫描，残差如实记录，最大约 6 mm）。`outputs/pose_sheet.png`
是对应的姿态总览。

## 运行说明

脚本保留原始本地工作路径（如 `Y:/acupoint_rl`、Blender 路径、检测服务解释器路径）。
换机器运行时需要按实际位置修改各脚本顶部的 `ROOT` / `BLENDER` / `PY_WEB` 常量，
并安装 mujoco、gymnasium、stable-baselines3、trimesh、ultralytics 等依赖。
`detect_render.py` 依赖识别服务的 `server/inference.py` 与模型权重（见主仓库说明）。

## 已知限制

- 手背三点检测置信度 0.75–0.86，掌心两点偏弱（0.12–0.16），待微调；
- MuJoCo 自带的粗渲染无法提供检测所需画质，检测环节必须走 Blender 渲染；
- 真机标定（投影仪内参、手眼）尚未做，闭环只在仿真中标定误差下验证。
