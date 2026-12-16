# 穴位视觉 · Acupoint Vision

独立新建的穴位识别网页，与舌诊站点互不共用页面或代码。站点分为首页、用户端、管理平台三层；用户端上传手部、面部或耳部照片，模型返回穴位坐标与逐点置信度；管理平台集中查看推理服务、16 模型基准实验室、数据集与系统信息。

> 仓库版说明：模型权重（`models/`）、虚拟环境（`venv/`）、证书私钥（`certs/`）、账户文件（`server/users.json`、`server/session_secret`）、训练日志与运行截图均未随仓库提供。首次启动会自动生成账户文件；运行 `python server/make_cert.py` 会重新生成 `certs/` 下的本地 CA 与服务器证书；公网隧道用的 `tools/cloudflared.exe` 需从 Cloudflare 官方下载放到 `tools/`。权重放置路径见「模型」一节。

## 启动

双击 `start.bat`，浏览器打开 <http://127.0.0.1:8000>。

首次使用先双击 `install.bat`。环境为 `venv --system-site-packages`，继承本机 Anaconda 的 PyTorch，额外安装 ultralytics、timm、fastapi、uvicorn。

手动启动：

```bat
venv\Scripts\python.exe server\app.py
```

## 站点结构

| 入口 | 地址 | 内容 |
|---|---|---|
| 首页 | `/#/home` 或 `/` | 站点介绍与三种部位入口；未登录可浏览 |
| 登录 | `/#/login` | 用户名 / 密码登录 |
| 用户端 | `/user` → `/#/user/demo` | 图片识别、实时识别、穴位说明、技术信息；需登录 |
| 管理平台 | `/admin` → `/#/admin/overview` | 服务状态、基准评测、数据集、方法、系统信息；需管理员 |
| 账户 | `/#/account` | 查看角色、修改密码 |

- 用户端：先选部位，再上传、拍照或取测试样张。图中点位带编号、名称与置信度百分比；右侧列出该部位全部点位（含低于阈值的点），并按置信度排序。
- 管理平台：本机管理控制台，只有 `admin` 角色可进；普通用户登录后入口隐藏。
- 用户端主界面不显示模型类型、传输细节、CA/二维码和调试按钮；这些内容集中到「技术信息」页（`/#/user/tech`），需要的人自己点进去看。
- 页面通过顶部一级导航与二级页签切换，深层内容不铺在首页。

## 登录与权限

- 首次启动会在 `server/` 下生成 `users.json`（PBKDF2 密码哈希）与 `session_secret`（会话签名密钥）。默认演示账号：`user / user123`（普通用户）、`admin / admin123`（管理员）。这两个文件不入库，请勿提交真实密码或密钥。
- 登录后可在「账户」页修改密码；密码修改会立即使其他设备上的旧会话失效。公网演示前请先改掉默认密码。
- 会话是 HMAC 签名的 HttpOnly Cookie，有效期 12 小时；经 Cloudflare 隧道访问时自动加 `Secure`。
- 后端同时校验：`/api/predict`、`/ws/predict` 未登录返回 401 / WebSocket 4401；页面路由在前端也会拦截。
- 账号管理就是直接编辑 `server/users.json`（角色字段 `role`: `user` 或 `admin`），改完重启服务。忘记密码时删除 `server/users.json` 并重启，会重新生成两个默认账号（已有密码会丢失）。

## 置信度

- 画布标记上的百分比即该点的模型输出分数；编号与右侧列表一一对应。
- 分级：高 ≥ 0.80，中 0.50–0.80，低 < 0.50。阈值可在「显示设置」中调整；低于阈值的点默认仍列在右侧，但会变淡，并提示「低于当前阈值，图中未显示」。
- 面部与耳部的分数为同图内相对值，不是校准概率；手部为关键点预测头输出。详情面板与系统信息页均有说明。
- 实时识别在 HUD 中显示可见点的平均置信度；每个标签后附该点分数。一次只识别一个部位，用顶部页签切换手 / 面 / 耳。


## 实时摄像头（手机）

- 桌面 / 本机：双击 `start.bat`，打开 <http://127.0.0.1:8000/#/user/live>，点「开启摄像头」。localhost 属于安全上下文，摄像头可直接用。
- 手机：双击 `start_lan.bat`，服务会以 HTTPS 在 8443 端口启动（绑定 0.0.0.0），控制台会打印 `https://<局域网IP>:8443`。手机与电脑连同一 Wi‑Fi，直接打开控制台打印的地址（用户端页面不再放二维码）。
  - 首次会提示证书不受信任，选择继续访问。
  - 若浏览器仍拦截摄像头，安装 `certs/ca.crt`（浏览器打开 `/ca.crt` 下载，或直接用文件）后重启浏览器：Android 在「设置 → 安全 → 加密与凭据 → 安装证书」；iOS 安装描述文件后在「关于本机 → 证书信任设置」里启用完全信任。
  - Windows 防火墙若拦截，需要允许 Python 的专用网络入站，或管理员执行：`netsh advfirewall firewall add rule name="Acupoint 8443" dir=in action=allow protocol=TCP localport=8443`
- 实时链路：浏览器 `getUserMedia` → ≤640 px JPEG 帧 → WebSocket `/ws/predict` → 服务端模型 → 归一化点位覆盖在视频上。一次只跑一个部位的模型。手部约 8–10 fps，面部约 3–5 fps，耳部约 6–10 fps（本机实测假摄像头 640×360 约 6.9 fps，取决于 GPU 和手机网络）。实时画面按视频帧刷新，点位只做位置低通 + 1.3 秒保持/淡出，单帧漏检不会立即消失。
- **取景距离**：模型是在“主体填满画面”的样张上训练的，主体太小时检测头根本看不到。手部同时跑整图 960、整图 320 与“960 框裁切后 320”三个候选，按框分 × 前 3 个关键点均分取最可信的一个，手机上 30% 画面大小也能稳定出点；耳部同理（960 找小耳 / 320 找回大耳，取更可信的框）。主体仍太远时用「放大 1×/2×/3×」按钮：只裁画面中心送模型，画面显示与推理区域完全一致，坐标不会错位。
- 按各模型自己的检测分数过滤（手 0.03 / 面 0.10 / 耳 0.03），单点还有置信度门槛（手 0.12 / 面 0.30 / 耳 0.25），低分误检不会再画到画面上。手背照只显示 TE3/LI4/LI5，手心照只显示 LU10/HT7；被遮挡的穴位模型给分接近 0，不会画出来。
- 不经过公网隧道；帧只在局域网内传输。若需要外网访问，见下一节。

## 公网访问（手机流量 / 外网调试）

局域网地址只在家里 Wi‑Fi 有效；需要手机用流量访问、或给外部的人看，用 Cloudflare Quick Tunnel：

```bat
start.bat          :: 先让服务在 127.0.0.1:8000 跑起来
start_tunnel.bat   :: 再建隧道，窗口里会打印公网地址
stop_tunnel.bat    :: 用完停掉
```

- 公网地址形如 `https://<随机词>.trycloudflare.com`，同时写入 `tunnel_url.txt`，手机浏览器直接打开。
- 出门链路是 HTTPS，摄像头、`/ws/predict` 实时推流都可用（前端按 `location.protocol` 自动切 `wss://`）。
- 反向代理会带 `X-Forwarded-Proto`，`/api/network` 返回的 `current` 因此是 `https://…`。
- 隧道客户端是 `tools/cloudflared.exe`（Cloudflare 官方，2026.11.1），无需注册账号；日志写到 `tunnel.log`。
- Quick Tunnel 每次重启换一个随机域名；随机域名可能被墙或被运营商限速，打不开时重跑 `start_tunnel.bat` 换一个。
- 页面和推理接口需要登录（见「登录与权限」）；首页、登录页与静态资产对未登录访客公开。公网演示前务必修改默认密码，调试完请 `stop_tunnel.bat`。

## 目录

```
web/                前端（原生 HTML/CSS/JS，无外部依赖）
  index.html        首页 / 用户端 / 管理平台三个页面区
  css/style.css     基础版式与工作台
  css/areas.css     三层导航、门户卡片、置信度、管理控制台
  js/data.js        数据加载、引擎状态
  js/charts.js      SVG 排名图、散点图、逐穴位热图
  js/demo.js        图像载入、编号点位、置信度列表、Canvas 缩放/拖动、导出、摄像头
  js/live.js        实时 WebSocket、点位平滑、逐点置信度叠加
  js/app.js         路由、首页、用户指引、管理概览、基准/数据集页、弹窗
  data/             benchmark.json / points.json / samples.json
  assets/samples/   测试集样张（白边已自动裁切）
server/
  app.py            FastAPI 服务与静态托管；/user、/admin 入口跳转
  inference.py      三部位模型适配器
  ear_model.py      ViT-S/16 + 反卷积热图头
models/             部署权重（不入库，需自行放置，见「模型」）
train/              复训脚本与配置（日志、runs/ 不入库）
tools/              隧道、摄像头与诊断辅助脚本（cloudflared.exe 需自行下载）
```

## 模型

部署权重需放到 `models/` 下，文件名与 `server/inference.py` 中的 `MODEL_INFO` 对应：

```
models/hand_yolo11n.pt          # 手部 YOLO11n-pose
models/face_keypointrcnn.pt     # 面部 Keypoint R-CNN
models/ear_vitpose_s.pt         # 耳部 ViT-S/16 热图模型
models/ear_detector.pt          # 耳部检测器
```

| 部位 | 页面展示的选择 | 在线演示权重 |
|---|---|---|
| 手部 | YOLO11-pose（帧组划分 PCK@0.05 0.9170；严格跨会话 0.4916） | YOLO11n-pose，本机复训 80 epoch |
| 面部 | Faster R-CNN（PCK@0.05 0.8267） | Keypoint R-CNN（Faster R-CNN + 关键点头），COCO 预训练微调 |
| 耳部 | ViTPose-S（PCK@0.05 0.9383） | ViT-S/16 + 4 倍反卷积热图头，ImageNet 预训练微调 |

在线权重按论文流程在本机复训，**不是**基准实验的原始 checkpoint；基准表中的数字来自 `benchmark/results_all.csv`（3 个随机种子均值），完整基准与实验代码见仓库根目录 `benchmark/`。本机复训权重的测试集自评（PCK@0.05）：手部 0.665、面部 0.857、耳部 0.865（耳部为检测框 + 热图端到端）。

### 手部数字口径

- 0.9814 是 **Swin-T** 在帧组划分下的 PCK@0.05，不是 YOLO11-pose。
- YOLO11-pose 同口径为 **0.9170**；官方划分 0.9537；严格跨会话 **0.4916**。
- 站点所有数字由 `benchmark/results_all.csv` 重算，基准页可切换三种划分核对。

## 数据

- 手部：<https://github.com/fly199123/hand_acupuncture_points_dataset>
  1,717 张，5 点（TE3 中渚、LI4 合谷、LI5 阳溪、LU10 鱼际、HT7 神门）。
- 面/耳：<https://github.com/CS688/Acupuncture_points_datasets_face_and_ear>
  面部 211 张 12 点；耳部 210 张 13 点。

划分口径：帧组划分 70/10/20（aHash 去重后整组），手部另有严格跨会话测试。官方划分仅作泄漏对照。

面部与耳部点位名称沿用数据集编号（F01–F12、E01–E13），尚未与标准经穴名一一对应。

## 重新生成数据与样张

```bat
venv\Scripts\python.exe train\build_assets.py
```

需要 `benchmark/results_all.csv`、`benchmark/RESULTS.md` 与 `datasets/yolo/*/pose` 图像（脚本顶部 `ROOT` / `OUT` 为原项目本地路径，运行前需按实际位置修改）。

## 训练脚本

```bat
venv\Scripts\python.exe train\eval_hand.py
venv\Scripts\python.exe train\train_ear.py
venv\Scripts\python.exe train\train_face.py
```

## 使用边界

结果用于教学、科研与辅助定位，不构成诊断或治疗建议。临床取穴与针刺应由执业医师完成。
