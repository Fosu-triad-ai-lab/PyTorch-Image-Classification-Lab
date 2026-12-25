# 实验4：基于图像数据的产品缺陷预测建模

> 状态：**代码、五组对比实验、评估、论文与答辩材料全部完成**（2026-12-01，结果全部落盘并入库）。
> 大纲：面向数学建模竞赛的 AI 建模与求解实战，12 学时，3 人组，综合性。
> 结果数字以 `logs/`、`figures/` 为准；论文见 `docs/实验4建模论文.md`，答辩材料见 `docs/实验4答辩须知.md`。

## 一、选题

**基于图像数据的产品缺陷预测建模**（大纲原文点名的方向之一）。

选用 **Severstal 钢板表面缺陷数据集**（Kaggle 2019 真实工业赛题）：

- 官方训练集 **12568 张**钢板图（1600×256×3 JPG），其中**有缺陷 6666 张、无缺陷 5902 张**；
  缺陷分 4 类（ClassId 1～4），`train.csv` 为逐类 RLE 标注（7095 行，一张图可含多类多行）。
- 每类正样本数：class1 **897**、class2 **247**、class3 **5150**、class4 **801**——
  逐类极不平衡（class3 是 class2 的 20 倍），是数模处理手段的主要落点。
- 官方测试集 **5506 张无标注**，不参与建模（数据审计结论见 `python data.py --eda` 输出）。
- 选它的理由：hf-mirror 上可直接整包下载（不依赖网盘）；数据量适中，GB10 上训练极快；
  真实工业背景、缺陷分布极不平衡；可完全复用实验1 的训练/评估代码框架。

备选数据集（若 Severstal 下载或使用遇阻）：NEU-DET（东北大学钢材缺陷，1800 张 6 类，需另行下载）、DefectSpectrum（hf-mirror 可得）。

## 二、模型假设（数模论文素材，先记录在此）

1. 官方 test 集无标签，无法计算指标 → 从 12568 张带标注图内部按 **7 : 1.5 : 1.5** 划分
   train/val/test（固定种子 42：8798 / 1885 / 1885），test 仅最终评估一次。
2. 一张图可能同时含多类缺陷 → 按**多标签分类**建模，输出层 Sigmoid + 二元交叉熵（BCE），而非 Softmax。
3. 类别不平衡（逐类正样本 247～5150）→ 训练时按类别频率加权 BCE（`pos_weight = 负样本数/正样本数`），
   论文中给出损失函数的数学表达。
4. 判定"该图含第 k 类缺陷"的 Sigmoid 阈值不在训练中固定为 0.5，而是**在验证集上逐类搜索最优阈值**（F1 最大），
   测试集只用搜索结果评估一次。
5. 数据增强仅使用不改变缺陷类别语义的几何/亮度变换（水平/垂直翻转、±10° 旋转、亮度抖动）。

## 三、技术路线

| 环节 | 内容 |
| --- | --- |
| 数据获取 | hf-mirror 下载整包 → 只解压 `train.csv` + train/val 图片 → RLE 解码 + EDA |
| 主模型 | ImageNet 预训练 ResNet18 微调，多标签 4 类输出（复用实验1 训练框架：argparse、种子 42、保存验证最优） |
| 对比实验 | ① ResNet18 vs ResNet34；② 微调 vs 冻结骨干；③ ViT-B/16 对比组（回应"transformer 是否碾压 CNN"）；④ 传统方法对照：Otsu 阈值分割 + 形态学/统计特征 + 逻辑回归 |
| 阈值优化 | 在验证集上对每类独立搜索最优判定阈值（F1 最大） |
| 灵敏度分析 | 最优阈值 ±0.05/±0.10 扰动对 macro-F1 的影响，检验结论稳定性 |
| 评价指标 | 逐类 P/R/F1、macro-F1、micro-F1、exact-match 准确率、有无缺陷判定、逐类混淆矩阵、错例图 |
| 论文 | 按竞赛规范：摘要、问题重述、模型假设、模型建立、模型求解、结果分析、模型评价与改进；最终稿放 `docs/` |

ViT 说明：全局注意力在 1600 宽输入下算力不可接受，ViT 组固定缩放到 **256×1024** 训练，
与 CNN 组的 1600 宽不同口径，论文「结果分析」中如实说明，作为架构对比的局限。

创新点（对应大纲"项目完成质量 25 分"中的创新项）：阈值这类"看似超参实则建模决策"的系统分析、
传统 CV 方法与深度模型的同口径对比、ViT vs CNN 在工业小数据上的实证。

## 四、分工（建模 / 编程 / 写作）

| 角色 | 职责 | 人 |
| --- | --- | --- |
| 建模 | 主责模型假设与论证、多标签加权 BCE 与 macro/micro-F1 指标口径推导、阈值搜索与灵敏度分析方案设计、传统方法对照的特征与依据整理；参与错例原因分析 | arcanicy |
| 编程 | 主责数据下载与 RLE 解码、训练/评估脚本（复用实验1 框架）编写整合与调参排错、五组实验运行与日志图表产出、Git 仓库维护与代码合入；协助结果数字核对 | 李鑫杰 |
| 写作 | 主责论文执笔与摘要打磨、结果分析文字组织、图表编号排版、参考文献整理、格式检查与修改汇总；参与模型优缺点讨论 | axcud |

协作方式：三人共同讨论确定问题拆解与模型假设，按建模方案、代码实现、论文撰写三条线并行推进，关键实验结果与结论数字由三人核对确认后定稿；代码与实验产物统一由李鑫杰在仓库维护提交。

约定：三人都要能跑通训练流程并讲清每个环节（互评与答辩都可能被问）；提交遵循 `docs/项目规范.md` 第六节——本目录由 Lucky 直推 main，组员改动走各自分支 + PR。

## 五、数据获取（在节点上实测可行，本机同样适用）

整包 2.57GB，走 hf-mirror 单文件 resolve 直链；单连接被限速到约 200KB/s，
可用 HTTP Range 分块并行加速（一次性脚本不提交，思路：48 块 × 12 并发，`curl -r` 拼接）。

```bash
# 在 exp4_modeling/ 下执行
mkdir -p data/severstal_zip
cd data/severstal_zip
curl -L -C - --retry 20 --retry-all-errors -o severstal.zip \
  "https://hf-mirror.com/datasets/rohanath/severstal-steel-detection/resolve/main/Severstal%20Steel%20Defect%20Detection.zip"
# 只解压原始 Kaggle 标注与图片（跳过整包里的 YOLO 派生目录和测试图）
mkdir -p ../severstal_kaggle
unzip -q severstal.zip "severstal-steel-defect-detection/train.csv" \
  "severstal-steel-defect-detection/train/*" "severstal-steel-defect-detection/val/*" \
  -x "__MACOSX/*" -d ../severstal_kaggle
```

解压后结构（`data/` 不进 Git）：

```text
data/severstal_kaggle/severstal-steel-defect-detection/
├─ train.csv                  # ImageId / ClassId(1~4) / EncodedPixels(RLE)，仅缺陷行，7095 行
├─ train/images/              # 训练图片（YOLO 包提供，含全部 12568 张的一部分）
└─ val/images/                # 其余图片；两个目录合起来正好 12568 张
```

注意：整包里的 `train/labels`、`val/labels` 是第三方 YOLO 划分的派生标注，本项目**不使用**，
一律以 `train.csv` 的 RLE 为准、按种子 42 自行划分。

## 五附、环境

本机或自建环境（云节点已收回）：Python 3.12 + torch + torchvision + numpy + Pillow + matplotlib；
传统方法对照额外需要 scikit-learn（`classical.py` 的逐类逻辑回归用）。
原节点环境是 Python 3.12.3、torch 2.14.1+cu130、torchvision 0.29.1+cu130（见 `logs/resnet18_config.json`），版本接近即可。
代码会自动选择 CUDA；CPU 仅用于跑通流程。

## 六、文件说明

| 文件 | 作用 | 状态 |
| --- | --- | --- |
| `data.py` | RLE 解码、数据审计/EDA（`--eda`）、7:1.5:1.5 划分、多标签 Dataset/DataLoader | 已建 |
| `train.py` | 训练入口：argparse、种子 42、加权 BCE、bf16 混合精度、保存验证最优、画曲线 | 已建 |
| `evaluate.py` | 测试评估：验证集逐类阈值搜索、灵敏度分析、测试集一次性评估、混淆矩阵/错例图 | 已建 |
| `classical.py` | 传统方法对照：Otsu + 形态学/统计特征（19 维）+ 逐类逻辑回归（sklearn） | 已建 |
| `figures/` | EDA 图、训练曲线、阈值曲线、灵敏度、混淆矩阵、错例图 | 自动生成 |
| `logs/` | CSV 日志、配置 JSON、测试报告、阈值/灵敏度 CSV | 自动生成 |
| `checkpoints/` | 模型权重（不进 Git） | 自动生成 |

论文最终稿按 `docs/项目规范.md` 放 `docs/`（命名 `实验4建模论文.docx` 这种）。

## 七、运行命令

```bash
cd exp4_modeling    # 在仓库根目录执行

# 数据审计 + EDA（首次会生成 data/splits.json）
python data.py --eda

# 五组实验（每组 15 epoch；ViT 缩到 1024 宽、10 epoch）
python train.py --arch resnet18                                  # 主模型
python train.py --arch resnet18 --freeze-backbone                # 冻结对比
python train.py --arch resnet34                                  # 结构对比
python classical.py                                              # 传统方法对照
python train.py --arch vit_b_16 --img-width 1024 --batch-size 16 --epochs 10

# 每组训练完做测试集评估（阈值来自验证集搜索）
python evaluate.py --checkpoint checkpoints/resnet18.pth
# …… 其余同理，checkpoint 换成 resnet18_frozen / resnet34 / vit_b_16
```

显存不够时把 ViT 组的 `--img-width` 再调小（如 512；`--img-width N` 会把图缩放到 256×N），或先跳过 ViT 组。

## 八、默认超参数

| 参数 | 取值 |
| --- | --- |
| 数据集 | Severstal 12568 张（按种子 42 划分 train 8798 / val 1885 / test 1885） |
| 输入尺寸 | 256×1600 原图（ViT 组缩放到 256×1024） |
| 模型 | ResNet18 / ResNet34（ImageNet 预训练）、ViT-B/16（位置编码插值到 16×64 网格） |
| 损失函数 | BCEWithLogitsLoss，逐类加权 pos_weight = 12.75 / 51.68 / 1.47 / 14.80 |
| 优化器 | Adam，初始 lr 1e-3，weight decay 1e-4，余弦退火 |
| batch size | 32（ViT 16） |
| 训练轮数 | 15（ViT 10） |
| 精度 | bf16 自动混合精度（`--no-amp` 可关） |
| 最优模型 | 验证集 macro-F1（阈值 0.5）最高的一轮 |
| 判定阈值 | 验证集逐类搜索（F1 最大，步长 0.01） |
| 随机种子 | 42（Python、NumPy、PyTorch、CUDA） |
| 训练耗时（GB10） | ResNet18 约 20 分钟 / 冻结 10 分钟 / ResNet34 28 分钟 / ViT 43 分钟 / 传统方法 2 分钟 |

## 九、结果记录

（2026-12-01 夜队列跑完后回填；以 `logs/*_test.txt` 和 `figures/` 为准。）

| 实验 | 规模/设置 | dev macro-F1@0.5 | test macro-F1（搜索阈值） | 备注 |
| --- | --- | --- | --- | --- |
| `resnet18` | 15 ep，1600 宽 | 0.4836（val@0.5）/ 0.6335（val@搜索阈值） | **0.6365**（micro 0.7178） | 主模型；逐类 F1 0.594/0.587/0.768/0.597 |
| `resnet18_frozen` | 15 ep，冻结骨干 | 0.4359（val@0.5）/ 0.5781（val@搜索阈值） | 0.6000（micro 0.7266） | 比微调低 3.7pp，说明微调必要 |
| `resnet34` | 15 ep | 0.4880（val@0.5）/ 0.6131（val@搜索阈值） | 0.5921（micro 0.7277） | 容量更大反而低 4.4pp，逐类 F1 0.569/0.351/0.792/0.656 |
| `vit_b_16` | 10 ep，1024 宽 | 0.2898（val@0.5）/ 0.3937（val@搜索阈值） | 0.3884（micro 0.5256） | 小数据下明显低于 CNN；训练约 43 分钟 |
| `classical` | Otsu+形态学+LR | 0.4494（val@搜索阈值，未算 0.5 口径） | 0.4547（micro 0.5761） | 传统对照；逐类 F1 0.378/0.368/0.655/0.418 |

补充（resnet18）：有无缺陷判定 acc 0.8568 / F1 0.8643；阈值灵敏度（val macro-F1）
-0.10 → 0.5770、-0.05 → 0.5963、+0.05 → 0.4821、+0.10 → 0.4178；训练约 20 分钟。

## 十、风险与对策

| 风险 | 对策 |
| --- | --- |
| 官方 test 无标签 | 内部划分并作为模型假设写明（数模标准操作） |
| class2 正样本极少（全量 247，验证集 37） | 阈值搜索噪声大，论文中单独说明 class2 的指标波动 |
| 逐文件下载被 xet 限流 | 改用整包 zip + Range 分块并行（已解决） |
| ViT 在 1600 宽输入下算力不可承受 | 缩到 1024 宽训练，作为对比组局限写明 |
| 分割（Dice）时间不够 | 主攻多标签分类，分割为选做，直接砍掉不影响完整性 |
| 组内进度不同步 | 每周对齐一次；README 记录进度，小步提交 |
