# PyTorch 图像分类实验仓库

佛山大学《AI 项目实训》课程仓库，包含 4 个实验。实验1、实验2、实验3 的代码、对比实验和报告（md 源稿 + docx/PDF 正式版）已完成；实验4（图像缺陷预测建模，Severstal 数据集）的代码、五组对比实验、论文和答辩材料也已完成，结果见 `exp4_modeling/README.md`「结果记录」。

课程要求原文在 `docs/_AI项目实训_实验大纲.pdf`（`docs/_AI项目实训_实验大纲.md` 为转换版，方便直接阅读），代码和文档写法以 `docs/项目规范.md` 为准。

## 当前项目结构

> 以实际存在的文件夹为准。新增、删除、重命名文件夹时，**必须在同一个 commit 里更新这一节**；增删关键文件则同步更新文件夹注释和下面的「文件索引」。

```text
PyTorch-Image-Classification-Lab/
├─ README.md                     # 本文件：结构索引 + 使用约定
├─ AGENTS.md                     # 给 AI 助手的工作规则
├─ .gitignore                    # 不提交的数据、权重、密钥
├─ docs/                         # 课程资料、项目规范、节点说明（已收回，留档）、复刻指南、答辩复习、四份实验报告/论文（md 源稿 + docx/PDF 正式版）、md2docx 排版脚本
├─ exp1_image_classification/    # 实验1：CIFAR-10 图像分类
├─ exp2_text_sentiment/          # 实验2：IMDB 文本情感分类
├─ exp3_image_text_retrieval/    # 实验3：Flickr8k 图文检索
└─ exp4_modeling/                # 实验4：Severstal 钢板缺陷预测建模（数模论文）
```

四个实验文件夹内部结构一致（`README.md` + 代码 + `data/`、`figures/`、`logs/`、`checkpoints/`），模板见下文「实验文件夹的标准结构」；每个文件的作用写在各实验 `README.md` 的「文件说明」表里，`data/` 和 `checkpoints/` 不进 Git。

### 文件索引：什么问题读哪个文件

| 文件 | 内容 | 什么时候读 |
| --- | --- | --- |
| `AGENTS.md` | AI 助手的工作规则、训练环境、红线 | 让 AI 改代码之前 |
| `docs/项目规范.md` | 目录结构、命名、每个实验必须有的东西、Git 最简用法 | 新建实验、写代码之前 |
| `docs/节点使用说明.md` | SSH 连接、代码同步、传文件、tmux、常见报错（节点已收回，留作记录） | 查以前怎么用节点时 |
| `docs/Spark云节点访问与使用手册(华硕).md` | 官方手册：端口、隧道、文件传输、使用红线（由同目录 PDF 转换，便于阅读） | 查节点规则和端口时 |
| `docs/Spark云节点访问与使用手册(华硕) - 飞书云文档.pdf` | 上面那份手册的飞书导出原件，留档保留 | 需要核对原文时 |
| `docs/_AI项目实训_实验大纲.md` | 课程要求、实验内容、学时、评分（由同目录 PDF 转换，便于直接阅读） | 写报告、确认要求时 |
| `docs/_AI项目实训_实验大纲.pdf` | 上面那份实验大纲的原件，留档保留 | 需要核对原文时 |
| `docs/复刻指南.md` | 另外两位同学复刻实验1～4的完整流程 | 准备复刻实验时 |
| `docs/答辩复习.md` | 实验1～3 答辩概念题、为什么题、必背数字、自查清单 | 答辩前抽背复习时 |
| `exp4_modeling/README.md` | 实验4 选题与模型假设、数据获取、运行命令、默认超参数、五组结果记录 | 跑实验4、组内对进度时 |
| `exp1_image_classification/README.md` | 实验1 的数据集、跑法、超参数、结果记录 | 跑实验1 时 |
| `exp2_text_sentiment/README.md` | 实验2 的数据下载、跑法、超参数、噪声实验结果 | 跑实验2 时 |
| `exp3_image_text_retrieval/README.md` | 实验3 的数据审计、模型方案、运行命令、基线结果 | 跑实验3 时 |
| `docs/实验1报告.md` | 实验1 报告、四组对比结果、错例分析 | 写/改报告时 |
| `docs/实验2报告.md` | 实验2 报告、词向量对比、噪声实验、错例分析 | 写/改报告时 |
| `docs/实验3报告.md` | 实验3 报告、对比实验、检索误差分析 | 写/改报告时 |
| `docs/实验1报告.docx / .pdf`、`docs/实验2报告.docx / .pdf`、`docs/实验3报告.docx / .pdf` | 三份报告的正式排版版（封面 + 目录 + 正文）；在 md 基础上于 Word 手工补了封面信息、摘要、关键词、表图题注，数字与 md 版一致 | 上交、打印、查报告时 |
| `docs/实验4建模论文.md` | 实验4 数模论文定稿（数字以 `exp4_modeling/logs/` 为准） | 写/改实验4论文时 |
| `docs/实验4建模论文.docx / .pdf` | 实验4 论文的正式排版版（封面 + 目录 + 正文，9 张图已嵌入） | 上交、打印、查论文时 |
| `docs/实验4答辩须知.md` | 实验4 概念题、为什么题、必背数字、自查清单 | 实验4 答辩前 |
| `docs/md2docx.py` | md → docx/PDF 排版脚本（封面/目录页码/页脚），用于生成报告初版；依赖 python-docx、LibreOffice（`soffice`）、poppler（`pdfinfo`/`pdftotext`），安装见 `docs/复刻指南.md` 第三节；三份实验报告正式版 docx 在 Word 里手工补过封面/摘要/题注，重跑会覆盖，先备份 | 生成或重排报告时 |
| `.gitignore` | 哪些文件不进 Git | 提交前 |

## 实验文件夹的标准结构（建好后）

按 `docs/项目规范.md`，4 个实验各自一个文件夹：

| 文件夹 | 实验 | 学时 | 分组 |
| --- | --- | --- | --- |
| `exp1_image_classification/` | 基于 PyTorch 的图像分类 | 8 | 1 人 |
| `exp2_text_sentiment/` | 基于 PyTorch 的文本情感分类 | 6 | 1 人 |
| `exp3_image_text_retrieval/` | 图像与文本多模态检索 | 6 | 1 人 |
| `exp4_modeling/` | 面向数学建模竞赛的 AI 建模与求解 | 12 | 3 人 |

每个实验文件夹内部统一为：

```text
expX_xxx/
├─ README.md      这个实验做了什么、怎么跑、结果怎么样
├─ train.py       训练入口
├─ evaluate.py    测试和画图（简单的实验可以并进 train.py）
├─ figures/       曲线、混淆矩阵等图
├─ logs/          训练日志
└─ checkpoints/   模型权重（不进 Git）
```

实验报告放在 `docs/` 下，命名成 `实验1报告.docx` 这种。

## 维护规则：动文件夹就更新结构

1. 新增、删除、重命名文件夹，**在同一个 commit 里更新上面的「当前项目结构」**；增删关键文件时，同步更新文件夹注释行和「文件索引」。
2. 当前结构只写实际存在的东西；还没建的实验文件夹放到「标准结构」一节，不要混进当前结构。
3. 每个实验的 `README.md` 至少写清楚：数据集、怎么跑、主要超参数、最好结果、跑了多久。
4. AI 助手改目录结构时也必须遵守这条；不确定放哪先问 Lucky。

提交前检查：

- [ ] `git status` 里有没有新目录或新文件？README 结构是否同步？
- [ ] 有没有把 `data/`、`checkpoints/`、密钥或密码提交上去？
- [ ] 实验 README 的结果和 `logs/`、`figures/` 对得上吗？

## 给只用网页版 AI 的同学

网页版 DeepSeek 看不到这个仓库，它只能读你贴给它的文字。按下面顺序用，别一上来就让它猜文件内容：

1. 先把「当前项目结构」整段复制给它。
2. 再说你的任务，例如“帮我写实验1的 train.py”。
3. 让它先告诉你还需要读哪几个文件，你再逐个把文件内容贴过去。
4. 做实验通常要贴 `docs/项目规范.md` + 对应实验的 `README.md`；问节点贴 `docs/节点使用说明.md`；问 AI 规则贴 `AGENTS.md`。

可以直接复制的模板：

```text
你是我的编程助手。下面是我的项目结构：

[粘贴「当前项目结构」]

我的任务是：[写清楚要做什么]

请先告诉我需要读哪些文件，我再把内容贴给你。
不要猜文件内容；不确定的地方直接问我。
```

注意：AI 可以帮你写，但代码要自己跑通、自己讲得清楚；报告里的数字必须和日志、图表对得上。

## 怎么跑

实验1 的运行命令见 `exp1_image_classification/README.md`。其余实验的运行命令写在各实验的 `README.md` 里，不要在这里重复。

- 训练环境：云节点（华硕 Ascent GX10 实机，GB10 平台）已于 2026-12 收回，现在在本机或自建环境跑——Python 3.12 + torch + torchvision + matplotlib + tqdm；实验3 额外需要 transformers（加载 bert-tiny）；实验4 的传统方法对照额外需要 scikit-learn。原来的节点用法留档在 `docs/节点使用说明.md`。
- 数据集和权重不进 Git：Lucky 本机已从节点回收前的备份包恢复（每个实验的 `data/`、`checkpoints/`），各备份包里的 `MANIFEST.md` 写了内容清单和放回原位置的方法；换机器时按 `docs/复刻指南.md` 第四节准备数据。
- 复刻实验时不要拷别人的 `checkpoints/`、`logs/`、`figures/` 当自己的结果，见 `docs/复刻指南.md` 第七节。
- 重新生成报告 docx/PDF 用 `docs/md2docx.py`，需要 Python 的 `python-docx`、LibreOffice（`soffice`）和 poppler（`pdfinfo`、`pdftotext`），安装与用法见 `docs/复刻指南.md` 第三节。

## Git 约定

- **Lucky（管理员）**：直接在 `main` 上 commit、push；AI 助手可以随手 commit，别动分支。
- **其他两人（写权限）**：`main` 受分支保护，不能直接 push——改动走自己的分支 + PR：开分支 → commit → push 分支 → 网页上点 **Compare & pull request** → 群里喊 Lucky 合并。详细步骤见 `docs/项目规范.md` 第六节。
- **两个远端**：CNB（`cnb.cool/Xiaoxin-Lucky/Fosu-PyTorch-Image-Classification-Lab`，主用）和 GitHub（`Fosu-triad-ai-lab/PyTorch-Image-Classification-Lab`，保留的备份），两边内容同步。
- 共同约定：每天开工先 `git pull`；一次提交只做一件事，信息写中文短句（如 `实验1：完成数据加载`）；只改自己负责的文件夹；遇到冲突不要 `--force`，停下来问。
