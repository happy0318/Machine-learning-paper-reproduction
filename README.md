# Flow Matching 论文阅读、复现与改进（期末报告项目）

- **论文**：Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, Matthew Le. *Flow Matching for Generative Modeling*. **ICLR 2023** (CCF-A), arXiv:2210.02747.
- **内容**：完整背景与问题定义、算法数学推导、2D 合成分布与 8×8 手写数字的部分复现、原创改进算法 **OTR-CFM**、自有实验与应用场景演示。
- **环境**：Python 3.13 + PyTorch 2.x CPU（无需 GPU、无需下载大模型或外部数据集）。
- **GitHub**：https://github.com/happy0318/Machine-learning-paper-reproduction.git

## 目录结构

```
.
├── report/                      # 报告成品与插图
│   ├── paper_report_10p.pdf     # 纸质版（严格 10 页：封面 1 + 正文 9，仅复现内容）
│   ├── paper_report_10p.docx    # 纸质版可编辑源文件（同样严格 10 页）
│   └── figures/                 # 全部实验图
├── src/                         # 完整可运行复现代码
│   ├── config.py                # 全局配置、设备与线程
│   ├── datasets.py              # 2D 合成分布 + sklearn digits
│   ├── models.py                # MLP / FiLM-CNN 速度场网络
│   ├── flow_matching.py         # 高斯条件路径、FM/CFM 损失、三种耦合、时间采样
│   ├── solvers.py               # Euler / RK4 / 自适应 Dormand-Prince 5(4)
│   ├── metrics.py               # MMD²、Sliced-W1、mode coverage
│   ├── train_2d.py              # 论文 2D 实验复现
│   ├── train_image.py           # 高维数字图像部分复现
│   ├── own_experiment.py        # 自有改进实验 + 应用场景演示
│   └── make_figures.py          # 由结果 JSON 自动出图
├── results/                     # 全部指标 JSON、训练日志、checkpoint
├── docs/
│   ├── agent_conversation.md    # Agent 对话记录
│   ├── workflow.md              # 本项目形成的工作流说明
│   └── paper_notes.md           # 论文精读笔记与公式核对表
├── skills/paper-reproduction-workflow/SKILL.md   # 本项目沉淀的可复用 skill
└── scripts/
    ├── run_all.sh               # 一键全部复现
    └── push_to_github.sh        # 推送到 GitHub（需已配置凭据）
```

## 快速运行

```bash
pip install -r requirements.txt
bash scripts/run_all.sh
```

单条命令示例：

```bash
python src/train_2d.py --dataset 8gaussians --method fm_ot --steps 5000
python src/train_image.py --method fm_ot --steps 4000
python src/own_experiment.py --mode all --steps 4000
python src/make_figures.py
python scripts/build_report.py
```

## 方法速览

| 方法 | 条件路径 | 端点耦合 | 时间采样 |
|---|---|---|---|
| `fm_vp` | VP 扩散路径 (Example I) | 独立高斯 $x_0\sim\mathcal N(0,I)$ | $t\sim U[0,1]$ |
| `fm_ot` | OT 线性路径 (Example II) | 独立高斯 | $t\sim U[0,1]$ |
| `ot_cfm` | OT 线性路径 | 小批量 Hungarian OT | $t\sim U[0,1]$ |
| `otr_cfm`（本文改进） | OT 线性路径 | 小批量 Hungarian OT | $\pi_\lambda(t)=\frac{(1-\lambda)+\lambda 4t(1-t)}{1-\lambda/3}$ |

自定义工作流 skill 同时安装于工作区 `.workbuddy/skills/paper-reproduction-workflow/SKILL.md`。
