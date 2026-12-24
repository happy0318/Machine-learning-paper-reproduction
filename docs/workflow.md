# 本项目的 Agent 协同工作流（Workflow）

记录在本次期末报告完成过程中形成的可复用流水线；同内容的可安装 skill 见 `skills/paper-reproduction-workflow/SKILL.md`。

## 阶段 0：环境探测与选题决策

1. 探测 Python 版本、PyTorch / CUDA、PyPI 与模型镜像连通性、`git`/`gh` 状态、CPU/磁盘；
2. 依据算力约束（纯 CPU、20 核、无 GPU）筛选 CCF-A 近 5 年论文；
3. 确认选题为 **Lipman et al., Flow Matching for Generative Modeling (ICLR 2023)**：数学推导完整、可零依赖下载复现、可视化丰富、改进空间明确。

## 阶段 1：论文核对与公式单元自检

- 核对 arXiv:2210.02747 的发表会议（ICLR 2023）、方程编号（Eq. 5/9/10–15/20–23）、定理假设（Theorem 1/2/3）；
- 在训练前写解析自检：
  - OT 路径 Eq.(15) 在 $x=\psi_t(x_0)$ 处与 Eq.(23) 逐元素相等（实测最大误差 5.05e-5）；
  - $\pi_\lambda(t)$ 逆 CDF 采样均值 0.5005、中段占比 0.635（符合理论密度）；
  - 端点耦合运输成本排序：Hungarian 2.27 / Sinkhorn 2.5–2.9 ≪ 独立耦合 10.28。

## 阶段 2：分层实验

| 层次 | 代码 | 设定 | 作用 |
|---|---|---|---|
| 主复现 | `src/train_2d.py` | 8Gaussians / spiral / moons / checkerboard；FM-VP、FM-OT、OT-CFM；4000–5000 steps，batch 256 | 复现论文 Fig.1/Table1 的路径对比结论 |
| 高维部分复现 | `src/train_image.py` | sklearn 8×8 digits；FiLM-CNN 速度场；同架构对比 VP vs OT | 验证结论在高维像素空间的适用性 |
| 自有改进实验 | `src/own_experiment.py` | 新分布 `imbalanced_rings`；5 种方法 × 3 随机种子 | 验证 OTR-CFM 与组件消融 |
| 应用场景 | `src/own_experiment.py --mode application` | 无配对 8Gaussians→Spiral 分布迁移 | 展示在单细胞状态迁移等场景的用法 |

评估指标：MMD²（多尺度 RBF 核）、Sliced-Wasserstein-1、自适应 Dormand–Prince 5(4) 的 NFE、低步长 Euler 误差曲线、轨迹直线度与动能；图像实验另加分类器覆盖类别数与置信度。

## 阶段 3：图表与报告排版

- `src/make_figures.py` 从 `results/*.json` 与 checkpoint 自动出图，保证报告数字与代码产物一致；
- `scripts/build_report.py` 生成 `report/paper_report_10p.pdf` / `.docx`：整体严格 10 页（封面 1 页 + 正文 9 页），封面参照课程模板并附 GitHub 链接，正文仅含论文复现与自有改进内容；
- 代码、Agent 对话记录（`docs/agent_conversation.md`）、工作流与自定义 SKILL 作为仓库附件单独提交，不再另生成电子版报告；
- 用 `pypdf` 校验 PDF 页数（必须含封面恰好 10 页），用 Word 实测 DOCX 页数，必要时微调字号/行距/图幅。

## 阶段 4：归档与 GitHub 上传

1. `git init` → `git add .` → `git commit`；
2. 通过 `scripts/push_to_github.sh <repo-url>` 推送到 `main` 分支；
3. 工作区 `.workbuddy/skills/paper-reproduction-workflow/` 中同步安装本项目的专属 skill。

## 关键经验

- Windows + Python 3.13 安装 CPU 版 torch 需数分钟，须等安装进程完全结束再导入；
- 公式实现先自检再训练，可以省掉大量无效调参；
- 自适应 ODE 求解器 NFE 受速度场光滑度与路径几何共同影响，报告须如实说明而不能把收益单一归因于"路径更直"；
- 结果全部落盘 JSON，报告数字从 JSON 读取，杜绝手抄错误。
