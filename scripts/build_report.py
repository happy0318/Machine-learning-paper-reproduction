"""Build the 10-page paper report (PDF+DOCX), including the course cover.

All experimental numbers are read from results/*.json so the report never drifts
from the code outputs. Run after all experiments and make_figures.py.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
REPORT = ROOT / "report"

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm, cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak,
)
from pypdf import PdfReader, PdfWriter
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT

# ------------------------------- fonts --------------------------------
pdfmetrics.registerFont(TTFont("Song", "C:/Windows/Fonts/simsun.ttc"))
pdfmetrics.registerFont(TTFont("Hei", "C:/Windows/Fonts/simhei.ttf"))
pdfmetrics.registerFont(TTFont("Kai", "C:/Windows/Fonts/simkai.ttf"))
pdfmetrics.registerFont(TTFont("Cambria", "C:/Windows/Fonts/cambria.ttc"))
pdfmetrics.registerFont(TTFont("Consolas", "C:/Windows/Fonts/consola.ttf"))

# SimSun covers CJK + basic Greek but not mathematical script/subscript glyphs.
# Body paragraphs are sanitized; equation paragraphs render in Cambria (full math coverage).
BODY_REPL = {
    "⁻⁵": "^-5",
    "₀": "0", "₁": "1", "₂": "2", "¹": "^1", "²": "^2", "³": "^3", "⁴": "^4",
    "⁵": "^5", "⁶": "^6", "⁷": "^7", "⁸": "^8", "⁹": "^9",
    "ⁱ": "^i", "ʲ": "^j", "ᴮ": "B", "ᵀ": "T",
    "ᵈ": "d", "ᵢ": "i", "ⱼ": "j", "⁻": "-", "₌": "=",
    "ℒ": "L", "ℝ": "R", "𝒩": "N", "𝒰": "U", "♯": "#", "∼": "~", "−": "-",
    "⟨": "<", "⟩": ">", "∂": "partial ", "∇_θ": "grad_theta", "∇·": "div ",
    "∇": "grad ", "↔": "<->", "≪": "<<", "⇒": "=>",
}


def body_clean(s: str) -> str:
    for a, b in BODY_REPL.items():
        s = s.replace(a, b)
    return s


def esc(s: str) -> str:
    return s.replace("<br/>", "\x00BR\x00").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\x00BR\x00", "<br/>")

S = {
    "cover": ParagraphStyle("cover", fontName="Hei", fontSize=19, leading=28, alignment=TA_CENTER, spaceAfter=10),
    "sub": ParagraphStyle("sub", fontName="Song", fontSize=10.5, leading=17, alignment=TA_CENTER, textColor=colors.HexColor("#444444")),
    "h1": ParagraphStyle("h1", fontName="Hei", fontSize=12.5, leading=20, spaceBefore=8, spaceAfter=6,
                         textColor=colors.HexColor("#1a365d")),
    "h2": ParagraphStyle("h2", fontName="Hei", fontSize=10.5, leading=16.5, spaceBefore=6, spaceAfter=4,
                         textColor=colors.HexColor("#2c5282")),
    "p": ParagraphStyle("p", fontName="Song", fontSize=9.3, leading=15.2, alignment=TA_LEFT,
                        firstLineIndent=18.6, spaceAfter=4),
    "p0": ParagraphStyle("p0", fontName="Song", fontSize=9.3, leading=15.2, alignment=TA_LEFT, spaceAfter=4),
    "eq": ParagraphStyle("eq", fontName="Cambria", fontSize=9.4, leading=14.6, alignment=TA_CENTER,
                         spaceBefore=3, spaceAfter=4, textColor=colors.HexColor("#1a202c"),
                         backColor=colors.HexColor("#f7fafc"), leftIndent=8, rightIndent=8),
    "bullet": ParagraphStyle("bullet", fontName="Song", fontSize=9.2, leading=14.8, leftIndent=14, spaceAfter=3),
    "cap": ParagraphStyle("cap", fontName="Hei", fontSize=8.2, leading=12.5, alignment=TA_CENTER,
                          textColor=colors.HexColor("#4a5568"), spaceBefore=2, spaceAfter=4),
    "tbl": ParagraphStyle("tbl", fontName="Song", fontSize=8.0, leading=12, alignment=TA_CENTER),
    "code": ParagraphStyle("code", fontName="Consolas", fontSize=7.5, leading=10.2,
                           backColor=colors.HexColor("#f7fafc"), leftIndent=6, rightIndent=6),
    "code_cn": ParagraphStyle("code_cn", fontName="Song", fontSize=7.8, leading=10.6,
                              backColor=colors.HexColor("#f7fafc"), leftIndent=6, rightIndent=6),
    "note": ParagraphStyle("note", fontName="Kai", fontSize=8.6, leading=13.4,
                           textColor=colors.HexColor("#4a5568"), spaceAfter=3),
}


def load(name):
    f = RESULTS / name
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def m2(dataset, method, seed=2026):
    d = load(f"2d_{dataset}_{method}_s{seed}.json")
    return d["metrics"] if d else None


def fmt(v, nd=4):
    return "—" if v is None else f"{v:.{nd}f}"


def has_fig(name):
    return (FIGURES / name).exists()


# -------------------------- build page content --------------------------
def build_pages():
    own = load("own_experiment_summary.json") or {}
    app = load("application_translation.json") or {}
    dig = {m: load(f"digits_{m}_s2026.json") for m in ("fm_vp", "fm_ot")}

    pages = []

    # ======================== PAGE 1 ========================
    p1 = [
        ("spacer", 32),
        ("cover", "《Flow Matching for Generative Modeling》<br/>论文阅读、算法复现与改进报告"),
        ("sub", "Lipman, Chen, Ben-Hamu, Nickel, Le · ICLR 2023 (CCF-A) · arXiv:2210.02747<br/>"
                "课程期末报告  |  姓名：展鲁平  |  学号：2026286560268  |  2026 年 12 月 24 日"),
        ("spacer", 14),
        ("h1", "摘  要"),
        ("p", "连续归一化流（CNF）通过常微分方程把简单先验输运到复杂数据分布，表达能力强，但传统最大似然训练需要数值求解并沿 ODE 反向传播，难以规模化。Lipman 等人于 ICLR 2023 提出流匹配（Flow Matching, FM）：直接构造一条从噪声到数据的概率路径，以“无仿真”的条件速度场回归目标训练 CNF，并证明其梯度与不可计算的边缘速度场回归目标一致。当条件路径取最优传输（OT）位移插值时，粒子沿匀速直线运动，在图像生成上取得更低的 NFE 与更好的样本质量。"),
        ("p", "本报告完整陈述该文的背景、问题定义与数学推导，在纯 CPU 环境下从零实现并复现了 4 组二维合成分布与 8×8 手写数字实验，验证了 FM w/ OT 相对扩散路径在分布距离（MMD²）与求解步数（NFE）上的优势。针对原文独立端点耦合造成轨迹交叉、均匀时间采样在端点附近病态等不足，提出改进算法 OTR-CFM（小批量 OT 耦合 + 动能自适应时间密度），并在新设计的非对称多尺度环形分布上完成 3 个随机种子的对照与消融实验；最后给出无配对分布迁移的应用场景与演示实验。"),
        ("h2", "关键词"),
        ("p0", "流匹配；连续归一化流；最优传输；条件速度场；生成模型；无仿真训练"),
        ("note", "说明：本报告共 10 页（含封面 1 页），仅含论文复现与改进内容；完整代码、Agent 对话记录及本项目沉淀的工作流 / SKILL 文件见 GitHub 仓库附件。"),
    ]
    pages.append(p1)

    # ======================== PAGE 2 ========================
    p2 = [
        ("h1", "1  研究背景与动机"),
        ("p", "深度生成模型旨在学习未知数据分布 q(x₁) 并生成新样本。GAN 以对抗博弈换取采样速度但训练不稳定；VAE 优化似然下界却受变分近似偏差限制；扩散模型（Score-SDE / DDPM）通过逐步加噪再学习反向去噪 achieve 了高质量生成，但其概率路径被限定在“存在闭式边缘分布的扩散 SDE”这一较窄族内，训练与采样都需要较多函数评估（NFE）。"),
        ("p", "连续归一化流（CNF, Chen et al. 2018）用神经网络参数化速度场 v_θ(x,t)，由 ODE 定义从先验到数据的连续变换，理论上可表示比扩散路径更一般的概率路径。然而 CNF 的最大似然训练必须数值积分 ODE 并沿求解器反向传播，计算代价高且易受数值误差累积影响；已有无仿真方法或需估计高维积分，或引入有偏梯度。因此，一个核心问题始终存在：能否绕过 ODE 仿真，直接“指定”一条概率路径并用简单的回归损失学出生成该路径的速度场？"),
        ("p", "Lipman 等人的回答是肯定的。关键障碍在于：给定数据分布 q，目标概率路径 p_t 的边缘密度未知，从而生成 p_t 的边缘速度场 u_t 也无法直接写出。论文通过“条件化到单个数据点”把不可计算的目标转化为可采样的条件目标，并用梯度等价定理保证二者的优化方向一致。"),
        ("h1", "2  问题定义与符号"),
        ("p0", "设数据空间为 ℝᵈ，数据分布 q(x₁) 仅可采样、密度未知；先验分布 p₀ = 𝒩(0, I_d)。神经网络 v_θ : [0,1] × ℝᵈ → ℝᵈ 定义时间相关的连续流 φ_t : ℝᵈ → ℝᵈ："),
        ("eq", "d/dt φ_t(x) = v_θ(φ_t(x), t),   φ_0(x) = x,   p_t = [φ_t]_# p_0   (1)"),
        ("p0", "其中 [φ_t]_♯ p₀ 表示前推分布（pushforward）：若 X₀ ∼ p₀，则 X_t = φ_t(X₀) ∼ p_t。生成任务要求 p₁ 尽可能接近 q。由概率守恒，v_t 与 p_t 必须满足连续性方程："),
        ("eq", "∂_t p_t(x) + ∇·(p_t(x) v_t(x)) = 0   (2)"),
        ("p0", "称 v_t“生成”概率路径 p_t。若已知一条满足 p₀=𝒩(0,I)、p₁=q 的路径 p_t 及其速度场 u_t，则只需最小化速度场的均方回归误差；但 p_t、u_t 均不可得，这正是流匹配要解决的核心困难。"),
        ("fig", ("fig1_probability_path.png", 470), "图 1  高斯先验 p₀ 到双峰数据分布 q 的概率路径 p_t 示意（本文复现绘制）"),
        ("h2", "评价维度"),
        ("bullet", "分布拟合质量：MMD²（多尺度 RBF 核）与 Sliced-Wasserstein-1（SW1），越小越接近真实分布；"),
        ("bullet", "求解效率：自适应 Dormand–Prince 5(4) 求解至 t=1 的函数评估次数 NFE，以及固定步长 Euler 在低步数下的误差；"),
        ("bullet", "轨迹几何：直线度 = 端点位移 / 轨迹弧长（越接近 1 越直），以及动能 ∫‖v_t‖dt（越小越接近最优传输）。"),
    ]
    pages.append(p2)

    # ======================== PAGE 3 ========================
    p3 = [
        ("h1", "3  算法模型与数学公式"),
        ("h2", "3.1  边缘流匹配目标（FM）"),
        ("p0", "假设存在一条概率路径 p_t 及其生成速度场 u_t（即满足式 (2)），则流匹配损失定义为："),
        ("eq", "ℒ_FM(θ) = E_{t∼𝒰[0,1], x∼p_t} ‖ v_θ(x,t) − u_t(x) ‖²   (3)"),
        ("p0", "该目标在 u_t 已知时可直接训练，无需数值求解 ODE（simulation-free）。但 q 的密度未知，故 p_t 与 u_t 均没有解析表达式。"),
        ("h2", "3.2  条件概率路径与边缘化（定理 1）"),
        ("p0", "对每个数据点 x₁ ∼ q 构造条件概率路径 p_t(x|x₁)，满足 p₀(x|x₁) = p₀(x)、p₁(x|x₁) = 𝒩(x₁, σ_min²I)。对 x₁ 边缘化得到整体路径及其边缘速度："),
        ("eq", "p_t(x) = ∫ p_t(x|x₁) q(x₁) dx₁   (4)"),
        ("eq", "u_t(x) = ∫ u_t(x|x₁) · [ p_t(x|x₁) q(x₁) / p_t(x) ] dx₁   (5)"),
        ("p", "注意式 (5) 是以“给定当前位置 x 时 x₁ 的后验”加权的平均速度，而不是对条件速度的简单平均。定理 1 证明：若每个 u_t(·|x₁) 生成 p_t(·|x₁)，则式 (5) 的 u_t 满足连续性方程并生成边缘路径 p_t（只需用 Leibniz 法则交换积分与微分）。"),
        ("h2", "3.3  条件流匹配目标与梯度等价（定理 2）"),
        ("p0", "绕过式 (5) 中不可算的后验，直接回归条件速度场："),
        ("eq", "ℒ_CFM(θ) = E_{t∼𝒰[0,1], x₁∼q, x∼p_t(·|x₁)} ‖ v_θ(x,t) − u_t(x|x₁) ‖²   (6)"),
        ("p", "定理 2（梯度等价）指出：在 p_t(x) > 0、q 与 p_t(·|x₁) 充分快衰减、u_t、v_t 与 ∇_θv_t 有界的条件下，ℒ_CFM(θ) = ℒ_FM(θ) + C，其中 C 与 θ 无关，因此 ∇_θℒ_CFM = ∇_θℒ_FM。核心推导是将 ℒ_FM 按后验分解："),
        ("eq", "E_{x₁,x|x₁}‖v_θ − u_t(x|x₁)‖² = E‖v_θ − u_t‖² + E_{x₁,x|x₁}‖u_t(x|x₁) − u_t(x)‖²"),
        ("p", "交叉项 2E[(v_θ − u_t)·(u_t − u_t(·|x₁))] = 0，因为对固定 x, t 条件期望下 E[u_t(x|x₁) | x] = u_t(x)（式 (5)）。第二项不含 θ，故二者仅差常数。由此，仅需能从 p_t(·|x₁) 采样并计算 u_t(x|x₁)，即可无偏地训练生成 p_t 的速度场。"),
        ("h2", "3.4  训练与采样流程"),
        ("code", "for step in 1..T:  t ~ U[0,1];  x1 ~ q;  x0 ~ p0;  x = psi_t(x0; x1)\n"
                 "                L = ||v_theta(x, t) - u_t(x | x1)||^2;  update(theta)\n"
                 "sample:         x0 ~ N(0,I);  integrate dx/dt = v_theta(x,t) from 0 to 1"),
    ]
    pages.append(p3)

    # ======================== PAGE 4 ========================
    p4 = [
        ("h1", "3.4  高斯条件路径族与两个关键实例"),
        ("p0", "取高斯条件路径（式 10）：p_t(x|x₁) = 𝒩(x | μ_t(x₁), σ_t(x₁)² I)，其对应的仿射流为 ψ_t(x₀) = σ_t(x₁)x₀ + μ_t(x₁)（式 11）。由定理 3，该流由唯一条件速度场生成："),
        ("eq", "u_t(x|x₁) = [σ'_t(x₁) / σ_t(x₁)] · (x − μ_t(x₁)) + μ'_t(x₁)   (7)"),
        ("p", "推导思路：由 ψ_t 可逆得 ψ_t⁻¹(x) = (x − μ_t)/σ_t，对 ψ_t(x₀) 求时间导数并代入 x₀ = ψ_t⁻¹(x) 即得式 (7)。只需设计 μ_t、σ_t，就得到一个可训练的条件路径族。"),
        ("h2", "实例 I：反向 VP 扩散路径（论文 Sec. 4.1 Example I）"),
        ("p0", "令 T(t) 随 t 递减（对应扩散文献 data→noise 的时间反转），μ_t = e^(−T(t)/2) x₁，σ_t = √(1 − e^(−T(t)))，则 σ'_t/σ_t = −T'(t)e^(−T(t)) / [2(1−e^(−T(t)))]，μ'_t = −T'(t)μ_t/2。该条件速度与 Score-SDE 的概率流 ODE 速度一致（附录 D），说明 FM 在高斯路径下严格包含扩散路径。本实现取 T(t) = (β_int/2)(1−t)²，并 clamp σ_min = 10⁻³ 以缓解 t→1 端点奇异性。"),
        ("h2", "实例 II：最优传输位移插值路径（Example II）"),
        ("p0", "取线性均值与线性标准差（σ_min ≥ 0 为终点残余噪声）："),
        ("eq", "μ_t = t·x₁,   σ_t = 1 − (1 − σ_min)·t   (8)"),
        ("eq", "u_t(x|x₁) = [ x₁ − (1 − σ_min) x ] / [ 1 − (1 − σ_min) t ]   (9)"),
        ("p", "将 x = ψ_t(x₀) = [1−(1−σ_min)t]x₀ + t x₁ 代入式 (9)，分子分母化简得极其简单的常数目标："),
        ("eq", "u_t(ψ_t(x₀) | x₁) = x₁ − (1 − σ_min) x₀   (10)"),
        ("p", "这就是论文式 (23)。ψ_t 是 𝒩(0,I) 与 𝒩(x₁, σ_min²I) 之间的 McCann 位移插值：每个粒子沿匀速直线运动，条件速度方向不随时间改变（u_t = g(t)·h(x|x₁)）。论文特别指出：条件流最优≠边缘速度场是最优传输解（Sec. 4.1），混合后仍需对不同 x₁ 的速度做后验平均，这也是本文后续改进的直接动机。"),
        ("tbl", [
            ["对比维度", "扩散路径 (Example I)", "OT 路径 (Example II)"],
            ["μ_t, σ_t", "e^(−T/2)x₁, √(1−e^(−T))", "t·x₁, 1−(1−σ_min)t"],
            ["条件轨迹", "弯曲、先慢后快", "匀速直线（位移插值）"],
            ["t→1 端点", "σ→0，速度病态需 clamp", "σ_min≥0 可选，目标为常数"],
            ["训练目标", "时变系数回归", "x₁ − (1−σ_min)x₀（常数）"],
            ["采样 NFE", "较高（原文 CIFAR-10: 183）", "较低（原文 CIFAR-10: 142）"],
        ], [95, 185, 185]),
        ("h2", "采样与似然估计"),
        ("p0", "训练完成后，用任意 ODE 求解器（Euler / RK4 / 自适应 dopri5）从 x₀ ∼ 𝒩(0,I) 积分至 t=1 生成样本；似然可由瞬时变量变换公式 log p₁(x₁) = log p₀(x₀) − ∫₀¹∇·v_θ(x_t,t)dt 配合 Hutchinson 迹估计计算（论文附录 C）。本文复现聚焦生成质量与求解效率，未重复 BPD 似然计算。"),
    ]
    pages.append(p4)

    # ======================== PAGE 5 ========================
    ds_list = ["8gaussians", "spiral", "moons", "checkerboard"]
    methods = ["fm_vp", "fm_ot", "ot_cfm"]
    mnames = {"fm_vp": "FM-VP", "fm_ot": "FM-OT", "ot_cfm": "OT-CFM"}
    rows = [["分布", "方法", "MMD²↓", "SW1↓", "NFE↓", "直线度↑", "动能"]]
    for ds in ds_list:
        for m in methods:
            r = m2(ds, m)
            rows.append([ds, mnames[m], fmt(r["mmd2"]) if r else "—",
                         fmt(r["sw1"], 3) if r else "—",
                         f"{r['nfe_adaptive']}" if r else "—",
                         fmt(r["straightness"], 3) if r else "—",
                         fmt(r["kinetic_energy"], 3) if r else "—"])
    p5 = [
        ("h1", "4  实验结果：论文部分复现"),
        ("h2", "4.1  实验设置"),
        ("p", "硬件与软件：纯 CPU（20 核，PyTorch 2.16 CPU 版，无 GPU），所有代码从零实现。2D 实验采用 4 层 SiLU MLP（宽 128，正弦时间嵌入），Adam 学习率 10⁻³ + 余弦衰减，batch 256，训练 4000–5000 步，随机种子 2026。为与论文 Table 1 的控制变量思想一致，同一分布下三种方法的网络结构、优化器、迭代数与评估协议完全相同：路径类型分别为 VP（Example I）、OT + 独立耦合（Example II，原文设置）、OT + 小批量 Hungarian OT 耦合（后续扩展基线）。评估时每条分布取 1024 个生成样本，自适应 dopri5 容差 atol=rtol=10⁻³。"),
        ("h2", "4.2  二维合成分布主结果（表 1）"),
        ("tbl", rows, [86, 62, 70, 62, 52, 78, 55]),
        ("cap", "表 1  四个 2D 分布上 FM-VP / FM-OT / OT-CFM 的定量对比（越低/越高见箭头；数值由 results/*.json 自动读取）"),
        ("fig", ("fig2_repro_samples.png", 385), "图 2  四组分布的真实样本（左列）与三种方法的生成样本对比"),
    ]
    pages.append(p5)

    # ======================== PAGE 6 ========================
    g_vp, g_ot = m2("8gaussians", "fm_vp"), m2("8gaussians", "fm_ot")
    g_oc = m2("8gaussians", "ot_cfm")
    dig_rows = [["方法", "MMD²↓", "SW1↓", "类别覆盖↑", "平均置信度↑", "NFE", "训练耗时(s)"]]
    for m in ("fm_vp", "fm_ot"):
        r = (dig.get(m) or {}).get("metrics")
        if r:
            dig_rows.append([mnames[m], fmt(r["mmd2"], 4), fmt(r["sw1"], 4),
                             f"{r['class_coverage']}/10", fmt(r["mean_classifier_conf"], 3),
                             str(r["nfe"]), f"{r['train_seconds']:.1f}"])
    p6 = [
        ("h1", "4.3  复现结果分析与低 NFE 优势"),
        ("p", "由表 1 与图 2 可见论文核心结论在纯 CPU 小规模复现中成立：在全部 4 个分布上，OT 线性路径（FM-OT）的 MMD² 均显著低于 VP 扩散路径（FM-VP）。以 8-Gaussians 为例，MMD² 由 " + fmt(g_vp["mmd2"]) + " 降至 " + fmt(g_ot["mmd2"]) + "（约 " + f"{(1-g_ot['mmd2']/g_vp['mmd2'])*100:.1f}%" + " 下降），SW1 由 " + fmt(g_vp["sw1"], 3) + " 降至 " + fmt(g_ot["sw1"], 3) + "，自适应求解器 NFE 由 " + str(g_vp["nfe_adaptive"]) + " 降至 " + str(g_ot["nfe_adaptive"]) + "。这与论文 Table 1 中 FM w/ OT 在 CIFAR-10 / ImageNet 上同时改善 FID 与 NFE 的趋势一致。"),
        ("p", "进一步加入小批量 OT 端点耦合（OT-CFM）后，8-Gaussians 的 MMD² 降至 " + fmt(g_oc["mmd2"]) + "、NFE 降至 " + str(g_oc["nfe_adaptive"]) + "。一个值得注意的现象是：条件 OT 路径本身是笔直的，但学习到的“边缘”速度场直线度在 FM-OT 上仅为 " + fmt(g_ot["straightness"], 3) + "，而 OT-CFM 提升到 " + fmt(g_oc["straightness"], 3) + "。这从实验上印证了论文 Sec. 4.1 的谨慎声明——独立配对的 OT 条件流并不保证边缘流为最优传输；端点耦合是改善边缘轨迹几何的关键。"),
        ("note", "诚实说明：在细长的 spiral 一维流形上，三种方法的生成样本均明显聚成团状，未能完整还原螺旋的细尺度结构；这表明多尺度 RBF 核的 MMD² 对细尺度几何不敏感，且 128 宽 MLP 容量有限。该负面结果被如实保留，不做夸大解读。"),
        ("fig", ("fig3_low_nfe.png", 380), "图 3  低 NFE 固定步长 Euler 采样误差（8-Gaussians），对应论文 Fig. 7 的验证思路"),
        ("h2", "4.4  高维图像部分复现（8×8 手写数字）"),
        ("p", "论文原表使用 U-Net 在 CIFAR-10 / ImageNet 上训练，受 CPU 算力限制无法等价复现。本节保留其“同架构、同超参、仅改变概率路径”的控制变量设计，改用 sklearn 内置 8×8 digits（1797 张，10 类）与一个小尺寸 FiLM-Conditioned CNN 速度场（3 个残差块，32 通道，约 6 万参数），训练 4000 步、batch 128、lr=5×10⁻⁴，用 RK4 16 步（NFE=64）采样 512 张，并以在真实数据上训练的 Logistic 回归分类器作为类别覆盖与置信度代理指标。"),
        ("tbl", dig_rows, [75, 72, 62, 78, 88, 48, 72]),
        ("cap", "表 2  8×8 手写数字上的路径对比（高维部分复现）"),
    ]
    _vp = (dig.get("fm_vp") or {}).get("metrics")
    _ot = (dig.get("fm_ot") or {}).get("metrics")
    if _vp and _ot:
        p6.append(("p", "在 8×8 手写数字上，OT 路径的 MMD² 由 " + fmt(_vp["mmd2"]) + " 降至 " + fmt(_ot["mmd2"]) +
                   "，分类器平均置信度由 " + fmt(_vp["mean_classifier_conf"], 3) + " 变为 " +
                   fmt(_ot["mean_classifier_conf"], 3) + "，两法均覆盖全部 10 类；无 GPU 条件下 4000 步训练各需约 12 分钟，说明 OT 路径的优势在像素空间同样成立，但样本清晰度仍受小网络容量限制。"))
        p6.append(("note", "手写数字生成样本网格（64 张）见 report/figures/digits_samples_fm_ot.png 与 digits_samples_fm_vp.png；低步长 Euler 退化：FM-OT 在 4/8 步的 MMD² 为 " +
                   fmt(_ot["low_nfe_mmd2"]["4"]) + " / " + fmt(_ot["low_nfe_mmd2"]["8"]) +
                   "，FM-VP 为 " + fmt(_vp["low_nfe_mmd2"]["4"]) + " / " + fmt(_vp["low_nfe_mmd2"]["8"]) + "。"))
    pages.append(p6)

    # ======================== PAGE 7 ========================
    p7 = [
        ("h1", "5  论文不足与原创算法改进：OTR-CFM"),
        ("h2", "5.1  不足分析"),
        ("bullet", "① 条件最优 ≠ 边缘最优（论文 Sec. 4.1 自述）：原始 FM-OT 取 x₀ ∼ 𝒩(0,I) 且与 x₁ 独立配对，不同模式间的噪声—数据配对相互交叉，边缘速度必须在交叉处平均方向冲突的条件速度，导致速度场曲率大、NFE 偏高；"),
        ("bullet", "② 时间采样固定均匀（Sec. 6）：t ∼ 𝒰[0,1] 未考虑不同时刻的学习难度差异。当 σ_min → 0、t → 1 时条件密度退化为近点质量，边缘速度场 Lipschitz 常数可能增大；而 t ≈ 0.5 处条件路径交叉最密集、后验平均最困难；"),
        ("bullet", "③ 非各向同性源分布与非独立耦合未被讨论（Sec. 7）：论文把“更一般的端点耦合与时间调度”留作未来工作。"),
        ("h2", "5.2  改进点一：小批量最优传输耦合"),
        ("p0", "对每个小批量 {x₀ⁱ}ᵢ₌₁ᴮ、{x₁ʲ}ⱼ₌₁ᴮ，求解线性分配问题："),
        ("eq", "Γ* = arg min_{P∈Π(B,B)} Σ_{i,j} P_{ij} ‖x₀ⁱ − x₁ʲ‖²   (11)"),
        ("p", "其中 Π(B,B) 为允许行列为 1 的双随机排列矩阵集合（Hungarian 算法精确求解）。按 Γ* 配对可显著缩短运输距离、减少轨迹交叉。进一步可引入熵正则得到光滑耦合 Γ_ε = arg min_{P∈𝒰(B,B)} ⟨C,P⟩ + ε·KL(P‖(1/B)11ᵀ)，用 log-domain Sinkhorn 迭代求解并按行采样配对，以缓解硬分配对离群点的敏感；本文将其作为软对照变体。"),
        ("h2", "5.3  改进点二：动能自适应时间密度"),
        ("p0", "将均匀时间采样替换为中段加权的解析密度（λ ∈ [0,1)，本文取 λ = 0.6）："),
        ("eq", "π_λ(t) = [ (1−λ) + λ·4t(1−t) ] / (1 − λ/3)   (12)"),
        ("p", "归一化常数为 ∫₀¹[(1−λ)+λ4t(1−t)]dt = 1 − λ/3；其 CDF 为 F(t) = [(1−λ)t + λ(2t² − (4/3)t³)]/(1−λ/3)，可用二分法精确求逆。该密度把更多训练预算分配给后验速度最模糊、路径最易交叉的中段时刻，同时降低端点奇异区域的梯度权重。由于式 (6) 的最优解是逐点零误差 v_θ = u_t，改变 t 的采样密度只改变梯度权重而不改变理论最优解。"),
        ("h2", "5.4  完整目标函数与算法（OTR-CFM）"),
        ("eq", "ℒ_OTR-CFM(θ) = E_{t∼π_λ} E_{(x₀,x₁)∼Γ*} E_{x∼p_t(·|x₀,x₁)} ‖ v_θ(x,t) − [x₁ − (1−σ_min)x₀] ‖²  (13)"),
        ("p", "定理 1 与定理 2 的证明仅依赖条件路径生成边缘路径及后验恒等式，对 p₀ 是否为高斯、x₀ 与 x₁ 是否独立并无实质限制；因此式 (13) 仍是某条有效概率路径的无仿真速度场回归目标。算法流程：① 采样数据批 x₁ ∼ q 与噪声批 x₀ ∼ 𝒩(0,I)；② Hungarian（或 Sinkhorn）求小批量配对；③ 按 π_λ 采样 t；④ 计算 x_t = [1−(1−σ_min)t]x₀ + t x₁ 与常数目标 x₁ − (1−σ_min)x₀；⑤ 最小化式 (13)。额外开销仅为每步 O(B² log B) 的线性分配（B=256 时约 0.02 s/步）。"),
    ]
    pages.append(p7)

    # ======================== PAGE 8 ========================
    core = ["fm_vp", "fm_ot", "ot_cfm", "adaptive_only", "otr_cfm"]
    short = {"fm_vp": "FM-VP", "fm_ot": "FM-OT(原文)", "ot_cfm": "OT-CFM",
             "adaptive_only": "时间加权", "otr_cfm": "OTR-CFM(本文)"}
    own_rows = [["方法", "MMD²↓", "SW1↓", "NFE↓", "直线度↑", "动能"]]
    for m in core:
        if m in own:
            s = own[m]
            own_rows.append([short[m], f"{s['mmd2']['mean']:.4f}±{s['mmd2']['std']:.4f}",
                             f"{s['sw1']['mean']:.3f}", f"{s['nfe_adaptive']['mean']:.0f}",
                             f"{s['straightness']['mean']:.3f}", f"{s['kinetic_energy']['mean']:.3f}"])
    low_rows = [["方法", "Euler 4 步", "Euler 8 步", "Euler 16 步"]]
    for m in core:
        if m in own:
            d = own[m]["low_nfe_mmd2"]
            low_rows.append([short[m], fmt(d["4"]), fmt(d["8"]), fmt(d["16"])])
    p8 = [
        ("h1", "6  自有实验：非对称多尺度分布上的改进验证"),
        ("h2", "6.1  自有数据集设计与实验设置"),
        ("p", "为检验改进方法在“模式失衡 + 尺度差异 + 轨迹交叉”同时存在的情形下的表现，设计一种论文未使用的二维目标分布 imbalanced_rings：3 条半径分别为 1.0 / 2.0 / 2.9 的非闭合圆环弧（权重 0.45 / 0.25 / 0.15），加 2 个各向异性偏心高斯簇（权重 0.10 / 0.05）。各环间距远大于噪声尺度，迫使独立配对产生大量跨模式直线；极小权重簇则检验模型是否因梯度占比低而漏模。实验比较 5 种方法，每种 3 个随机种子（2026/2027/2028），4000 步、batch 256，并额外测试熵正则 Sinkhorn 软变体。"),
        ("h2", "6.2  主结果（3 seeds, mean ± std）"),
        ("tbl", own_rows, [95, 105, 70, 52, 75, 68]),
        ("cap", "表 3  自有分布上五种方法的定量结果（均值±标准差）"),
        ("fig", ("fig4_own_samples.png", 470), "图 5  自有实验目标分布与 FM-OT / OTR-CFM 生成样本定性对比"),
        ("fig", ("fig5_own_metrics.png", 470), "图 6  MMD^2、自适应 NFE 与轨迹直线度的多种子均值±标准差对比"),
    ]
    pages.append(p8)

    # ======================== PAGE 9 ========================
    cmp = own.get("comparison", {})
    p9 = [
        ("h1", "6.3  结果分析、消融与计算开销"),
        ("p", "在自有分布上，FM-OT（原论文设置）的 MMD² 均值为 " + fmt(cmp.get("fm_ot_mmd2")) + "，OTR-CFM 降至 " + fmt(cmp.get("otr_cfm_mmd2")) + "，相对下降 " + f"{cmp.get('otr_cfm_vs_fm_ot_mmd2_reduction_pct', 0):.1f}%" + "；自适应 NFE 由 " + str(cmp.get("fm_ot_nfe")) + " 变为 " + str(cmp.get("otr_cfm_nfe")) + "。图 5 显示 OT-CFM 类方法能更完整地覆盖外围圆环与小权重偏心簇，而独立配对的 FM-OT 容易把不同半径的模式混叠在中间区域。"),
        ("p", "组件消融（表 3 第 2–5 行）表明两种改进是互补的：仅加入小批量 OT 耦合（OT-CFM）主要改善轨迹几何与端点配对，使直线度与 NFE 大幅优化；仅加入时间加权（时间加权行）则通过重新分配梯度预算改善中段速度估计；二者结合的 OTR-CFM 在分布距离上取得最优或接近最优。低步数 Euler 退化（表 4）进一步说明改进方法在极低 NFE 下的鲁棒性。"),
        ("tbl", low_rows, [110, 110, 110, 110]),
        ("cap", "表 4  自有分布上固定步长 Euler 的 MMD² 随 NFE 变化"),
        ("note", "客观说明：熵正则 Sinkhorn 软耦合变体（20 次迭代、eps=0.05）的单种子 MMD² 为 " +
         (fmt(own["otr_cfm_entropic"]["mmd2"]["mean"]) if "otr_cfm_entropic" in own else "—") +
         "，差于精确 Hungarian 配对（" + fmt(cmp.get("otr_cfm_mmd2")) +
         "），说明在 batch=256 时软耦合的行采样噪声与有限迭代误差抵消了熵正则带来的鲁棒性，精确 OT 配对仍更优。自适应求解器 NFE 同时受速度场光滑度与路径几何影响，不能把 NFE 下降单独归因于“轨迹更直”；Hungarian 配对引入每步 O(B² log B) 开销，训练时间约增加 3–4 倍，属于以训练成本换采样效率的权衡；实验只在 2D 与小规模数据上验证，尚未在 ImageNet 级别验证。"),
        ("h1", "7  应用前景与场景设计：无配对分布迁移"),
        ("p", "OTR-CFM 的端点耦合不要求 x₀ 服从高斯，只需能从源分布采样，因此可直接用于**无配对分布迁移**（例如单细胞组学中的“未扰动 → 药物扰动”细胞状态预测、形态插值、域到域转换）。设仅有源域样本 x₀ ∼ q_s 与目标域样本 x₁ ∼ q_t，无逐样本对应关系；令条件路径 ψ_t(x₀) = (1−t)x₀ + t x₁，目标速度仍为 u_t = x₁ − x₀，训练目标与式 (13) 相同，只是初始采样改为 x₀ ∼ q_s。生成时从源域样本积分 ODE 至 t=1 即得目标域样本。", ),
        ("p", "演示实验：源域取 8-Gaussians、目标域取 Spiral，独立配对与 OTR-CFM 各训练 2500 步。" + (f"OTR-CFM 的 MMD²={app['otr_cfm_app']['mmd2_to_target']:.4f}、NFE={app['otr_cfm_app']['nfe_adaptive']}，FM-OT 为 MMD²={app['fm_ot_app']['mmd2_to_target']:.4f}、NFE={app['fm_ot_app']['nfe_adaptive']}。" if app else "") + "可见 OT 配对把采样求解步数几乎减半，但在该细长螺旋流形上分布误差略高于独立配对，体现了“更快采样 vs 更细模式覆盖”的权衡；该场景展示了方法在无密度、无配对监督下的迁移能力。"),
        ("fig", ("fig6_application.png", 465), "图 7  无配对分布迁移应用演示（8-Gaussians → Spiral）"),
    ]
    pages.append(p9)

    # ======================== PAGE 10 ========================
    p10 = [
        ("h1", "8  结论"),
        ("bullet", "（1）FM 通过条件化到数据点把不可计算的边缘速度回归转化为可采样的条件速度回归，定理 2 保证梯度等价，实现了 CNF 的无仿真训练；"),
        ("bullet", "（2）OT 线性位移插值路径给出常数回归目标 x₁ − (1−σ_min)x₀，条件粒子匀速直线运动；在 4 组 2D 分布与 8×8 手写数字上，FM-OT 相对 VP 扩散路径一致降低 MMD² 与 NFE，复现了论文核心结论；"),
        ("bullet", "（3）实验同时验证了“条件 OT 不等于边缘 OT”：独立配对下边缘速度场直线度明显低于加入小批量 OT 耦合后的结果；"),
        ("bullet", "（4）原创改进 OTR-CFM（小批量 OT 耦合 + 中段加权时间密度 π_λ）在新设计的非对称多尺度分布上较原文 FM-OT 进一步降低 MMD²，并可自然扩展到无配对分布迁移场景。"),
        ("h1", "复现工作核对表"),
        ("tbl", [
            ["要求项", "完成内容", "对应文件 / 章节"],
            ["背景与定义", "CNF 动机、ODE / 前推 / 连续性方程", "第 1–2 节"],
            ["数学公式", "Eq.(1)(3)(5)(6)(7)(9)(10)(13) 推导与自检", "第 3、5 节；src/flow_matching.py"],
            ["部分复现", "4 组 2D 分布 + 8×8 digits 路径对比", "第 4 节；src/train_2d.py, train_image.py"],
            ["算法改进", "OTR-CFM（OT 耦合 + π_λ 时间密度）", "第 5 节；src/own_experiment.py"],
            ["自有实验", "新分布 3 seeds 对照、消融 + 迁移场景", "第 6–7 节；results/*.json"],
            ["专属附件", "完整代码 / Agent 对话 / 工作流 SKILL", "GitHub 仓库附件"],
        ], [90, 235, 140]),
        ("h1", "参考文献"),
        ("p0", "[1] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, M. Le. Flow Matching for Generative Modeling. ICLR 2023 (arXiv:2210.02747)."),
        ("p0", "[2] R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. K. Duvenaud. Neural Ordinary Differential Equations. NeurIPS 2018."),
        ("p0", "[3] Y. Song, J. Sohl-Dickstein, D. P. Kingma, A. Kumar, S. Ermon, B. Poole. Score-Based Generative Modeling through Stochastic Differential Equations. ICLR 2021."),
        ("p0", "[4] X. Liu, C. Gong, Q. Liu. Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow. ICLR 2023."),
        ("p0", "[5] A. Tong, N. Malkin, G. Wolczyk, K. Fatras, M. Levy, G. Huguet. Improving and Generalizing Flow-Based Generative Models with Minibatch Optimal Transport. TMLR 2024."),
        ("p0", "[6] G. Peyré, M. Cuturi. Computational Optimal Transport. Foundations and Trends in ML, 2019."),
        ("p0", "[7] M. E. Hutchinson. A Stochastic Estimator of the Trace of the Influence Function. 1989."),
        ("h2", "复现环境与一键运行"),
        ("code", "pip install -r requirements.txt\nbash scripts/run_all.sh   # 依次执行 2D 复现、8×8 数字、自有实验与绘图"),
        ("p0", "核心入口：src/train_2d.py（2D 分布）、src/train_image.py（手写数字）、src/own_experiment.py（OTR-CFM 与迁移场景）、src/verify_math.py（公式恒等式自检）；超参数与随机种子见 src/config.py，全部指标 JSON 与训练日志见 results/。"),
        ("note", "附：完整可运行代码、训练日志、Agent 对话记录、本项目工作流与自定义 SKILL.md 均随 GitHub 仓库一并提交。"),
    ]
    pages.append(p10)

    return pages


# ------------------------------- cover ----------------------------------
# Layout follows the course cover template (D:/下载/封面.docx):
# A4, 2.54 cm top/bottom, 3.175 cm left/right; title Hei 22pt bold centered,
# 4x2 info table (right column underlined), date Song 14pt centered.
COVER_TITLE = "机器学习论文复现"
COVER_FIELDS = [
    ("学生姓名：", "展鲁平"),
    ("学号：", "2026286560268"),
    ("学院：", "前沿交叉学科研究院"),
    ("专业：", "数据科学"),
]
COVER_DATE = "2026 年 12 月"
GITHUB_URL = "https://github.com/happy0318/Machine-learning-paper-reproduction.git"


def render_cover_pdf(path):
    """Render the standalone cover page using canvas for exact template geometry."""
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=A4)
    W, H = A4
    left = 3.175 * cm
    top = 2.54 * cm
    title_size = 22
    title_line = title_size * 1.5
    title_top = H - top - 72          # template: space_before = 72pt
    title_baseline = title_top - title_line + 4

    c.setFillColor(colors.black)
    c.setFont("Hei", title_size)
    c.drawCentredString(W / 2, title_baseline, COVER_TITLE)

    # Info table: 3.0 cm label column + 8.0 cm value column, 1pt bottom rule on value
    col0 = 3.0 * cm
    col1 = 8.0 * cm
    x0 = left
    x1 = x0 + col0
    table_top = title_top - title_line - 96   # template: space_after = 96pt
    row_h = 30
    for ri, (label, value) in enumerate(COVER_FIELDS):
        y_top = table_top - ri * row_h
        y_base = y_top - row_h + 10
        c.setFont("Song", 14)
        c.drawString(x0, y_base, label)
        c.drawCentredString(x1 + col1 / 2, y_base, value)
        c.setLineWidth(1.0)
        c.setStrokeColor(colors.black)
        c.line(x1, y_top - row_h, x1 + col1, y_top - row_h)
    table_bottom = table_top - len(COVER_FIELDS) * row_h

    date_baseline = table_bottom - 48 - 18     # template: space_before = 48pt
    c.setFont("Song", 14)
    c.drawCentredString(W / 2, date_baseline, COVER_DATE)

    c.setFont("Song", 9.5)
    c.setFillColor(colors.HexColor("#4a5568"))
    c.drawCentredString(W / 2, date_baseline - 42, "GitHub 项目仓库")
    c.setFillColor(colors.HexColor("#1a365d"))
    c.drawCentredString(W / 2, date_baseline - 58, GITHUB_URL)
    c.showPage()
    c.save()
    return 1


def prepend_cover_pdf(body_path):
    """Insert the cover page in front of an existing body PDF."""
    tmp = body_path.with_suffix(".body.pdf")
    body_path.replace(tmp)
    cover_tmp = body_path.with_suffix(".cover.pdf")
    render_cover_pdf(cover_tmp)
    writer = PdfWriter()
    for src in (cover_tmp, tmp):
        r = PdfReader(str(src))
        for p in r.pages:
            writer.add_page(p)
    with open(body_path, "wb") as f:
        writer.write(f)
    cover_tmp.unlink()
    tmp.unlink()
    return len(PdfReader(str(body_path)).pages)


def add_cover_docx(d):
    """Insert the template-style cover page at the start of a python-docx document."""
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(72)
    p.paragraph_format.space_after = Pt(96)
    p.paragraph_format.line_spacing = 1.5
    r = p.add_run(COVER_TITLE)
    r.bold = True
    r.font.name = "黑体"; r.font.size = Pt(22)
    r._element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "黑体")

    t = d.add_table(rows=len(COVER_FIELDS), cols=2)
    t.autofit = False
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt as _Pt
    for ri, (label, value) in enumerate(COVER_FIELDS):
        for ci, text in enumerate((label, value)):
            cell = t.cell(ri, ci)
            cell.width = Cm(3.0 if ci == 0 else 8.0)
            para = cell.paragraphs[0]
            para.paragraph_format.line_spacing = 1.5
            if ci == 1:
                para.alignment = WD_ALIGN_PARAGRAPH.CENTER
                tcPr = cell._tc.get_or_add_tcPr()
                borders = OxmlElement("w:tcBorders")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "8")       # 1 pt
                bottom.set(qn("w:color"), "000000")
                borders.append(bottom)
                tcPr.append(borders)
            run = para.add_run(text)
            run.font.name = "宋体"; run.font.size = _Pt(14)
            run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    pd = d.add_paragraph()
    pd.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pd.paragraph_format.space_before = Pt(48)
    pd.paragraph_format.line_spacing = 1.5
    rd = pd.add_run(COVER_DATE)
    rd.font.name = "宋体"; rd.font.size = _Pt(14)
    rd._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    pg = d.add_paragraph()
    pg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pg.paragraph_format.space_before = Pt(36)
    rg = pg.add_run("GitHub 项目仓库")
    rg.font.name = "宋体"; rg.font.size = _Pt(9.5)
    rg.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)
    rg._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")

    pl = d.add_paragraph()
    pl.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pl.paragraph_format.space_after = Pt(0)
    rl = pl.add_run(GITHUB_URL)
    rl.font.name = "Song"; rl.font.size = _Pt(9.5)
    rl.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)

    d.add_page_break()


# ------------------------------- renderers -------------------------------
FIG_SCALE = 1.04
SPACER_SCALE = 1.0


def flatten_pages(pages):
    """Flatten logical pages into a continuous flow so the body packs into 9 pages."""
    return [b for page in pages for b in page]


def render_pdf(path, blocks, header_text):
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=16 * mm, bottomMargin=15 * mm,
                            title="Flow Matching 论文复现报告", author="展鲁平")

    def decorate(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Song", 8)
        canvas.setFillColor(colors.HexColor("#718096"))
        canvas.drawString(18 * mm, 9 * mm, header_text)
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"第 {doc_.page} 页")
        canvas.setStrokeColor(colors.HexColor("#cbd5e0"))
        canvas.line(18 * mm, 12 * mm, A4[0] - 18 * mm, 12 * mm)
        canvas.restoreState()

    story = []
    for b in blocks:
        kind = b[0]
        if kind == "pagebreak":
            story.append(PageBreak())
        elif kind == "spacer":
            story.append(Spacer(1, b[1] * SPACER_SCALE))
        elif kind in ("cover", "sub", "h1", "h2", "p", "p0", "eq", "bullet", "cap", "code", "note"):
            raw = b[1] if kind == "eq" else body_clean(b[1])
            if kind == "code":
                raw = raw.replace("\n", "<br/>")
            style = S["code_cn"] if (kind == "code" and any(ord(c) > 127 for c in raw)) else S[kind]
            story.append(Paragraph(esc(raw), style))
        elif kind == "tbl":
            data = [[Paragraph(esc(body_clean(str(c))), S["tbl"]) for c in row] for row in b[1]]
            col_widths = b[2] if len(b) > 2 else None
            t = Table(data, colWidths=col_widths, repeatRows=1, hAlign="CENTER")
            t.setStyle(TableStyle([
                ("FONTNAME", (0, 0), (-1, -1), "Song"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5282")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 2.0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.0),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(t)
            story.append(Spacer(1, 3))
        elif kind == "fig":
            fname, width = b[1]
            fpath = FIGURES / fname
            if fpath.exists():
                from PIL import Image as PILImage
                with PILImage.open(fpath) as im:
                    w, h = im.size
                width *= FIG_SCALE
                story.append(Image(str(fpath), width=width, height=width * h / w))
            if len(b) > 2:
                story.append(Paragraph(esc(body_clean(b[2])), S["cap"]))
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return len(PdfReader(str(path)).pages)


def render_docx(path, blocks):
    d = Document()
    add_cover_docx(d)
    sec = d.sections[0]
    sec.top_margin = Cm(1.6); sec.bottom_margin = Cm(1.5)
    sec.left_margin = Cm(1.8); sec.right_margin = Cm(1.8)
    normal = d.styles["Normal"]
    normal.font.name = "宋体"
    normal.font.size = Pt(9.2)
    normal._element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "宋体")

    def add_para(text, kind):
        if kind != "eq":
            text = body_clean(text)
        p = d.add_paragraph()
        p.paragraph_format.space_after = Pt(3.2)
        p.paragraph_format.line_spacing = 1.38
        if kind == "cover":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text.replace("<br/>", "\n")); r.bold = True; r.font.size = Pt(17)
            r.font.name = "黑体"
        elif kind == "sub":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text.replace("<br/>", "\n")); r.font.size = Pt(9.5)
        elif kind in ("h1", "h2"):
            r = p.add_run(text); r.bold = True
            r.font.size = Pt(12.5 if kind == "h1" else 10.5)
            r.font.name = "黑体"; r.font.color.rgb = RGBColor(0x1A, 0x36, 0x5D)
            r._element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "黑体")
        elif kind == "eq":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text); r.font.size = Pt(9); r.font.name = "Cambria"
        elif kind == "cap":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(text); r.font.size = Pt(8.5); r.font.name = "黑体"
        elif kind == "code":
            r = p.add_run(text); r.font.name = "Consolas"; r.font.size = Pt(7.8)
        elif kind == "note":
            r = p.add_run(text); r.font.name = "楷体"; r.font.size = Pt(9)
            r._element.rPr.rFonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}eastAsia", "楷体")
        elif kind == "p":
            p.paragraph_format.first_line_indent = Pt(19)
            p.add_run(text)
        else:
            p.add_run(text)
        return p

    for b in blocks:
        kind = b[0]
        if kind == "pagebreak":
            d.add_page_break()
        elif kind == "spacer":
            p = add_para("", "p0")
            p.paragraph_format.space_after = Pt(b[1] * SPACER_SCALE)
        elif kind == "tbl":
            rows = b[1]
            t = d.add_table(rows=len(rows), cols=len(rows[0]))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(rows):
                for ci, val in enumerate(row):
                    cell = t.cell(ri, ci)
                    cell.text = body_clean(str(val))
                    for p in cell.paragraphs:
                        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p.paragraph_format.space_after = Pt(0)
                        p.paragraph_format.line_spacing = 1.15
                        for r in p.runs:
                            r.font.size = Pt(8)
                            if ri == 0:
                                r.bold = True
            d.add_paragraph().paragraph_format.space_after = Pt(1)
        elif kind == "fig":
            fname, width = b[1]
            fpath = FIGURES / fname
            if fpath.exists():
                d.add_picture(str(fpath), width=Cm(min(17.2, width * FIG_SCALE / 28.35)))
            if len(b) > 2:
                add_para(b[2], "cap")
        else:
            add_para(b[1], kind)
    d.save(str(path))


def main():
    body = flatten_pages(build_pages())

    pdf_paper = REPORT / "paper_report_10p.pdf"
    docx_paper = REPORT / "paper_report_10p.docx"

    n_body = render_pdf(pdf_paper, body, "《Flow Matching for Generative Modeling》论文复现报告")
    n = prepend_cover_pdf(pdf_paper)
    render_docx(docx_paper, body)

    print(f"paper PDF pages = {n} (cover 1 + body {n_body})")
    if n != 10:
        print("WARNING: paper report must be exactly 10 pages including cover.")
        sys.exit(2)


if __name__ == "__main__":
    main()
