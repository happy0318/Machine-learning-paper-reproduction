# 论文精读笔记：Flow Matching for Generative Modeling

**Lipman, Chen, Ben-Hamu, Nickel, Le (Meta AI & Weizmann Institute), ICLR 2023, arXiv:2210.02747**

## 1. 问题与动机

连续归一化流（CNF）用 ODE $\dot x_t = v_t(x_t)$ 把先验分布输运到数据分布，表达能力强于扩散模型可表示的路径族，但传统最大似然训练必须对 ODE 数值积分并沿求解器反传（Grathwohl et al., 2018），代价高且受数值误差影响。已有无仿真（simulation-free）方法或需估计高维积分，或梯度有偏。

本文的核心问题是：**能否直接指定一条从噪声到数据的概率路径 $p_t$，并用无仿真的回归损失学习生成该路径的速度场？** 难点在于数据分布 $q(x_1)$ 密度未知，故边缘速度 $u_t(x)$ 通常不可计算。

## 2. 形式化定义与方程核对（按原文编号）

- **概率流 ODE** (Eq. 1)：$\frac{d}{dt}\phi_t(x)=v_t(\phi_t(x))$，$\phi_0(x)=x$；$p_t=[\phi_t]_\# p_0$，目标 $p_1\simeq q$。
- **连续性方程** (Eq. 26)：$\partial_t p_t + \nabla\cdot(p_t v_t)=0$，这是"速度场生成密度"的充要局部条件。
- **FM 目标** (Eq. 5)：$\mathcal L_{FM}(\theta)=\mathbb E_{t\sim\mathcal U[0,1],\,x\sim p_t}\|v_t(x)-u_t(x)\|^2$。
- **条件路径与边缘化** (Eq. 6, 8)：$p_t(x)=\int p_t(x|x_1)q(x_1)\,dx_1$；
  $u_t(x)=\int u_t(x|x_1)\frac{p_t(x|x_1)q(x_1)}{p_t(x)}dx_1$（注意是**后验加权平均**，不是对 $u_t(x|x_1)$ 直接平均）。
- **定理 1**：若每个 $u_t(\cdot|x_1)$ 生成 $p_t(\cdot|x_1)$，则上式 $u_t$ 生成 $p_t$（Leibniz 交换积分与微分）。
- **CFM 目标** (Eq. 9)：$\mathcal L_{CFM}(\theta)=\mathbb E_{t\sim U[0,1],\,x_1\sim q,\,x\sim p_t(\cdot|x_1)}\|v_t(x)-u_t(x|x_1)\|^2$。
- **定理 2（梯度等价）**：在 $p_t(x)>0$、尾衰减充分快、$u_t,v_t,\nabla_\theta v_t$ 有界条件下，
  $\mathcal L_{CFM}(\theta)=\mathcal L_{FM}(\theta)+C$（$C$ 与 $\theta$ 无关），故 $\nabla_\theta\mathcal L_{CFM}=\nabla_\theta\mathcal L_{FM}$。
- **高斯条件路径** (Eq. 10–15)：$p_t(x|x_1)=\mathcal N(\mu_t(x_1),\sigma_t(x_1)^2I)$，仿射流 $\psi_t(x_0)=\sigma_t(x_1)x_0+\mu_t(x_1)$，
  唯一条件速度 $u_t(x|x_1)=\frac{\sigma'_t(x_1)}{\sigma_t(x_1)}(x-\mu_t(x_1))+\mu'_t(x_1)$（定理 3）。
- **Example I（反向 VP 扩散路径）**：$\mu_t=e^{-T(t)/2}x_1,\ \sigma_t=\sqrt{1-e^{-T(t)}}$；对应的条件速度即概率流 ODE 速度（Appendix D）。
- **Example II（OT 位移插值路径, Eq. 20–23）**：$\mu_t=tx_1,\ \sigma_t=1-(1-\sigma_{\min})t$，
  $u_t(x|x_1)=\frac{x_1-(1-\sigma_{\min})x}{1-(1-\sigma_{\min})t}$；代入 $x=\psi_t(x_0)$ 得**常数目标**
  $u_t(\psi_t(x_0)|x_1)=x_1-(1-\sigma_{\min})x_0$。此为 $\mathcal N(0,I)$ 与 $\mathcal N(x_1,\sigma_{\min}^2I)$ 之间的 McCann 位移插值。
- **采样**：从 $x_0\sim\mathcal N(0,I)$ 积分 $\dot x_t=v_\theta(x_t,t)$ 至 $t=1$；似然由瞬时变量变换 + Hutchinson 迹估计（Appendix C）。

## 3. 论文原文主要实验（Table 1，作为复现参照）

同一 U-Net、同超参、同迭代数，dopri5 (atol=rtol=1e-5)，NFE 为 50k 样本平均函数评估次数：

| 数据集 | 方法 | NLL (BPD)↓ | FID↓ | NFE↓ |
|---|---|---|---|---|
| CIFAR-10 | DDPM / SM / ScoreFlow | 3.12 / 3.16 / 3.09 | 7.48 / 19.94 / 20.78 | 274 / 242 / 428 |
| CIFAR-10 | FM w/ Diffusion | 3.10 | 8.06 | 183 |
| CIFAR-10 | **FM w/ OT** | **2.99** | **6.35** | **142** |
| ImageNet-32 | DDPM / FM w/ Diffusion / **FM w/ OT** | 3.54 / 3.54 / **3.53** | 6.99 / 6.37 / **5.02** | 262 / 193 / **122** |
| ImageNet-64 | DDPM / FM w/ Diffusion / **FM w/ OT** | 3.32 / 3.33 / **3.31** | 17.36 / 16.88 / **14.45** | 264 / 187 / **138** |

低 NFE 固定步长（Fig. 7）：FM-OT 达到同等像素 MSE 只需扩散模型约 60% 的函数评估次数。
条件超分（Table 2, ImageNet 64→256）：FM-OT 的 FID 3.4 / IS 200.8 优于 SR3 的 5.2 / 180.1，但 PSNR/SSIM 略低。

## 4. 原文自述局限与可切入的改进空间

1. **Sec. 4.1 明确否定**：条件路径是两高斯间的最优传输，**不意味着边缘速度场是 OT 解**；独立采样 $(x_0,x_1)$ 造成轨迹交叉，边缘场必须平均互相冲突的速度方向。
2. **Sec. 7 展望**：只讨论非各向同性高斯/更一般核，未涉及非独立耦合与非均匀时间调度。
3. **端点病态**：$\sigma_{\min}\to 0,\ t\to1$ 时条件密度退化，边缘速度场 Lipschitz 常数可能增大；原文采用固定 $t\sim U[0,1]$，未探讨时间加权。
4. **算力限制**：原文 ImageNet 实验需大规模 GPU；本课程复现改用 2D 合成分布 + 8×8 digits，并明确标为"部分复现"。

## 5. 本项目原创改进（OTR-CFM）公式核对

目标：
$$\mathcal L_{\text{OTR-CFM}}(\theta)=\mathbb E_{t\sim\pi_\lambda}\ \mathbb E_{(x_0,x_1)\sim\Gamma_{\text{mini}}}\ \mathbb E_{x\sim p_t(\cdot|x_0,x_1)}\|v_\theta(x,t)-u_t(x|x_1)\|^2$$
其中：
- $\Gamma_{\text{mini}}$：小批量极值 OT 耦合（Hungarian 求解 $\min_{P\in\Pi(B,B)}\sum_{ij}P_{ij}\|x_0^i-x_1^j\|^2$）；软版本用熵正则 Sinkhorn；
- $\pi_\lambda(t)=\frac{(1-\lambda)+\lambda\,4t(1-t)}{1-\lambda/3}$（本实现 $\lambda=0.6$），归一化常数 $\int_0^1[(1-\lambda)+\lambda4t(1-t)]dt=1-\lambda/3$，CDF 可解析求逆。
