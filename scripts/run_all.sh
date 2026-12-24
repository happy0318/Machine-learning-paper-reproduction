#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
echo "=== 1. 论文 2D 分布复现 ==="
for d in 8gaussians spiral moons checkerboard; do
  for m in fm_vp fm_ot ot_cfm; do
    python src/train_2d.py --dataset "$d" --method "$m" --steps 4000 --seed 2026
  done
done
echo "=== 2. 高维图像部分复现（8x8 digits） ==="
for m in fm_vp fm_ot; do
  python src/train_image.py --method "$m" --steps 4000
done
echo "=== 3. 自有实验 + 应用场景 ==="
python src/own_experiment.py --mode all --steps 4000
echo "=== 4. 生成插图与报告 ==="
python src/make_figures.py
python scripts/build_report.py
echo "ALL DONE"
