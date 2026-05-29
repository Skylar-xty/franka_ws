"""
两步诊断：区分 "调参问题" vs "架构天花板"。

第一步: 检查 demo 速度场的"函数性"
  对每个 demo 点找 K 近邻，看它们的速度方向是否一致。
  如果同一区域的 demo 速度方向矛盾 → 任何 ẋ = f(x) 都装不下 → 架构天花板。
  如果一致 → demo 在原则上可以被 first-order DS 表达。

第二步: 纯回归 baseline (无 V_phi、无投影、无 penalty)
  用一个普通 MLP 直接拟合 f(x) ≈ v_demo。
  这是 v2 架构能达到的"理论最低 L_task"——
  如果这个都降不下来，问题不在 CLF/CBF/penalty。

判断:
  ambiguity 高 + 纯回归 L_task 高 → 架构天花板，需要换方法（diffeomorphism/phase var/mixture DS）。
  ambiguity 低 + 纯回归 L_task 低 → demo 可表达，v2 的 plateau 是 CLF/CBF/penalty 调参问题，可调。
  ambiguity 低 + 纯回归 L_task 高 → 网络容量或学习率问题。

Usage:
  cd lasa/v2 && python _diagnose_ceiling.py --shape Sshape
"""

import sys
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import torch
import torch.nn as nn

from data_loader.data import load_lasa


def demo_ambiguity_check(positions, velocities, k=10):
    """对每个 demo 点找 K 近邻，看速度方向一致性。"""
    X = positions.numpy() if isinstance(positions, torch.Tensor) else np.asarray(positions)
    V = velocities.numpy() if isinstance(velocities, torch.Tensor) else np.asarray(velocities)

    n = X.shape[0]
    # brute-force k-NN (n=数千，够用了)
    dist_sq = ((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(dist_sq, np.inf)
    knn_idx = np.argsort(dist_sq, axis=1)[:, :k]                  # (n, k)

    # 速度方向单位向量
    v_norm = np.linalg.norm(V, axis=1, keepdims=True)
    v_unit = V / (v_norm + 1e-8)

    # 每个点和它 k 个最近邻的速度方向余弦相似度
    nb_unit = v_unit[knn_idx]                                      # (n, k, 2)
    cos_sims = (nb_unit * v_unit[:, None, :]).sum(axis=2)         # (n, k)

    # ambiguity = 1 - mean cosine sim, 0=完美对齐, 1=正交, 2=完全相反
    ambiguity = 1.0 - cos_sims.mean(axis=1)
    nb_dist = np.sqrt(np.take_along_axis(dist_sq, knn_idx, axis=1)).mean(axis=1)

    print("=" * 60)
    print("STEP 1: Demo velocity field 'function-ness' check")
    print("=" * 60)
    print(f"  K = {k} nearest neighbors per demo point")
    print(f"  Mean neighbor distance: {nb_dist.mean():.4f}")
    print()
    print(f"  Mean ambiguity: {ambiguity.mean():.4f}  (0=perfect, 1=orthogonal, 2=opposite)")
    print(f"  Max ambiguity:  {ambiguity.max():.4f}")
    print()
    print(f"  Points with ambiguity > 0.1 (mild disagreement): "
          f"{(ambiguity > 0.1).mean() * 100:5.1f}%")
    print(f"  Points with ambiguity > 0.3 (significant):       "
          f"{(ambiguity > 0.3).mean() * 100:5.1f}%")
    print(f"  Points with ambiguity > 1.0 (orthogonal+):       "
          f"{(ambiguity > 1.0).mean() * 100:5.1f}%")
    print()

    if ambiguity.mean() < 0.05 and (ambiguity > 0.3).mean() < 0.02:
        print("  ✓ Demo is well-behaved as a function ẋ = f(x).")
        ambig_verdict = 'low'
    elif ambiguity.mean() < 0.2 and (ambiguity > 1.0).mean() < 0.05:
        print("  ⚠ Demo has mild ambiguity — function-fit harder but possible.")
        ambig_verdict = 'medium'
    else:
        print("  ✗ Demo is multi-valued — first-order autonomous DS CAN'T fit it.")
        ambig_verdict = 'high'
    print()
    return ambig_verdict


def pure_regression_baseline(positions, velocities, n_epochs=10000, lr=1e-3,
                             hidden_dim=128, device='cpu'):
    """纯 MLP 回归 f(x) ≈ v，无 V_phi、无投影、无 penalty。"""
    print("=" * 60)
    print("STEP 2: Pure-regression baseline (no projection, no penalty)")
    print("=" * 60)
    print(f"  MLP h={hidden_dim}, n_epochs={n_epochs}, lr={lr}")

    positions = torch.as_tensor(positions, dtype=torch.float32, device=device)
    velocities = torch.as_tensor(velocities, dtype=torch.float32, device=device)

    net = nn.Sequential(
        nn.Linear(2, hidden_dim), nn.Softplus(),
        nn.Linear(hidden_dim, hidden_dim), nn.Softplus(),
        nn.Linear(hidden_dim, 2),
    ).to(device)

    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    final_loss = None
    for epoch in range(n_epochs + 1):
        pred = net(positions)
        loss = ((pred - velocities) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % max(1, n_epochs // 10) == 0:
            print(f"    epoch {epoch:5d}: L_task = {loss.item():.6f}")
        final_loss = loss.item()
    print()
    print(f"  Final pure-regression L_task: {final_loss:.6f}")
    print()

    if final_loss < 0.05:
        print("  ✓ MLP fits demo well — first-order DS is sufficient.")
        regr_verdict = 'low'
    elif final_loss < 0.3:
        print("  ⚠ MLP partially fits — capacity or LR may need tuning.")
        regr_verdict = 'medium'
    else:
        print("  ✗ MLP can't fit demo — geometric ceiling confirmed.")
        regr_verdict = 'high'
    print()
    return final_loss, regr_verdict


def verdict(ambig, regr):
    print("=" * 60)
    print("VERDICT")
    print("=" * 60)
    if ambig == 'low' and regr == 'low':
        print("  ✓✓ Demo expressible + MLP fits → v2 plateau is TUNING.")
        print("     Likely culprits: λ_proj 拔河, α 太小, V_phi 学得慢.")
        print("     Action: 关 --lambda-proj, 调大 --alpha 到 0.1, 加更多 epoch.")
    elif ambig == 'low' and regr != 'low':
        print("  ⚠✗ Demo OK but MLP can't fit → CAPACITY or OPTIMIZATION 问题.")
        print("     Action: 加 hidden_dim, 调 lr, 检查 normalization.")
    elif ambig != 'low' and regr == 'low':
        print("  ⚠✓ Demo ambiguous但 MLP 还是拟合了 → 多 demo 取了均值.")
        print("     L_task 可降低但 rollout 会沿 mean-direction 走, 可能跟单个 demo 不像.")
        print("     Action: 接受这个均值行为或换 phase-conditioned DS.")
    else:
        print("  ✗✗ Demo multi-valued + MLP fail → 真正的 ARCHITECTURAL CEILING.")
        print("     Action: 必须换方法.")
        print("       - Diffeomorphism (Goal-conditioned NODE 那篇)")
        print("       - Phase variable: ẋ = f(x, s)")
        print("       - LPV-DS / mixture DS")
        print("     v2 当前架构不可能拟合到低 L_task.")
    print()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape', type=str, default='Sshape')
    parser.add_argument('--data-dir', type=str, default=None)
    parser.add_argument('--n-epochs', type=int, default=10000)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--knn-k', type=int, default=10)
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")

    positions, velocities, goal = load_lasa(args.shape, args.data_dir,
                                            use_torch=True)
    print(f"Shape: {args.shape}")
    print(f"Demo points: {len(positions)}\n")

    ambig = demo_ambiguity_check(positions, velocities, k=args.knn_k)
    final_loss, regr = pure_regression_baseline(
        positions, velocities,
        n_epochs=args.n_epochs, lr=args.lr,
        hidden_dim=args.hidden_dim, device=device)
    verdict(ambig, regr)
