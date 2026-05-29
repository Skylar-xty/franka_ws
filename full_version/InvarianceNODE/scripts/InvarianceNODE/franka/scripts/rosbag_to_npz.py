"""Convert a kinesthetic-teaching rosbag into a Franka demo .npz.

Reads /franka_state_controller/franka_states and extracts:
  g  (T, 4, 4)  end-effector pose in base frame (from O_T_EE)
  xi (T, 6)     body twist [v, omega] (from O_dP_EE)
  q  (T, 7)     joint positions
  t  (T,)       monotonically increasing seconds (re-zeroed to start)

Usage:
  python -m franka.scripts.rosbag_to_npz \
      --bag demos/reach_001.bag \
      --out demos/reach_001.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    import rosbag
    HAVE_ROSBAG = True
except ImportError:
    HAVE_ROSBAG = False


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bag', required=True, help='input .bag')
    ap.add_argument('--out', required=True, help='output .npz')
    ap.add_argument('--topic', default='/franka_state_controller/franka_states')
    ap.add_argument('--decimate', type=int, default=1,
                    help='keep every Nth message (1 = no decimation)')
    ap.add_argument('--start-trim', type=float, default=0.0,
                    help='seconds to drop from the beginning (settle time)')
    ap.add_argument('--end-trim', type=float, default=0.0,
                    help='seconds to drop from the end')
    return ap.parse_args()


def main():
    args = parse_args()
    if not HAVE_ROSBAG:
        raise RuntimeError(
            "rosbag not importable. Run inside a sourced ROS environment."
        )

    g_list, xi_list, q_list, t_list = [], [], [], []
    bag = rosbag.Bag(args.bag, 'r')
    print(f"Reading {args.bag} (topic={args.topic})...")

    n_total = bag.get_message_count(topic_filters=[args.topic])
    print(f"Total messages: {n_total}")

    for i, (_, msg, t_ros) in enumerate(bag.read_messages(topics=[args.topic])):
        if i % args.decimate != 0:
            continue
        # FrankaState.O_T_EE is column-major flat 16
        g = np.array(msg.O_T_EE, dtype=np.float64).reshape(4, 4, order='F')
        xi = np.array(msg.O_dP_EE, dtype=np.float64)
        q = np.array(msg.q, dtype=np.float64)
        ts = msg.header.stamp.to_sec() if msg.header.stamp.to_sec() > 0 \
             else t_ros.to_sec()
        g_list.append(g)
        xi_list.append(xi)
        q_list.append(q)
        t_list.append(ts)
    bag.close()

    if not g_list:
        raise RuntimeError(f"No messages on {args.topic} in {args.bag}")

    t = np.array(t_list, dtype=np.float64)
    t -= t[0]
    keep = (t >= args.start_trim) & (t <= t[-1] - args.end_trim)
    if keep.sum() < 5:
        raise RuntimeError("Trimming left fewer than 5 samples.")

    g = np.stack(g_list, axis=0)[keep]
    xi = np.stack(xi_list, axis=0)[keep]
    q = np.stack(q_list, axis=0)[keep]
    t = t[keep] - t[keep][0]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, g=g, xi=xi, q=q, t=t)

    print(f"Saved {len(g)} samples ({t[-1]:.2f} s) -> {out}")
    print(f"  start p: {g[0, :3, 3].round(3).tolist()}")
    print(f"  end   p: {g[-1, :3, 3].round(3).tolist()}")
    print(f"  path length: "
          f"{float(np.linalg.norm(np.diff(g[:, :3, 3], axis=0), axis=-1).sum()):.3f} m")


if __name__ == '__main__':
    main()
