"""franka — SE(3) HJB safety filter for the Franka Emika Panda.

This package provides:
  - Offline SE(3) Stage-1/2 training (model.py, value_model.py, train_*)
  - Real-time deployment loop (online_filter.py + ros_bridge / envelope / tracker)
  - Demo data pipeline (data_loader.py + scripts/rosbag_to_npz.py)
  - Experiment runners (scripts/run_e*_*.py)

Algorithm internals (Stage-1 NODE, ICNN, V_theta, safety_filter math) are
stubbed — port from ../lasa/ adapting to SE(3) per the design notes.
"""

__version__ = "0.0.1-skeleton"
