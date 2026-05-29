# LASA Handwriting Dataset - Neural ODE with Lyapunov Stability

Implementation of the Proposal: Joint training of Neural ODE with ICNN Lyapunov functions and CBF+CLF inference.

## Directory Structure

```
lasa/
├── LASA_Handwriting_Dataset/    # Download from GitHub
│   ├── Angle.mat
│   ├── BendedLine.mat
│   ├── ... (26 shapes total)
│
├── data.py                       # Data loading utilities
├── models.py                     # Neural ODE and ICNN definitions
├── train.py                      # Stage 1: Joint training
├── eval.py                       # Stage 2: CBF+CLF inference
├── visualize.py                  # Visualization utilities (ALL ENGLISH COMMENTS)
├── test_visualization.py         # Quick test suite (ALL ENGLISH COMMENTS)
└── results/                      # Output directory (created automatically)
    ├── Angle_comprehensive.png
    ├── Angle_with_obstacles.png
    ├── lasa_multiple_shapes.png
    └── ...
```

## Quick Start

### 1. Download LASA Dataset

```bash
cd lasa
git clone https://github.com/khansari/LASA_Handwriting_Dataset.git
cd ..
```

This downloads 26 handwriting shapes with 7 demonstrations each.

### 2. Test Data Loading and Visualization

```bash
cd lasa
python test_visualization.py
```

This runs 4 quick tests:
- ✓ Data loading (normalized)
- ✓ Raw data loading
- ✓ Available shapes listing
- ✓ Visualization generation

### 3. View Visualizations

```bash
python visualize.py
```

Generates and displays:
- **Comprehensive visualization** (4 subplots): trajectories, data points, vector field, statistics
- **Multiple shapes** comparison (2×3 grid)
- **Trajectories with obstacles** (for Stage 2 inference)

All figures saved to `./results/`

## File Descriptions

### `data.py`
```python
from data import load_lasa

# Load normalized data (for training)
positions, velocities, goal = load_lasa('Angle')
# positions: (N, 2) - normalized positions
# velocities: (N, 2) - normalized velocities
# goal: (2,) - target point
```

### `visualize.py` (ALL COMMENTS IN ENGLISH)
Key functions:
- `load_lasa_raw()` - Load unnormalized data for visualization
- `visualize_lasa_comprehensive()` - 4-subplot visualization
- `visualize_multiple_shapes()` - Compare 6 shapes side-by-side
- `visualize_with_obstacles()` - Show trajectories with obstacle circles
- `get_available_shapes()` - List all available LASA shapes

### `models.py`
Contains implementations of:
- `NeuralODE` - Continuous-time dynamics model
- `ICNN` - Input Convex Neural Network for Lyapunov function

### `train.py`
Stage 1 implementation:
- Joint training of Neural ODE and ICNN Lyapunov function
- Task loss: $L_{task} = E[\|f_\theta(x) - \dot{x}_{demo}\|^2]$
- Lyapunov loss: $L_{Lyap} = E[\max(0, \nabla V \cdot f_\theta + \kappa V)]$

### `eval.py`
Stage 2 implementation:
- CBF+CLF parameter modification via quadratic programming
- QP formulation includes both safety and convergence constraints
- Runtime correction of output layer weights

## Visualization Examples

### 1. Comprehensive Visualization

4 subplots for understanding LASA data:

```
┌─────────────────────┬─────────────────────┐
│  All Trajectories   │  (x, ẋ) Point Pairs │
│  (colored by demo)  │  (colored by |ẋ|)   │
├─────────────────────┼─────────────────────┤
│  Vector Field       │    Statistics       │
│  (streamplot)       │    (histogram)      │
└─────────────────────┴─────────────────────┘
```

Shows:
- How 7 demonstrations overlap
- Data point density in state space
- Learned velocity vector field
- Velocity magnitude distribution

### 2. Multiple Shapes Comparison

```
Angle    BendedLine   CShape
Circle   CurlyLoop    Curve
```

6 different handwriting patterns, useful for:
- Understanding shape diversity
- Testing generalization to different shapes
- Visual verification of data loading

### 3. With Obstacles

Trajectories with circular obstacles placed at:
- 1/3 of trajectory length
- 2/3 of trajectory length

Red shaded circles with markings show obstacle positions and radii.

## Key Data Properties

For LASA 'Angle' shape:
- **7 demonstrations** - Each learner wrote the shape once
- **~700 data points** - Total across all demonstrations
- **2D state** - (x₁, x₂) position only
- **Position range** - Typically [-0.5, 0.5] meters (varies by shape)
- **Velocity range** - Varies; large at beginning, small near goal
- **Common goal** - All trajectories converge to same target point

## Normalization

Data is automatically normalized:
```
x_normalized = (x - mean) / std
ẋ_normalized = ẋ / std
goal_normalized = (goal - mean) / std
```

This ensures:
- Numerical stability during training
- Fair scaling between position and velocity
- Consistent across all shapes

## Next Steps

1. ✓ **Data visualization** (you are here)
2. **Stage 1 training** - `python train.py`
   - Train Neural ODE + ICNN jointly
   - Monitor both task and Lyapunov losses
   - Save trained models

3. **Stage 2 evaluation** - `python eval.py`
   - Load trained models
   - Place obstacles on trajectory
   - Run CBF+CLF QP at each timestep
   - Evaluate: safety, convergence, accuracy, parameter modification

4. **Comparison experiments**
   - Baseline: Neural ODE only
   - CBF-only: Original Xiao et al. [3] method
   - CBF+CLF: Your contribution

## Dependencies

```bash
pip install torch torchdiffeq scipy matplotlib numpy cvxopt qpth
```

## References

- **Xiao et al. [3]**: "On the Forward Invariance of Neural ODEs" (2023)
- **LyaNet [1]**: "A Lyapunov Framework for Training Neural ODEs" (2022)
- **ICNN [5]**: "Input Convex Neural Networks" (2017)
- **LASA Dataset**: Khansari-Zadeh & Billard

## Notes

- All comments in code are in **English** as per requirements
- Visualization uses `matplotlib` - can be run headless with `Agg` backend
- Raw data kept unnormalized in visualization for better understanding
- Obstacles automatically placed; can be customized in `visualize_with_obstacles()`

## Troubleshooting

**Problem**: `ModuleNotFoundError: No module named 'data'`
- **Solution**: Make sure you're running scripts from `lasa/` directory

**Problem**: Data files not found
- **Solution**: Ensure `./LASA/` directory exists with `.mat` files
- Run: `git clone https://github.com/khansari/LASA_Handwriting_Dataset.git` in `lasa/` folder

**Problem**: Visualization doesn't display
- **Solution**: Ensure matplotlib is installed and you're running in a GUI environment
- For headless servers, use: `matplotlib.use('Agg')` (already in test script)

## Authors

Implementation for MEAM 6230 Final Project
- Neural ODE architecture
- ICNN Lyapunov function design
- CBF+CLF quadratic programming



`python eval.py --shape Angle --obs-radius 0.04 --alpha-cbf 0.3 --c-V 0.3 --n-steps 2000`
