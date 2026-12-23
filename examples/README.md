# Examples

The examples run independently. Install the packages listed for the example you want to use. Graphical examples need a desktop display.

## Python scripts

From the repository root, pass the script path to Python.

```bash
python -X utf8 examples/python/projectile_motion.py
```

| Example | What it does | Dependencies |
| --- | --- | --- |
| [Projectile motion](python/projectile_motion.py) | Computes launch angles with quadratic drag | NumPy |
| [Maze game](python/maze_game.py) | Demonstrates a Tkinter event loop and keyboard input | Tkinter, included with standard desktop Python distributions |
| [Molecular conjugation](python/molecular_conjugation.py) | Visualizes conjugation and colour | PyQt5 |
| [TTA upconversion scripts](https://tta-upconversion-ph7klw76.deepmindwoon.chatgpt.site/#files) | Unlock the [study note](https://tta-upconversion-ph7klw76.deepmindwoon.chatgpt.site/) to download the Python examples | Shared password required. See the note for dependencies. |
| [Double-slit interference](python/double_slit.py) | Visualizes an interference pattern | NumPy, Matplotlib, PyQt5. `qdarkstyle` is optional. |
| [Standing waves](python/standing_waves.py) | Visualizes the infinite potential well and hydrogen orbitals | NumPy, Matplotlib, PyQt5, SciPy |
| [Quantum tunnelling](python/quantum_tunnelling.py) | Animates a wave packet and writes `quantum_tunneling.gif` | `numpy<2.4`, Matplotlib, Pillow |
| [Spin glass](python/spin_glass.py) | Animates energy minimization in a two-dimensional spin glass | NumPy, Matplotlib |
| [Hopfield spin glass](python/hopfield_spin_glass.py) | Animates Hopfield network dynamics | NumPy, Matplotlib |
| [3D molecular graph](python/molecular_graph_3d.py) | Builds a graph from molecular coordinates and exports edges and XYZ files | NumPy, Matplotlib, `networkx<3` |
| [HK4 acceptor mobility](python/hk4_acceptor_mobility.py) | Estimates zero-field mobility using kinetic Monte Carlo | NumPy, `pandas<3`, Matplotlib, SciPy, scikit-learn, Numba |

The last two scripts need user-supplied inputs in the current working directory.

- The molecular graph script reads `npt-HK4.gro` when no `molecule_graph.gpickle` cache exists. The graph, edge lists, and XYZ files are written relative to the working directory.
- The mobility script reads `e-coupling_with_nn_distance.txt` with a header. Its five whitespace-separated columns are `Mol_i`, `Mol_j`, `J_eV`, `distance_nm`, and `angle_deg`, in that order. Its default settings use 500,000 trajectories of up to 20,000 hops each.

## Jupyter notebook

Open [Physics-informed neural networks](notebooks/physics-informed-neural-networks.ipynb) in Jupyter with a Python 3 kernel and PyTorch, NumPy, and Matplotlib installed. It demonstrates learning a damped harmonic oscillator from generated data and is accompanied by the [PINN notes](../docs/machine-learning/physics-informed-neural-networks.md).

The [data guide](../data/README.md) lists the bundled inputs used by examples embedded in the notes.
