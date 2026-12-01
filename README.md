# Advanced Computational Methods

Study notes, worked examples, and research references for scientific computing, machine learning, quantum computing, quantum chemistry, and molecular simulation.

The collection assumes familiarity with Python. For a refresher, start with [MIT OpenCourseWare’s Introduction to Computer Science and Programming in Python](https://ocw.mit.edu/courses/6-0001-introduction-to-computer-science-and-programming-in-python-fall-2016/) and the [computational thinking notes](docs/foundations/computational-thinking.md).

## Study tracks

| Track | Coverage |
| --- | --- |
| [Foundations](docs/README.md#foundations) | Computational thinking, learning practices, complexity, and graph theory |
| [Numerical methods](docs/README.md#numerical-methods) | Nonlinear fitting, Jacobians, covariance, and parameter uncertainty |
| [Machine learning](docs/README.md#machine-learning) | Statistical models, neural networks, graph learning, and physics-informed methods |
| [Quantum computing](docs/README.md#quantum-computing) | Qubits, quantum algorithms, optimization, simulation, and quantum machine learning |
| [Quantum chemistry](docs/README.md#quantum-chemistry) | Electronic structure, molecular interactions, charge transfer, spectroscopy, and photophysics |
| [Molecular simulation](docs/README.md#molecular-simulation) | Molecular dynamics, force fields, enhanced sampling, and GROMACS topology preparation |
| [Scientific Python](docs/README.md#scientific-python) | Scientific interfaces and visualization, Numba, and GPU computing |
| [Physics](docs/README.md#physics) | Resonance, microwave simulation, and BCS superconductivity |
| [Projects](docs/README.md#projects) | Symmetry, rotations, and spherical harmonics for molecular graph learning |

The [extended learning roadmap](docs/learning-roadmap.md) includes suggested study sequences and external resources.

## Run an example

With Python installed, run the projectile-motion example from the repository root.

```bash
python -m pip install numpy
python -X utf8 examples/python/projectile_motion.py
```

See the [examples guide](examples/README.md) for dependencies and inputs, the [data guide](data/README.md) for supporting files, and [references](references/) for the de Vries thesis.

## License

The repository includes the [MIT license](LICENSE). The [previous layout](https://github.com/ph7klw76/Advanced_Computational_Methods/tree/c09adb1786aa117b7638bcf49b18db32ef1617db) is preserved in Git history.
