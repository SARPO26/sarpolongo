# Optimal Staging of a Multistage Rocket: code

Python code behind the calculations, tables and figures of my IB Mathematics AA HL exploration.

- `sections_5_to_7.py`: Maclaurin coefficients, the asymptotic approximation, and the optimiser for the fixed-overhead model (Sections 5-7).
- `tables_and_figures.py`: Tables 2, 4 and 5, the Section 6 example, grid and differential-evolution checks, the gradient and Hessian check, the Saturn V calibration, and Figures 1-3.

Requires Python 3, NumPy, SciPy and Matplotlib. Run each file with `python3 <file>`.
In the code, the per-stage hardware mass called m_h in the paper is the variable `d`.
