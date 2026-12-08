# Native covariance and allocation audit

C++17/Eigen implementation of the 30-asset rolling sample covariance,
Stieltjes RIE and capped-simplex allocation. Python 3 and pybind11 2.13+
are only needed for the extension and parity audit.

```sh
python -m pip install -r requirements-study.txt pybind11==2.13.6
cmake -S cpp -B build/native -DCMAKE_BUILD_TYPE=Release \
  -DRHOC_BUILD_PYTHON=ON -DRHOC_TUNE_NATIVE=ON \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build/native --config Release
ctest --test-dir build/native -C Release --output-on-failure
build/native/native_opening
OPENBLAS_NUM_THREADS=1 PYTHONPATH=build/native python cpp/tests/native_parity.py \
  data/derived/opening/2019-12-30.npz data/derived/opening/2020-01-30.npz
```

Use `-DRHOC_EIGEN_INCLUDE=/path/to/eigen3` for an explicit Eigen header
installation when no Eigen CMake package is available. In multi-config
generators, the executable and Python extension may be in `build/native/Release`.
Do not track build outputs or replay files.

- `Rolling40`, `Rolling60`, and `Rolling120` accept a 30-vector of finite returns
  per call. The live window has sample covariance with divisor `n-1`.
- `Cleaner.compute(S, q, eta)` computes the same RIE kernel as the NumPy direct
  reference. The reciprocal loop uses real/imaginary arrays, not complex division
  or fast-math. The kernel does not implement Hawkes model fitting or the regime
  blend.
- `allocate(S, old, cap, penalty, lam=.06, tol=1e-9, max_iter=22)` returns
  `(weights, iterations, residual)`. `S` is a symmetric PSD covariance,
  `old` is the marked previous portfolio, `penalty` contains 30 nonnegative
  dimensionless L1 coefficients, and `lam` is the scalar L2 coefficient.
  The gradient uses the covariance divided by its floored mean variance.
  The implicit common Lagrange multiplier for the sum-to-one constraint is
  found by a bracketed piecewise-linear root search after soft thresholding
  around the anchor and box clipping. The solver stops on the infinity norm
  of the proximal gradient mapping or at the step cap; reaching the cap is
  not a KKT convergence certificate. A zero penalty vector recovers projected
  quadratic optimization; `allocate_legacy` preserves the original 22-step
  quadratic and 35-step bisection path.
- Contiguous float64 inputs are mapped from NumPy without conversion; other
  dtypes and layouts are rejected. Returned arrays are new owning snapshots.
  The pure C++ timing excludes Python and checks Eigen's runtime malloc guard,
  not an all-heap or real-time guarantee.
- `native_parity.py` audits complete designated held-out 5-second decision
  windows on the private panels; pass `--window`, `--eta` and `--l1-strength`
  to choose the study settings. It independently recomputes covariance and
  complex RIE in NumPy and uses a sorted-breakpoint proximal reference.
  It tests both quadratic and spread-weighted L1 RIE allocations from common
  drift-marked holdings, not end-to-end model selection, gating or trade fills.
  Its JSON contains only aggregate errors and counts.

For the actual full-session study allocator, add the project `python/` and
the compiled module directory to `PYTHONPATH` and pass
`--compare-session --warmup 120 --l1-strength 0.04` (or replace `0.04` by
the validation-selected RIE penalty). This compares the accelerated
`allocate_session` kernel with the session study's own Numba/Python
allocator; the same validation-independent tolerance and step limit apply.
A common warmup of 120 makes the decision clock identical across all three
study window lengths.

Pass `--training-panels` followed by the three training panel files to require
the same 97% training-only universe eligibility rule before auditing. The
binary is deliberately fixed-size: if training retains fewer than 30 names,
the full-study-parity run stops rather than silently comparing different
universes.
