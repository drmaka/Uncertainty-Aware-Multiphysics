# ARF Multiphysics Studio

**Uncertainty-Aware Multiphysics** is an interactive research application for hollow-core antiresonant fibre analysis. The application combines six-capillary geometry, optical wall screening, pressure-driven gas-flow benchmarks, uncertainty scenarios and inspectable numerical evidence.

## Application

- Interactive six-capillary cross-section with dimensional closure checks.
- Lossless planar TE/TM transmission screening with wavelength-dependent silica refractive index.
- Compressible circular-core flow and conservative axial tracer transport.
- Reproducible geometric uncertainty scenarios.
- Numerical verification library with source records and SHA-256 checksums.
- Downloadable JSON and CSV calculations, source examples and verification records.

## Run locally

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run tests with `python -m pytest -q`. Use `python -m arfstudio.cli --help` for headless execution.

## Streamlit Community Cloud

Choose **Create app**, select repository `drmaka/Uncertainty-Aware-Multiphysics`, branch `main`, and main file `streamlit_app.py`. The entry point and `requirements.txt` are in the repository root.

## Scientific scope

The optical film calculation is a **screening proxy**, not certified fibre confinement loss. The gas-flow and transient-transport models concern an idealised circular-core benchmark, not a resolved six-capillary fibre response. Archived finite-element results have outstanding mesh, PML and modal-tracking certification requirements. Spectroscopic retrieval and joint robust sensor optimisation are not implemented in this version. See [MODEL_SCOPE.md](MODEL_SCOPE.md).

This public application is a research software release. Calculations are labelled according to their validation status and should not be interpreted as experimentally validated gas-sensor performance.

## Latest verified numerical evidence — P01-D (12 December 2026)

The independent mapped-quadratic mesh audit is published in [evidence/P01D_mapped_quadratic_audit.json](evidence/P01D_mapped_quadratic_audit.json), with the exact generator in [research_sources/fiber_mesh_p01d.py](research_sources/fiber_mesh_p01d.py). The mesh contains **7,710,080 quadratic triangles** across silica, gas and PML, with **zero audited material corner-edge violations**, **zero PML radial-ring violations**, positive minimum quadratic Jacobians, **zero quadratic midpoint mismatches** and **zero non-manifold edges**. The independent conformity audit passed. The previous first-order P01-C result remains in the verification library.

**Certification boundary:** These are single-candidate mesh quality and conformity checks only. Cross-wall certification, three-level full-vector modal convergence, PML convergence and physical sensor performance remain unverified. A large binary mesh archive is preserved in the original research repository and is not distributed with the lightweight web application. The public evidence supplies its SHA-256 digest for traceability.

## Reproducibility

Numerical evidence resides in `evidence/`; representative meshes in `sample_meshes/`; source code in `arfstudio/` and `research_sources/`; tests in `tests/`. Automated GitHub Actions checks cover regression tests, command-line execution and Streamlit startup.

**Additional published numerical evidence:** The [journal verification companion](research/hollow-core-verification/README.md) now includes higher-order and targeted-refinement source code, five and four complete six-candidate spectra respectively, and 24 cross-case field-comparison decisions. The [interactive evidence viewer](https://uncertainty-aware-multiphysics.streamlit.app/) presents the baseline and additional numerical summaries. The data remain exploratory; independent full-fibre confinement loss is not certified.

**Version:** 0.1.2 — journal evidence extension.
