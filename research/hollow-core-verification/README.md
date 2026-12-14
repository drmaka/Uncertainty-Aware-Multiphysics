# Numerical verification of hollow-core antiresonant fibres

Research software accompanying *Beyond Eigenpair Residuals: Numerical Verification of Confinement Loss in Hollow-Core Antiresonant Fibres*.

The public app displays the five 12-candidate baseline spectra and, from `extended_evidence.json`, five higher-order six-candidate spectra, four refined six-candidate spectra and 24 field-comparison results. The aggregate study consists of 35 configurations, 336 candidate eigenpairs, 120 original adjoint checks and 756 original contour checks. These aggregates also include original factorial and Cartesian experiments that are **not all individually reproduced by the public app**.

## Run the web application

From the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The Streamlit interface is a results viewer and interactive analytical screening model, not a service for high-memory sparse FEM solves.

## Re-run the added higher-order simulations

Python 3.11 and the separately pinned environment:

```bash
python -m pip install -r research/hollow-core-verification/requirements-higher-order.txt
python research/hollow-core-verification/code/higher_order.py 32 3 evidence/higher-32-3
python research/hollow-core-verification/code/higher_order.py 24 3 evidence/higher-24-3
python research/hollow-core-verification/code/higher_order.py 16 3 evidence/higher-16-3
python research/hollow-core-verification/code/higher_order.py 24 2 evidence/higher-24-2
python research/hollow-core-verification/code/higher_order.py 24 4 evidence/higher-24-4
python research/hollow-core-verification/code/match_fields.py
```

The mode-comparison script requires all five computed `fields.npz` bundles. A targeted local refinement can be executed with:

```bash
python research/hollow-core-verification/code/refined_solver.py 4 3 refined/4-3
```

The published original solver and baseline JSONs remain in this directory; its common input mesh is located at `sample_meshes/geometry_32.npz`. Original and enhanced numerical investigation files are described in the journal Supplement, not all mirrored into this lightweight repository. The extended JSON holds all nine new six-candidate spectra and comparison flags, but not their full binary eigenvector arrays. Independent physical reference labels remain unavailable.

## Interpretation and scope

The five baseline selected relative-sensitivity **proxies** lie between 99.12% and 99.95%, for an index-one ideal gas. The higher-order experiments do **not** certify loss: no full-fibre mode comparison passes both loss and real-index acceptance criteria, and the finest wall edge of 0.51521058 µm does not meet the requested 0.1025 µm. No independent LOVF false-acceptance or false-rejection rates are asserted.

The authoritative fixed submission package contains the paper, supplementary PDF, numerical records and additional code. The app should be treated as a companion visualization, not an independent numerical verifier.
