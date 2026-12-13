# Hollow-core antiresonant-fibre verification software

Supplementary source for the study *Beyond Eigenpair Residuals: Numerical Verification of Confinement Loss in Hollow-Core Antiresonant Fibres*.

This folder publishes the exploratory six-capillary mixed edge/nodal FEM solver and its mesh-refinement routine. The complete numerical results, common-core complex field samples, mode-pair analysis, analytical benchmarks and reference eigenvectors are provided with the article's downloadable Supplementary Information.

The computations use an index-one lossless gas at a nominal wavelength of 3.3 micrometres. Eigenpair residual convergence is not sufficient to certify confinement loss; full-domain matched-mode, independent PML and physical-domain energy-flux tests remain necessary for that claim.

Python 3.11, NumPy and SciPy are required; the initial mesh and parameter records are contained in the accompanying Supplement. The public software here is an archival companion, not independent validation of the article's optical-loss estimates.

## Numerical evidence

The data directory contains five complete twelve-candidate spectra. The benchmarks directory contains analytical and numerical reference records; code contains the cylindrical reference implementation. The Streamlit journal evidence panel displays all 60 candidates and exports the underlying values. Full binary eigenvector arrays and the manuscript archive are not included in this repository snapshot.
