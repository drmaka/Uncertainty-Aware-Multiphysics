# Mathematical scope and verification status

## Analytical geometry
Six equally spaced circular capillaries surround an inscribed core of diameter D. Adjacent gap g determines outer radius a = D/2 - g, and the capillary centre-circle radius c = D/2 + a. The nominal design has D = 100 µm, g = 8 µm, wall thickness 0.82 µm, outer capillary radius 42 µm, lumen radius 41.18 µm and ideal outer fibre diameter 318 µm for a 25 µm jacket. The circular idealisation excludes draw fusion regions and unmeasured eccentricity.

## Planar ARROW screening
The wall module evaluates power transmission through a lossless planar silica film using local TE/TM interface admittances and an approximate core propagation index. It is a dimensionless proxy, not confinement loss, measured attenuation, methane absorption overlap or detection limit. The silica material module supplies a real Sellmeier index only and does not estimate mid-infrared material absorption.

## Gas transport
The flow benchmark assumes an isothermal, viscous, ideal gas moving through a circular tube. The pressure-driven mass flow is the compressible Poiseuille solution. The tracer solver uses an implicit conservative axial finite-volume discretisation with prescribed gas-phase diffusivity and boundary concentration step. Its output is mass-weighted mean tracer concentration; it is not a spectrally integrated sensor step response. Cladding lumens, manifold dead volume, deformation, molecule-specific spectroscopy and measured detector noise are absent.

## Geometry variation
Three scenarios use a Gaussian copula with independent or prespecified latent correlations in core diameter, wall thickness and capillary gap. Marginal deviations follow ±3 standard-deviation truncated normal distributions with assumed relative standard deviations of 2%, 3% and 5%. Results report geometric admissibility and variation in the planar screening proxy. They do not estimate manufacturing yield, physical optical performance or the joint probability of satisfying loss, response and detection constraints.

## Full-vector evidence
The evidence snapshot preserves archived calculation records of independent cylindrical reference problems, six-capillary FEM experiments, mode tracking and PML sensitivity. Some six-capillary studies do not meet the preset mesh/PML and modal-continuity criteria, and those results are not certified performance predictions. Their raw high-resolution eigenvector archives are managed separately and are not all bundled with the lightweight interactive application.

## P01-D mapped quadratic mesh evidence

A six-capillary candidate mesh at the nominal geometry was generated with quadratic triangular elements and a four-sector mapped radial PML with 20 radial intervals. Its independent audit recorded 7,710,080 triangles, zero material corner-edge violations, zero radial-ring violations, positive minimum quadratic Jacobian determinants, zero midpoint inconsistencies, and zero non-manifold edges. The original archive has a recorded SHA-256 checksum. These tests demonstrate mesh quality and conformity for this candidate, not resolved cross-wall coverage or convergence of the full-vector electromagnetic eigenproblem. All claims about fibre attenuation, mode overlap, detection sensitivity and statistically robust methane retrieval remain outside the certified scope.

## Missing sensor-level components
A converged six-capillary full-vector mode solution, validated complex silica optical constants, documented molecular absorption line data, complete gas-distribution coupling, detector-noise identification, rigorous retrieval uncertainty and held-out robust optimisation remain necessary before reporting joint methane-sensor detection reliability.
