# NIL-NO

**NIL-NO** is a Neural Operator for Non-Independent Local Manifold Domains. It is designed for stress-field prediction when local structural domains are embedded in a larger coupled system, the local boundary conditions are implicit, and both geometry and load conditions may shift between training and deployment.

The method targets a common aerospace structural design scenario: engineers need fast, high-fidelity local stress predictions for components such as wing and fuselage regions, but conventional finite-element simulation is too expensive to repeat for every geometry-load configuration during inverse optimization or safety screening.

## What Is a NILMD?

A **Non-Independent Local Manifold Domain (NILMD)** is a local engineering domain whose physical response depends on the surrounding system. Unlike an independent benchmark PDE domain, a NILMD usually has:

- irregular non-Euclidean geometry and nonuniform discretization;
- implicit boundary effects caused by the larger structure;
- low-dimensional resultant force and moment inputs rather than full boundary fields;
- strong coupling between geometry, load, and stress concentration patterns.

These properties make standard neural operators difficult to apply directly. DeepONet can struggle with implicit boundaries and mesh sensitivity, Geo-FNO can lose high-frequency geometric detail through latent-grid deformation, and NORM can suffer from basis inconsistency and limited geometry-load disentanglement.

## Method Overview

NIL-NO couples manifold alignment, mechanics-guided load reconstruction, and knowledge-augmented operator learning.

### Stage A: Canonical Manifold Alignment

Heterogeneous local manifolds are projected into a shared canonical representation. This stage uses:

- mass-corrected discrete Laplace-Beltrami operator spectra;
- probe functions and Heat Kernel Signatures;
- functional maps and singular value decomposition;
- canonical projection for consistent cross-geometry spectral coordinates.

This reduces spectral mismatch across local domains and provides a geometry-consistent representation for operator learning.

### Stage B: Physics-Constrained Load Reconstruction

NILMD inputs are often sparse resultant loads, such as force and moment descriptors, rather than continuous load fields. NIL-NO introduces a Saint-Venant-inspired reconstruction mechanism that:

- decomposes macroscopic load patterns;
- constructs a pseudo-physical load field on the local manifold;
- applies minimum-potential-energy and equilibrium projection constraints;
- provides a spatial inductive bias for otherwise ill-posed local load representation.

### Stage C: Knowledge-Augmented Disentangled Backbone

The backbone operator learns geometry-load response patterns in the canonical space. It uses:

- a dynamic physical knowledge repository as retrieval memory;
- feature-modulated spectral evolution;
- disentangled geometry and load representations;
- physics-guided decoding back to nodal stress fields.

This design is intended to improve stress reconstruction when both geometry and load conditions move outside the training distribution.

## Suitable Use Cases

NIL-NO is suitable for:

- local stress-field prediction in aerospace structures;
- non-independent local regions whose boundary conditions are implicit;
- sparse resultant-load inputs instead of full boundary/load fields;
- few-shot transfer to unseen local geometries;
- zero-shot or out-of-distribution load extrapolation;
- dual extrapolation where both geometry and PDE/load parameters change;
- engineering screening where hotspot location, maximum stress, and stress pattern consistency matter.

## Less Suitable Use Cases

NIL-NO may be unnecessary or less effective when:

- the domain is a simple independent PDE benchmark with explicit boundary fields;
- all geometries are fixed and well sampled;
- the task only needs low-dimensional scalar prediction instead of full-field stress reconstruction;
- the deployment regime is far outside the structural families and load ranges represented in training data;
- the preprocessing stages for canonical geometry and pseudo-load construction cannot be run.

## Evaluated Scenarios

The manuscript evaluates NIL-NO on multiple NILMD stress-prediction settings:

- **Fixed-geometry fitting and zero-shot load extrapolation**
  - Tests whether the model can fit in-distribution loads and extrapolate to high-risk unseen loads.

- **K-shot cross-geometry generalization**
  - Uses leave-one-fold-out evaluation on wing local manifold domains.
  - Tests few-shot transfer to unseen geometries with limited support samples.

- **Dual geometry-load extrapolation**
  - Evaluates the harder setting where both target geometry and load regime differ from training.

- **External engineering validation**
  - Extends validation to fuselage NILMD regions with a larger and more complex geometry set.

Compared baselines include DeepONet, Geo-FNO, and NORM. The reported metrics include relative L2 error, maximum-stress relative error, peak-location error, and cosine similarity of the stress field.

## Expected Inputs and Outputs

A typical NIL-NO dataset contains:

- nodal coordinates or mesh/point-cloud representation of each local manifold;
- local connectivity or geometric neighborhood information;
- resultant force and moment descriptors;
- finite-element reference stress fields, usually von Mises stress;
- train, support, query, and test splits for fixed-domain, LOFO, K-shot, or dual-extrapolation evaluation.

The model outputs nodal stress-field predictions and supports evaluation of full-field accuracy, stress concentration magnitude, hotspot localization, and stress-pattern consistency.

## Repository Status

This repository currently contains the project license and is prepared for the NIL-NO code and dataset release. The README is written as the project-level entry point so that readers can understand the method, intended use cases, expected data format, evaluation protocols, and citation information before the full experiment code is organized.

When code is added, recommended top-level folders are:

```text
data/                  processed NILMD geometry, load, and stress-field data
stage_a_alignment/     canonical manifold alignment and geometry preprocessing
stage_b_load/          Saint-Venant-inspired load reconstruction
stage_c_operator/      NIL-NO backbone training and inference
baselines/             DeepONet, Geo-FNO, and NORM adaptations
experiments/           fixed-domain, K-shot, LOFO, and dual-extrapolation configs
results/               metrics, logs, figures, and trained checkpoints
```

## Typical Workflow

1. Prepare local manifold geometries and finite-element stress labels.
2. Build load descriptors from resultant force and moment information.
3. Run canonical geometry preprocessing for manifold alignment.
4. Construct pseudo-physical load fields with the mechanics-guided load reconstruction module.
5. Train the NIL-NO backbone under the selected fixed-domain, K-shot, or LOFO protocol.
6. Evaluate stress-field reconstruction and hotspot behavior on ID, OOD, cross-geometry, or dual-extrapolation test cases.

Exact script names and configuration files may change as the repository is organized. Please inspect the repository files for the current experiment entry points.

## Reproducibility Notes

The manuscript implementation was evaluated on an NVIDIA RTX 4060 Ti 16 GB GPU. The compared methods were trained and evaluated under consistent source-target splits, support-query protocols, and metrics. Reported experiments use repeated runs and include baseline adaptations for the NILMD stress-prediction setting.

The manuscript also reports computational profiling. NIL-NO is more involved than lightweight fixed-domain baselines because of manifold alignment and physics-guided load encoding, but repeated inference remains at the order of 1e-2 seconds per loading case in the tested NILMD-scale setting.

## Practical Notes

- Stage A and Stage B preprocessing can be cached for repeated loading queries.
- The model is intended for engineering surrogate modeling and design-space exploration, not for replacing verified finite-element analysis in final certification.
- The current formulation requires known local geometry and representative finite-element labels for training or few-shot adaptation.
- Future work may integrate the preprocessing stages into a more unified end-to-end training pipeline.

## Citation

If this repository helps your research, please cite the corresponding manuscript:

```bibtex
@misc{liu2026nilno,
  title  = {NIL-NO: A Manifold-Aligned Neural Operator for Dual Extrapolation of Stress Fields in Non-Independent Local Manifold Domains},
  author = {Liu, Yongbin and Wan, Yi and Xin, Qianqian and Liang, Xichang},
  year   = {2026},
  note   = {Manuscript}
}
```

## Contact

For questions about the method or dataset, please contact the corresponding authors listed in the manuscript:

- Yi Wan: wanyi@sdu.edu.cn
- Xichang Liang: liangxichang@sdu.edu.cn
