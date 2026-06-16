# NIL-NO

<p align="center">
  <b>Manifold-Aligned Neural Operator for Dual Extrapolation of Stress Fields in Non-Independent Local Manifold Domains</b>
</p>

<p align="center">
  <a href="https://github.com/jaixlu/NIL-NO"><img alt="GitHub Repo" src="https://img.shields.io/badge/GitHub-NIL--NO-181717?logo=github"></a>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.x-blue?logo=python">
  <img alt="PyTorch" src="https://img.shields.io/badge/Framework-PyTorch-ee4c2c?logo=pytorch">
  <img alt="Task" src="https://img.shields.io/badge/Task-Stress%20Field%20Prediction-6f42c1">
  <img alt="Domain" src="https://img.shields.io/badge/Domain-NILMD%20Aerospace-0f766e">
  <a href="./LICENSE"><img alt="License" src="https://img.shields.io/badge/License-See%20LICENSE-lightgrey"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> |
  <a href="#visual-teaser">Visual Teaser</a> |
  <a href="#highlights">Highlights</a> |
  <a href="#method">Method</a> |
  <a href="#evaluation-protocols">Evaluation</a> |
  <a href="#repository-layout">Repository</a> |
  <a href="#citation">Citation</a>
</p>

## Overview

**NIL-NO** is a neural-operator framework for stress-field prediction in **Non-Independent Local Manifold Domains (NILMDs)**. It is designed for local structural regions whose physical response is coupled with a larger surrounding system, where the true local boundary conditions are implicit and only low-dimensional resultant loads may be available.

The central goal is to support fast, high-fidelity local stress prediction under **dual extrapolation**:

- extrapolation across **geometric domains**;
- extrapolation across **PDE/load parameters**.

This setting is common in aerospace structural design. Engineers often need repeated stress-field evaluation for local wing or fuselage regions during inverse design, structural screening, and high-risk load analysis. Direct finite-element simulation is accurate but expensive, while standard neural operators are not naturally designed for implicit-boundary, geometry-load-coupled local manifolds.

## Visual Teaser

<p align="center">
  <img src="docs/figures/nil-no-workflow.jpg" alt="NIL-NO complete technical workflow" width="96%">
</p>

<p align="center">
  <i>NIL-NO aligns heterogeneous local manifolds into a canonical spectral space, reconstructs pseudo-physical load fields from resultant loads, and learns a knowledge-augmented operator for stress-field prediction.</i>
</p>

## What Is a NILMD?

A **Non-Independent Local Manifold Domain** is a local engineering region whose boundary behavior is governed by the larger structure around it. Unlike clean standalone PDE benchmarks, NILMDs exhibit:

| Property | Consequence for neural operators |
| --- | --- |
| Irregular local manifold geometry | Fixed-grid or sensor-based operators become mesh-sensitive. |
| Implicit external boundary effects | The local PDE boundary is not directly observed as a field. |
| Resultant force/moment inputs | Sparse scalar descriptors must drive dense stress fields. |
| Geometry-load coupling | Models can overfit geometry-specific stress patterns. |
| Dual OOD requirement | Deployment may change both geometry and load regime. |

NIL-NO addresses this by combining canonical manifold alignment, physics-constrained load reconstruction, and knowledge-augmented spectral operator learning.

## Highlights

- **Canonical manifold alignment**  
  Projects heterogeneous local manifolds into a shared spectral representation using LBO bases, probe functions, HKS descriptors, and functional maps.

- **Saint-Venant-inspired load reconstruction**  
  Converts sparse resultant force/moment descriptors into structured pseudo-physical load fields under mechanics-guided constraints.

- **Knowledge-augmented neural operator**  
  Uses a dynamic physical knowledge repository to retrieve geometry-load priors and modulate spectral evolution.

- **Dual extrapolation ability**  
  Designed for the difficult setting where both target geometry and load conditions differ from training.

- **Engineering-oriented evaluation**  
  Evaluates not only global field error but also maximum-stress error, hotspot localization, and stress-pattern similarity.

## Method

NIL-NO contains three stages.

### Stage A: Canonical Manifold Alignment

<p align="center">
  <img src="docs/figures/nil-no-canonical-alignment.jpg" alt="Canonical manifold alignment" width="92%">
</p>

Stage A constructs a shared canonical representation for different local manifolds. It uses mass-corrected discrete Laplace-Beltrami spectra, probe functions, Heat Kernel Signatures, functional maps, and SVD/PCA-style canonical space construction. This step mitigates spectral mismatch and makes the downstream operator less sensitive to geometry-specific discretization.

### Stage B: Physics-Constrained Load Reconstruction

<p align="center">
  <img src="docs/figures/nil-no-load-reconstruction.jpg" alt="Saint-Venant-inspired load reconstruction" width="92%">
</p>

Stage B bridges the gap between low-dimensional resultant loads and high-dimensional stress responses. Inspired by Saint-Venant's principle, it decomposes macroscopic load patterns and reconstructs pseudo-physical load fields using minimum-potential-energy and equilibrium-projection constraints.

### Stage C: Knowledge-Augmented Backbone Operator

<p align="center">
  <img src="docs/figures/nil-no-backbone.jpg" alt="Knowledge-augmented NIL-NO backbone" width="92%">
</p>

Stage C learns stress-field reconstruction in the canonical space. A dynamic physics knowledge graph acts as retrieval memory, supplying prior physical context for unseen geometries and load regimes. Geometry and load fingerprints are encoded, fused, and decoded into nodal stress-field predictions.

## Application Scenarios

NIL-NO is suitable for:

- aerospace local stress-field prediction;
- wing/fuselage local manifold domains embedded in a larger structure;
- implicit-boundary local regions where only resultant loads are available;
- few-shot adaptation to unseen local geometries;
- zero-shot or out-of-distribution high-risk load extrapolation;
- dual geometry-load extrapolation;
- engineering screening based on maximum stress and hotspot localization.

NIL-NO is less suitable for simple fixed-grid PDE benchmarks, scalar-only prediction tasks, or deployment regimes that are far outside the structural families and load ranges represented during training.

## Evaluation Protocols

The manuscript evaluates NIL-NO under increasingly difficult settings:

| Protocol | Purpose |
| --- | --- |
| Fixed-geometry fitting | Tests section-specific stress reconstruction under in-distribution loads. |
| Zero-shot load extrapolation | Evaluates high-risk unseen load cases without target-load labels. |
| K-shot cross-geometry adaptation | Tests few-shot transfer to unseen local manifolds under LOFO splits. |
| Dual geometry-load extrapolation | Tests simultaneous unseen geometry and OOD loading regimes. |
| External fuselage validation | Evaluates cross-category engineering applicability on more complex local domains. |

Baselines include **DeepONet**, **Geo-FNO**, and **NORM** adapted to the NILMD stress-prediction protocol.

### Metrics

NIL-NO is evaluated with metrics that matter for engineering stress analysis:

- **Rel L2** for global full-field discrepancy;
- **Max Stress Relative Error** for peak magnitude reliability;
- **Peak Location Error** for hotspot localization;
- **Cosine Similarity** for stress-pattern consistency.

## Expected Data

A typical NIL-NO dataset contains:

- nodal coordinates or point-cloud/mesh representation of each NILMD;
- local geometric neighborhood or connectivity information;
- resultant force and moment descriptors;
- finite-element reference stress fields, usually von Mises stress;
- train/support/query/test splits for fixed-domain, LOFO, K-shot, and dual-extrapolation protocols.

## Repository Layout

The repository contains NIL-NO implementation code, baseline adaptations, preprocessing utilities, data-transfer scripts, and manuscript figures used in this README.

```text
NIL-NO/
├── src/                   # NIL-NO core implementation
│   ├── geometry/          # Stage A canonical manifold alignment
│   ├── physics/           # Stage B Saint-Venant-inspired load reconstruction
│   ├── model/             # Stage C neural operator backbone and decoder
│   ├── train/             # dataset, losses, and training utilities
│   ├── exp_1/             # fixed-domain fitting and load extrapolation
│   ├── exp_2/             # K-shot cross-geometry adaptation
│   └── exp_3/             # dual geometry-load extrapolation
├── base_line/             # DeepONet, FNO, NORM, and Geo-FNO baselines
├── data/                  # raw geometry/stress preprocessing files
├── data_transfer/         # data conversion and AQWA-related utilities
├── docs/figures/          # README figures extracted from the manuscript
├── LICENSE
└── README.md
```

## Typical Workflow

The code is organized around the three-stage NIL-NO pipeline:

1. Prepare local manifold geometries and FEM stress labels.
2. Build force/moment load descriptors for each load case.
3. Run Stage A canonical manifold alignment with scripts under `src/geometry/`.
4. Run Stage B pseudo-physical load reconstruction with scripts under `src/physics/`.
5. Train the Stage C NIL-NO backbone with scripts under `src/train/` and the experiment folders.
6. Evaluate ID, OOD, cross-geometry, and dual-extrapolation stress predictions under `src/exp_1/`, `src/exp_2/`, and `src/exp_3/`.
7. Compare against adapted baselines under `base_line/`.

## Roadmap

- [x] Add project-level README with method overview and manuscript figures.
- [x] Add visual explanation of the three-stage NIL-NO framework.
- [x] Release Stage A/B/C implementation.
- [x] Release baseline adaptations and experiment scripts.
- [ ] Add a unified environment file.
- [ ] Release pretrained checkpoints and reproducibility scripts.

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
