# 4EVER: Efficient and Exact Rendering for Volumetric Video with 4D Ellipsoids
![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?logo=PyTorch&logoColor=white)&nbsp;
![CUDA](https://img.shields.io/badge/-CUDA-76B900?logo=NVIDIA&logoColor=white)&nbsp;
![Three.js](https://img.shields.io/badge/-Three.js-049EF4?logo=threedotjs&logoColor=white)&nbsp;
![WebGL](https://img.shields.io/badge/-WebGL-990000?logo=WebGL&logoColor=white)&nbsp;
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)

__Volumetric video without popping, aliasing, and flickering.__  
Methods based on 4D Gaussians inherit the rasterizer approximations of 3D Gaussian Splatting, while exact ellipsoid rendering has so far required a ray tracer.  
This repository contains the official implementation of "_4EVER: Efficient and Exact Rendering for Volumetric Video with 4D Ellipsoids_", which renders 4D ellipsoids exactly where it matters in a real-time rasterizer, together with the 3D and Gaussian counterparts of our controlled comparison.

> __4EVER: Efficient and Exact Rendering for Volumetric Video with 4D Ellipsoids__  
> [Florian Hahlbohm](https://fhahlbohm.github.io/), [Linus Franke](https://lfranke.github.io/), [Vladislav Golyanik](https://people.mpi-inf.mpg.de/~golyanik/), [Martin Eisemann](https://graphics.tu-bs.de/people/eisemann), [Marcus Magnor](https://graphics.tu-bs.de/people/magnor)  
> _arXiv, 2026_  
> __[Project page](https://fhahlbohm.github.io/4ever/)&nbsp;| [Paper](https://fhahlbohm.github.io/4ever/assets/hahlbohm20264ever.pdf)&nbsp;| [Viewer](https://fhahlbohm.github.io/4ever/viewer/)&nbsp;| [BibTeX](https://fhahlbohm.github.io/4ever/assets/hahlbohm20264ever.bib)__


## Branches

This repository contains four methods, one per branch.
Each branch is a method for the [NeRFICG](https://github.com/nerficg-project/nerficg) framework and is cloned into `src/Methods/<Method>`.

| Branch         | Method         | Description                                                                       |
|----------------|----------------|-----------------------------------------------------------------------------------|
| `main`         | `FEVER4D`      | __4EVER__: exact volume rendering of 4D ellipsoids for volumetric video           |
| `FasterHTGS4D` | `FasterHTGS4D` | 4D Gaussians in the same pipeline, our controlled comparison                      |
| `FEVER`        | `FEVER`        | static 3D ellipsoids, used for the 3D experiments                                 |
| `FasterHTGS`   | `FasterHTGS`   | static 3D Gaussians in the same pipeline, used for the 3D experiments             |

All four share the same pipeline (rasterizer, hybrid transparency, appearance models, densification, PPISP) and differ in the primitive and how it is rendered.


## Installation

Requirements: an NVIDIA GPU, Linux (preferred) or Windows, a recent CUDA SDK ([CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-0-download-archive) recommended) with a compatible C++ compiler, and [Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install).

1. Set up the [NeRFICG framework](https://github.com/nerficg-project/nerficg) and its Conda environment as described in its README.
2. Clone this branch, including the tiny-cuda-nn submodule, into `src/Methods/FasterHTGS4D`:
   ```shell
   git clone --recursive -b FasterHTGS4D https://github.com/nerficg-project/4EVER.git src/Methods/FasterHTGS4D
   ```
3. Install the method's dependencies and CUDA extension:
   ```shell
   python ./scripts/install.py -m FasterHTGS4D
   ```


## Data

`preprocessing/` contains one script per dataset (N3DV, SelfCap, Google Immersive) that reproduces the data exactly as we used it.
See [preprocessing/README.md](preprocessing/README.md).


## Usage

The method works with all NeRFICG scripts (`train.py`, `sequential_train.py`, `benchmark.py`, `inference.py`, `gui.py`, ...).
For example, to train on one N3DV scene:
```shell
python scripts/train.py -c src/Methods/FasterHTGS4D/fasterhtgs4d_httile.yaml
```

The `fasterhtgs4d_*.yaml` configs differ only in the render mode (`RENDERER.RENDER_MODE`):

| Config                  | Render mode | Description                                        |
|-------------------------|-------------|----------------------------------------------------|
| `fasterhtgs4d_global`   | 0           | global sort                                        |
| `fasterhtgs4d_ht`       | 1           | hybrid transparency                                |
| `fasterhtgs4d_htglobal` | 2           | as 1, with the tail sorted globally (not in paper) |
| `fasterhtgs4d_httile`   | 3           | as 1, with the tail sorted per tile (as __4EVER__) |

__Paper configs:__ `paper_configs/<experiment>/<scene>.yaml` contains the config of every run in the paper.
Train all scenes of an experiment with `python scripts/sequential_train.py -d src/Methods/FasterHTGS4D/paper_configs/<experiment>`.

| Experiment                        | Paper                                                                                   |
|-----------------------------------|-----------------------------------------------------------------------------------------|
| `n3dv/gaussian_<mode>`            | Table 2: 4D Gaussians with each render mode                                             |
| `n3dv_ablation/gaussian_*`        | Table 3: initialization and densification                                               |

The `main` branch has the matching 4D ellipsoid configs.

After training, PPISP is fitted to the held-out test camera with the scene frozen (`TRAINING.FIT_UNSEEN_CAMERA_PPISP`), so the test metrics do not depend on that camera's exposure and color response.

`RENDERER.RENDER_EXTRAS` adds the core/tail split, depth, speed, optical flow, and the confidence map to the inference outputs, which we used for visualizations and to compute the core share (the opacity resolved by the core).

__Additional features__ (not used in the paper):
- Five more appearance models (`MODEL.APPEARANCE.TYPE`: `SV`, `NASG`, `NASGabor`, `Neural`, `SB`) from our [appearance framework for Faster-GS](https://github.com/nerficg-project/efficient-gaussian-appearance), fused into the rasterizer (`Neural` optionally with time as an input).
- Non-black backgrounds: an environment map (`MODEL.USE_ENVMAP`) or random background colors during training (`TRAINING.USE_RANDOM_BACKGROUND_COLOR`). Confidence-aware densification treats the background as black when scoring primitives for relocation, so its scores are approximate with either option.

__Viewer:__ `viewer/` contains the WebGL viewer for desktop and mobile devices.
`viewer/export_4ever.py` converts trained models for it, see [viewer/README.md](viewer/README.md).


## Acknowledgements

We thank Mathias Ivanov, Jon Barron, and Thomas Köhler for helpful discussions on individual components of our method.
We also thank Timon Scholz and Kjell Keune for their contributions to the software infrastructure supporting this work.

This work was partially funded by the DFG projects
[Real-Action VR](https://graphics.tu-bs.de/projects/real-action-vr) (ID 523421583) and
[Increasing Realism of Omnidirectional Videos in Virtual Reality](https://graphics.tu-bs.de/projects/increasing-perceived-realism-in-omnidirectional-visual-media) (ID 491805996).

This repository builds on our own [Faster-GS](https://fhahlbohm.github.io/faster-gaussian-splatting) implementation and [appearance framework](https://fhahlbohm.github.io/efficient-gaussian-appearance); please see their acknowledgements ([Faster-GS](https://github.com/nerficg-project/faster-gaussian-splatting#acknowledgements), [appearance framework](https://github.com/nerficg-project/efficient-gaussian-appearance#acknowledgements)) for the works they integrate.

We thank the authors of the following works, whose ideas and/or open-source implementations form the foundation of this project:
- Mai et al. [_EVER: Exact Volumetric Ellipsoid Rendering for Real-time View Synthesis._](https://half-potato.gitlab.io/ever/) ICCV 2025.
- Condor et al. [_Don't Splat your Gaussians: Volumetric Ray-Traced Primitives for Modeling and Rendering Scattering and Emissive Media._](https://arcanous98.github.io/projectPages/gaussianVolumes) SIGGRAPH 2025.
- Hahlbohm et al. [_Efficient Perspective-Correct 3D Gaussian Splatting Using Hybrid Transparency._](https://fhahlbohm.github.io/htgs/) Eurographics 2025.
- Steiner et al. [_AAA-Gaussians: Anti-Aliased and Artifact-Free 3D Gaussian Rendering._](https://derthomy.github.io/AAA-Gaussians/) ICCV 2025.
- Hofer et al. [_Efficient Confidence-Aware Densification for 3DGS._](https://arxiv.org/abs/2610.13541) arXiv 2026.
- Enderton et al. [_Stochastic Transparency._](https://research.nvidia.com/publication/2011-08_stochastic-transparency) I3D 2010.
- Kheradmand et al. [_StochasticSplats: Stochastic Rasterization for Sorting-Free 3D Gaussian Splatting._](https://ubc-vision.github.io/stochasticsplats/) ICCV 2025.
- Windisch et al. [_SteadySplats: Resampling of Low-Variance Gaussians for High-Fidelity Stochastic Rendering._](https://derthomy.github.io/SteadySplats/) arXiv 2026.
- Gumhold. [_Splatting Illuminated Ellipsoids with Depth Correction._](https://tu-dresden.de/ing/informatik/smt/cgv/ressourcen/dateien/publikationen/2003/siewdc/ellipsoid.pdf?lang=en) VMV 2003.


## License and Citation

This project is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

If you use this project in your research, please cite our paper:

```bibtex
@misc{hahlbohm20264ever,
  title         = {4EVER: Efficient and Exact Rendering for Volumetric Video with 4D Ellipsoids},
  author        = {Florian Hahlbohm and Linus Franke and Vladislav Golyanik and Martin Eisemann and Marcus Magnor},
  year          = {2026},
  eprint        = {2611.37956},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.37956},
}
```
