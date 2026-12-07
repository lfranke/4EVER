# Dataset preprocessing

Scripts that convert the raw downloads of the three 4D datasets into the layout read by the NeRFICG loaders
(`src/Datasets/N3DVBlender.py`, `SelfCap.py`, `GoogleImmersive.py`). Run them from the NeRFICG root inside the default `nerficg`
conda environment (e.g., `environments/py311_cu128.yaml`; the scripts only use numpy, opencv-python, PyTorch, and PyYAML from it);
`<Method>` below is the method directory containing this README.

Requirements beyond the default environment:
- `ffmpeg` / `ffprobe` (all datasets) and ImageMagick's `mogrify` (N3DV only), e.g., `sudo apt install ffmpeg imagemagick`
  or `conda install -c conda-forge ffmpeg imagemagick`
- the `colmap` command line tool, version 3.9 to 3.11 (the scripts use its option names, later versions renamed the SIFT
  options), e.g., `conda install -c conda-forge "colmap=3.11.1=*cuda*"` (needs a driver for CUDA 12.6 or newer).
  `patch_match_stereo` (N3DV and SelfCap point clouds) needs a CUDA build: `colmap -h` must print "with CUDA". The unpinned
  `colmap` of `environments/*_with_colmap.yaml` resolves to a newer version, and the `pycolmap` wheel of the default environment
  is not used. Google Immersive only uses COLMAP on the CPU.
- a C++ compiler with OpenMP, e.g., `g++` (SelfCap only: the Lanczos resampling kernel is compiled at startup)

## Neural 3D Video (N3DV)

Download the six scenes from https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0 and unzip them into one
directory (`<raw>/<scene>/cam*.mp4` + `poses_bounds.npy`; `flame_salmon_1` comes as a split zip archive).

```
python src/Methods/<Method>/preprocessing/n3dv.py --raw <raw> --out dataset/n3dv
```

Disk space: about 350 GB for the six scenes (about 35 GB each; `flame_salmon_1` has 1200 instead of 300 frames and needs
170 GB), plus about 10 GB for the downloads and 3.5 GB of temporary COLMAP files per scene.

Result (`dataset/n3dv/<scene>/`), following 4DGS's `n3v2blender.py`:
- `images/cam<XX>_<frame>.png`: all video frames (2704x2028)
- `images_2/`: the same frames downscaled by 50% with ImageMagick; used by the loader at `IMAGE_SCALE_FACTOR: 0.5`
- `transforms_train.json`, `transforms_test.json` (test camera `cam00`)
- `points3d.ply`: COLMAP MVS point cloud of the first frame of all training cameras

## SelfCap (FreeTimeGS windows)

Download `hair-release`, `corgi-release`, and `bike-release` of the SelfCap dataset (https://zju3dv.github.io/longvolcap/) into one
directory (`<raw>/<scene>-release/{videos,optimized,pcds,pcds_j10,dense_pcds*}`).

```
python src/Methods/<Method>/preprocessing/selfcap.py --raw <raw> --out dataset/selfcap
```

Disk space: about 18 GB for the six windows (2-4 GB each), plus about 35 GB for the downloads.

Result (`dataset/selfcap/<window>/` for `dance1`, `dance2`, `corgi1`, `corgi2`, `bike1`, `bike2`; 60 frames each, windows and test
cameras of the FreeTimeGS protocol in the SelfCap README):
- `images/<camera>/<frame>.png`: undistorted frames (Lanczos-3 from the yuv420p planes), half resolution except for bike
- `optimized/{extri.yml,intri.yml,sync.json}`: calibration (pinhole intrinsics at the final resolution; near plane 0.5 for corgi and bike)
- `ftgs_meta.json`: window, test camera, and image sizes
- `pcds/`, `pcds_j10/`, `dense_pcds*/`: point clouds of the release for this window
- `points3d.ply`: COLMAP MVS point cloud of the first frame of all training cameras

## SelfCap (MoRel scenes)

The SelfCapLR scenes of MoRel (https://github.com/CMLab-Korea/CVPR26-MoRel) are extracted with the same image protocol from the
same release (`corgi-release` for the default scene `corgi`; `bike_1`, `bike_2`, and `dance` are also supported but
were not verified).

```
python src/Methods/<Method>/preprocessing/selfcap.py --morel --raw <raw> --out dataset/selfcap_morel
```

Result (`dataset/selfcap_morel/corgi/`, 201 GB): the frames of MoRel's long window (3400 frames per camera, all 24 cameras), with
the short (`WINDOW: short`), medium, and long windows in `morel_meta.json`; `optimized/` (calibration copied unchanged), `pcds/`,
`pcds_j10/`, and `dense_pcds*/` (the dense clouds inside the window plus the last one before it; the loader uses the one nearest to
the loaded window as static point cloud, no `points3d.ply`).

## Google Immersive

Download the scenes from https://github.com/augmentedperception/deepview_video_dataset and unzip them into one directory
(`<raw>/<scene>/models.json` + `camera_*.mp4`).

```
python src/Methods/<Method>/preprocessing/google_immersive.py --raw <raw> --out dataset/google_immersive
```

Disk space: about 210 GB for the seven scenes (10-58 GB each; 94 GB for the three scenes listed below), plus about 41 GB for
their downloads.

By default, the seven scenes of SpacetimeGaussians are converted (`--scenes` selects a subset, e.g., `02_Flames
10_Alexa_Meade_Face_Paint_1 11_Alexa_Meade_Face_Paint_2`). Result (`dataset/google_immersive/<scene>/`):
- `images/<camera>/<frame>.png`: all frames, undistorted from fisheye to pinhole at 1280x960
- `cameras.json`: pinhole intrinsics and poses (test camera `camera_0001`), `models.json`: copy of the original calibration
- `points3d.ply`: COLMAP triangulation of the first frame with the known poses (workspace in `colmap/`)
