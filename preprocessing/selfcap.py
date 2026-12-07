#! /usr/bin/env python3

"""
selfcap.py: Extracts the six FreeTimeGS evaluation windows (dance1, dance2, corgi1, corgi2, bike1, bike2) from the SelfCap release
(https://zju3dv.github.io/longvolcap/) for the SelfCap loader.

Windows, test cameras and downscale factors follow the FreeTimeGS protocol table of the SelfCap README (mp4-relative frame indices).
Frames are undistorted and downscaled in a single Lanczos-3 resampling step, computed separately on the native yuv420p luma and
(left-sited) chroma planes, and converted from limited-range BT.601 to full-range RGB. The output geometry is that of COLMAP's
image_undistorter (blank_pixels 0) followed by a 50% resize (none for bike). The calibration is copied (corgi and bike get a near
plane of 0.5 instead of 1.5), intri.yml is rewritten as pinhole at the final resolution (OpenCV/EasyVolcap convention, pixel centers
at integer coordinates), and the per-frame and nearest dense point clouds of the release are copied. points3d.ply is the static
initial point cloud: a COLMAP MVS reconstruction (as in 4DGS's N3DV preprocessing) of the first frame of all training cameras
with the known calibration.

With --morel, the SelfCapLR scenes of MoRel (https://github.com/CMLab-Korea/CVPR26-MoRel) are extracted instead, with the same image
protocol: the frames of the long window (without MoRel's extra last frame), the short and medium windows lying inside it are stored
in morel_meta.json relative to its first frame. The calibration is copied unchanged, the dense point clouds inside the window plus
the last one before it are copied, and no points3d.ply is computed (the loader uses the dense cloud nearest to the loaded window).

Requirements: ffmpeg, COLMAP with CUDA (patch_match_stereo), a C++ compiler with OpenMP (Lanczos kernel).

Usage: python src/Methods/<Method>/preprocessing/selfcap.py --raw <dir with hair-release, corgi-release, bike-release> \
           --out dataset/selfcap [--scenes dance1 ...] [--workers 4] [--threads 4]
       python src/Methods/<Method>/preprocessing/selfcap.py --morel --raw <dir with corgi-release> --out dataset/selfcap_morel [--scenes corgi ...]
"""

import ctypes
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

# window: (source scene, mp4 frame window [start, end), test camera, downscale factor)
WINDOWS = {
    'dance1': ('hair', (4120, 4180), '0015', 0.5),
    'dance2': ('hair', (5530, 5590), '0015', 0.5),
    'corgi1': ('corgi', (200, 260), '0007', 0.5),
    'corgi2': ('corgi', (2950, 3010), '0007', 0.5),
    'bike1': ('bike', (8900, 8960), '0009', 1.0),
    'bike2': ('bike', (30020, 30080), '0009', 1.0),
}
# MoRel scene: (source scene, mp4 start frames of the short / medium / long window, long window length, test camera,
# cameras MoRel excludes, downscale factor)
MOREL_SCENES = {
    'bike_1': ('bike', (360, 360, 360), 3600, '0011', [], 1.0),
    'bike_2': ('bike', (11400, 11400, 11400), 3600, '0011', [], 1.0),
    'corgi': ('corgi', (100, 0, 0), 3400, '0011', ['0015'], 0.5),
    'dance': ('dance', (100, 0, 0), 3600, '0011', [], 0.5),
}
MOREL_LENGTHS = {'short': 300, 'medium': 1200}
# near and far planes written into extri.yml (the release has 1.5 / 50 for corgi and bike)
NEAR_FAR = {'corgi-release': (0.5, 50.0), 'bike-release': (0.5, 50.0)}
PNG_COMPRESSION = 3

_LANCZOS_SOURCE = r'''
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static inline double lanczos3(double x) {
    x = std::fabs(x);
    if (x < 1e-12) return 1.0;
    if (x >= 3.0) return 0.0;
    const double px = M_PI * x;
    return 3.0 * std::sin(px) * std::sin(px / 3.0) / (px * px);
}

// s: (H, W, C) float32, px/py/qx/qy: (Ho, Wo) float64 source index coordinates (pixel centers at integers) and footprints,
// o: (Ho, Wo, C) float32
extern "C" void warp(const float* s, const double* px, const double* py, const double* qx, const double* qy, int64_t H, int64_t W, int64_t C,
                     int64_t Ho, int64_t Wo, float* o) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int64_t v = 0; v < Ho; ++v) {
        std::vector<double> wx, wy, acc(C);
        for (int64_t u = 0; u < Wo; ++u) {
            const int64_t k = v * Wo + u;
            const double cx = px[k], cy = py[k], scx = qx[k], scy = qy[k];
            const int64_t x0 = std::max<int64_t>(0, (int64_t)std::ceil(cx - 3.0 * scx)), x1 = std::min<int64_t>(W - 1, (int64_t)std::floor(cx + 3.0 * scx));
            const int64_t y0 = std::max<int64_t>(0, (int64_t)std::ceil(cy - 3.0 * scy)), y1 = std::min<int64_t>(H - 1, (int64_t)std::floor(cy + 3.0 * scy));
            wx.resize(std::max<int64_t>(0, x1 - x0 + 1)); wy.resize(std::max<int64_t>(0, y1 - y0 + 1));
            double sum_x = 0.0, sum_y = 0.0;
            for (int64_t j = x0; j <= x1; ++j) sum_x += (wx[j - x0] = lanczos3((j - cx) / scx));
            for (int64_t i = y0; i <= y1; ++i) sum_y += (wy[i - y0] = lanczos3((i - cy) / scy));
            std::fill(acc.begin(), acc.end(), 0.0);
            for (int64_t i = y0; i <= y1; ++i) {
                const float* row = s + (i * W) * C;
                const double w_i = wy[i - y0];
                for (int64_t j = x0; j <= x1; ++j) {
                    const double w = w_i * wx[j - x0];
                    const float* p = row + j * C;
                    for (int64_t c = 0; c < C; ++c) acc[c] += w * p[c];
                }
            }
            const double norm = 1.0 / (sum_x * sum_y);
            for (int64_t c = 0; c < C; ++c) o[k * C + c] = (float)(acc[c] * norm);
        }
    }
}
'''


def build_lanczos(build_dir: Path) -> Path:
    """Compiles the Lanczos kernel into a shared library (the flags determine the exact floating-point results)."""
    (build_dir / 'lanczos_warp.cpp').write_text(_LANCZOS_SOURCE)
    subprocess.run(['c++', '-std=c++17', '-O3', '-fopenmp', '-march=native', '-fPIC', '-shared', str(build_dir / 'lanczos_warp.cpp'),
                    '-o', str(build_dir / 'lanczos_warp.so')], check=True)
    return build_dir / 'lanczos_warp.so'


def lanczos_warp(library: ctypes.CDLL, src: torch.Tensor, sx: torch.Tensor, sy: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor) -> torch.Tensor:
    """Separable Lanczos-3 resampling at arbitrary source positions, the kernel widened by the local footprint (source pixels per
    output pixel, at least 1); taps outside the image are dropped and the weights renormalized, as in ImageMagick's resize."""
    tensors = [tensor.contiguous() for tensor in (src, sx, sy, fx, fy)]
    out = torch.zeros((*sx.shape, src.shape[2]), dtype=torch.float32)
    library.warp(*(ctypes.c_void_p(tensor.data_ptr()) for tensor in tensors), *(ctypes.c_int64(n) for n in src.shape),
                 ctypes.c_int64(sx.shape[0]), ctypes.c_int64(sx.shape[1]), ctypes.c_void_p(out.data_ptr()))
    return out


def footprint(sx: torch.Tensor, sy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Source pixels per output pixel along the source x and y axes (at least 1)."""
    gx, gy = torch.gradient(sx, dim=(0, 1)), torch.gradient(sy, dim=(0, 1))
    return torch.clamp(torch.hypot(gx[0], gx[1]), min=1.0), torch.clamp(torch.hypot(gy[0], gy[1]), min=1.0)


def read_opencv_yaml(path: Path) -> dict:
    """Reads an OpenCV yaml file (as the SelfCap loader)."""
    loader = type('OpenCVLoader', (yaml.FullLoader,), {})
    loader.add_constructor('tag:yaml.org,2002:opencv-matrix', lambda loader, node: np.array(
        (mapping := loader.construct_mapping(node, deep=True))['data'], dtype=np.float64).reshape(mapping['rows'], mapping['cols']))
    lines = path.read_text().splitlines()
    return yaml.load('\n'.join(lines[1:] if lines and lines[0].startswith('%YAML') else lines), Loader=loader)


def read_calibration(path: Path) -> tuple[list[str], dict[str, tuple[np.ndarray, np.ndarray, int, int]], dict[str, np.ndarray]]:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    names = [fs.getNode('names').at(i).string() for i in range(fs.getNode('names').size())]
    calibration = {name: (fs.getNode(f'K_{name}').mat(), fs.getNode(f'D_{name}').mat().reshape(-1),
                          int(fs.getNode(f'W_{name}').real()), int(fs.getNode(f'H_{name}').real())) for name in names}
    ccms = {name: fs.getNode(f'ccm_{name}').mat() if not fs.getNode(f'ccm_{name}').empty() else np.eye(3) for name in names}
    return names, calibration, ccms


def copy_calibration(source_dir: Path, out_dir: Path, set_near_far: bool) -> None:
    """Copies the calibration except intri.yml, optionally setting the near and far planes of NEAR_FAR (line endings kept)."""
    (out_dir / 'optimized').mkdir(exist_ok=True)
    for file in (source_dir / 'optimized').iterdir():
        if file.name != 'intri.yml':
            shutil.copy2(file, out_dir / 'optimized' / file.name)
    if set_near_far and source_dir.name in NEAR_FAR:
        near, far = NEAR_FAR[source_dir.name]
        extrinsics_path = out_dir / 'optimized' / 'extri.yml'
        with open(extrinsics_path, newline='') as file:
            text = file.read()
        text = re.sub(r'^n_(\d+): [^\r\n]*', lambda m: f'n_{m[1]}: {near:.10f}', text, flags=re.M)
        text = re.sub(r'^f_(\d+): [^\r\n]*', lambda m: f'f_{m[1]}: {far:.10f}', text, flags=re.M)
        with open(extrinsics_path, 'w', newline='') as file:
            file.write(text)


def write_intrinsics(path: Path, names: list[str], intrinsics: dict[str, tuple[np.ndarray, int, int]], ccms: dict[str, np.ndarray]) -> None:
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
    fs.write('names', names)
    for name in names:
        K, width, height = intrinsics[name]
        fs.write(f'K_{name}', K)
        fs.write(f'H_{name}', float(height))
        fs.write(f'W_{name}', float(width))
        fs.write(f'D_{name}', np.zeros((5, 1)))
        fs.write(f'ccm_{name}', ccms[name])
    fs.release()


def final_geometry(K: np.ndarray, D: np.ndarray, width: int, height: int, scale: float, work_dir: Path) -> tuple[tuple, int, int]:
    """Size and pinhole intrinsics (pixel centers at +0.5) of COLMAP's image_undistorter (blank_pixels 0) followed by a 50% resize
    with ImageMagick's size rounding."""
    (work_dir / 'images').mkdir(parents=True)
    (work_dir / 'model').mkdir()
    cv2.imwrite(str(work_dir / 'images' / 'frame.bmp'), np.zeros((height, width, 3), np.uint8))
    params = map(float, (K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5, *D[:4]))
    (work_dir / 'model' / 'cameras.txt').write_text(f'1 OPENCV {width} {height} ' + ' '.join(map(repr, params)) + '\n')
    (work_dir / 'model' / 'images.txt').write_text('1 1 0 0 0 0 0 0 1 frame.bmp\n\n')
    (work_dir / 'model' / 'points3D.txt').write_text('')
    subprocess.run(['colmap', 'image_undistorter', '--image_path', str(work_dir / 'images'), '--input_path', str(work_dir / 'model'),
                    '--output_path', str(work_dir / 'undistorted'), '--output_type', 'COLMAP', '--blank_pixels', '0', '--min_scale', '0.2',
                    '--max_scale', '2', '--max_image_size', '-1'], check=True, capture_output=True)
    subprocess.run(['colmap', 'model_converter', '--input_path', str(work_dir / 'undistorted' / 'sparse'), '--output_path', str(work_dir),
                    '--output_type', 'TXT'], check=True, capture_output=True)
    line = next(line for line in (work_dir / 'cameras.txt').read_text().splitlines() if line and not line.startswith('#')).split()
    shutil.rmtree(work_dir)
    width_u, height_u = int(line[2]), int(line[3])
    fx_u, fy_u, cx_u, cy_u = map(float, line[4:8])
    width_f, height_f = (width_u, height_u) if scale == 1.0 else ((width_u + 1) // 2, (height_u + 1) // 2)
    return (fx_u * width_f / width_u, fy_u * height_f / height_u, cx_u * width_f / width_u, cy_u * height_f / height_u), width_f, height_f


def source_coordinates(K: np.ndarray, D: np.ndarray, K_final: tuple, width: int, height: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Output pixel indices -> source index coordinates in the distorted frame (OpenCV model; K_final has pixel centers at +0.5)."""
    fx, fy, cx, cy = K_final
    yy, xx = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing='ij')
    x, y = (xx + 0.5 - cx) / fx, (yy + 0.5 - cy) / fy
    k1, k2, p1, p2, k3 = D[:5]
    r2 = x * x + y * y
    radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
    xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return (K[0, 0] * xd + K[0, 1] * yd + K[0, 2]).contiguous(), (K[1, 1] * yd + K[1, 2]).contiguous()


def extract_camera(job: dict) -> tuple[str, tuple, int, int, int]:
    os.environ['OMP_NUM_THREADS'] = str(job['threads'])
    torch.set_num_threads(job['threads'])
    lanczos = ctypes.CDLL(job['lanczos'])
    K, D, width, height = job['calibration']
    K_final, width_f, height_f = final_geometry(K, D, width, height, job['scale'], Path(job['work_dir']))
    sx, sy = source_coordinates(K, D, K_final, width_f, height_f)
    fx, fy = footprint(sx, sy)
    # chroma is left-sited: horizontally at even luma columns, vertically between luma rows
    sxc, syc = sx / 2.0, (sy - 0.5) / 2.0
    fxc, fyc = footprint(sxc, syc)
    out_dir = Path(job['out_dir'])
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = job['window']
    cw, ch = width // 2, height // 2
    frame_bytes = width * height + 2 * cw * ch
    command = ['ffmpeg', '-v', 'error', '-threads', '4', '-i', job['video'], '-vf', f"select='between(n\\,{start}\\,{end - 1})'",
               '-fps_mode', 'passthrough', '-frames:v', str(end - start), '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-']
    count = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        while len(raw := process.stdout.read(frame_bytes)) == frame_bytes:
            buffer = np.frombuffer(raw, np.uint8)
            Y = torch.from_numpy(buffer[:width * height].reshape(height, width, 1).astype(np.float32))
            UV = torch.from_numpy(np.stack([buffer[width * height:width * height + cw * ch].reshape(ch, cw),
                                            buffer[width * height + cw * ch:].reshape(ch, cw)], -1).astype(np.float32))
            y = (lanczos_warp(lanczos, Y, sx, sy, fx, fy)[..., 0] - 16.0) * (255.0 / 219.0)
            uv = (lanczos_warp(lanczos, UV, sxc, syc, fxc, fyc) - 128.0) * (255.0 / 224.0)
            u, v = uv[..., 0], uv[..., 1]
            # BT.601 (Kr = 0.299, Kb = 0.114)
            r = y + 1.402 * v
            g = y - (0.114 * 1.772 / 0.587) * u - (0.299 * 1.402 / 0.587) * v
            b = y + 1.772 * u
            image = np.clip(np.rint(np.stack([b.numpy(), g.numpy(), r.numpy()], -1)), 0, 255).astype(np.uint8)
            cv2.imwrite(str(out_dir / f'{count:06d}.png'), image, [cv2.IMWRITE_PNG_COMPRESSION, PNG_COMPRESSION])
            count += 1
    if process.returncode != 0 or count != end - start:
        raise RuntimeError(f'{job["video"]}: extracted {count} of {end - start} frames (ffmpeg exit code {process.returncode})')
    return job['name'], K_final, width_f, height_f, count


def rotation_to_quaternion(R: np.ndarray) -> np.ndarray:
    """(w, x, y, z) of a rotation matrix (Shepperd's method)."""
    trace = np.trace(R)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2.0 * np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k])
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q)


def compute_point_cloud(window_dir: Path, test_camera: str) -> None:
    """COLMAP MVS on the first frame of all training cameras with the known calibration -> points3d.ply. Steps and COLMAP defaults
    follow 4DGS's n3v2blender.py, with one PINHOLE camera per SelfCap camera."""
    extrinsics = read_opencv_yaml(window_dir / 'optimized' / 'extri.yml')
    intrinsics = read_opencv_yaml(window_dir / 'optimized' / 'intri.yml')
    names = [name for name in extrinsics['names'] if name != test_camera]
    work_dir = window_dir.parent / f'{window_dir.name}_colmap'
    shutil.rmtree(work_dir, ignore_errors=True)
    (work_dir / 'created' / 'sparse').mkdir(parents=True)
    (work_dir / 'images').mkdir()
    for name in names:
        (work_dir / 'images' / f'{name}.png').symlink_to((window_dir / 'images' / name / '000000.png').resolve())
    database = work_dir / 'database.db'
    # the Qt plugin path opencv sets on import breaks COLMAP's own Qt
    env = {key: value for key, value in os.environ.items() if key != 'QT_QPA_PLATFORM_PLUGIN_PATH'}
    colmap = lambda *args: subprocess.run(['colmap', *args], check=True, env=env)
    colmap('feature_extractor', '--database_path', str(database), '--image_path', str(work_dir / 'images'))
    # known intrinsics for every camera, model files with the database ids
    cameras, images = [], []
    with sqlite3.connect(database) as connection:
        for image_id, camera_id, image_name in sorted(connection.execute('SELECT image_id, camera_id, name FROM images').fetchall(), key=lambda row: row[2]):
            name = image_name[:-4]
            K = intrinsics[f'K_{name}']
            width, height = int(intrinsics[f'W_{name}']), int(intrinsics[f'H_{name}'])
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2] + 0.5, K[1, 2] + 0.5
            connection.execute('UPDATE cameras SET model=1, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=?',
                               (width, height, np.array([fx, fy, cx, cy], np.float64).tobytes(), camera_id))
            q = rotation_to_quaternion(extrinsics[f'Rot_{name}'])
            T = extrinsics[f'T_{name}'].flatten()
            cameras.append(f'{camera_id} PINHOLE {width} {height} {fx} {fy} {cx} {cy}\n')
            images.append(f'{image_id} {q[0]} {q[1]} {q[2]} {q[3]} {T[0]} {T[1]} {T[2]} {camera_id} {image_name}\n\n')
    (work_dir / 'created' / 'sparse' / 'cameras.txt').write_text(''.join(cameras))
    (work_dir / 'created' / 'sparse' / 'images.txt').write_text(''.join(images))
    (work_dir / 'created' / 'sparse' / 'points3D.txt').write_text('')
    colmap('exhaustive_matcher', '--database_path', str(database))
    (work_dir / 'triangulated' / 'sparse').mkdir(parents=True)
    colmap('point_triangulator', '--database_path', str(database), '--image_path', str(work_dir / 'images'),
           '--input_path', str(work_dir / 'created' / 'sparse'), '--output_path', str(work_dir / 'triangulated' / 'sparse'))
    colmap('model_converter', '--input_path', str(work_dir / 'triangulated' / 'sparse'), '--output_path', str(work_dir / 'created' / 'sparse'),
           '--output_type', 'TXT')
    colmap('image_undistorter', '--image_path', str(work_dir / 'images'), '--input_path', str(work_dir / 'created' / 'sparse'),
           '--output_path', str(work_dir / 'dense'))
    colmap('patch_match_stereo', '--workspace_path', str(work_dir / 'dense'))
    colmap('stereo_fusion', '--workspace_path', str(work_dir / 'dense'), '--output_path', str(window_dir / 'points3d.ply'))
    (window_dir / 'points3d.ply.vis').unlink()
    shutil.rmtree(work_dir)


def main() -> None:
    parser = ArgumentParser(description='Extracts the FreeTimeGS evaluation windows or the MoRel scenes from the SelfCap release.')
    parser.add_argument('--raw', type=Path, required=True, help='directory containing the <scene>-release directories')
    parser.add_argument('--out', type=Path, required=True, help='output directory (one subdirectory per window or scene)')
    parser.add_argument('--morel', action='store_true', help='extract MoRel scenes instead of the FreeTimeGS windows')
    parser.add_argument('--scenes', nargs='+', default=None, help='FreeTimeGS windows (default: all six) or MoRel scenes (default: corgi)')
    parser.add_argument('--workers', type=int, default=4, help='cameras processed in parallel')
    parser.add_argument('--threads', type=int, default=4, help='threads per camera')
    parser.add_argument('--skip_point_cloud', action='store_true', help='do not compute points3d.ply (requires COLMAP with CUDA)')
    args = parser.parse_args()

    build_dir = Path(tempfile.mkdtemp())
    lanczos = build_lanczos(build_dir)
    for scene in args.scenes or (['corgi'] if args.morel else list(WINDOWS)):
        if args.morel:
            source, starts, length, test_camera, excluded, scale = MOREL_SCENES[scene]
            start, end = starts[2], starts[2] + length
        else:
            source, (start, end), test_camera, scale = WINDOWS[scene]
        source_dir, out_dir = args.raw / f'{source}-release', args.out / scene
        print(f'{scene}: {source} mp4 frames [{start}, {end}), scale {scale}', flush=True)
        names, calibration, ccms = read_calibration(source_dir / 'optimized' / 'intri.yml')
        jobs = [dict(name=name, video=str(source_dir / 'videos' / f'{name}.mp4'), out_dir=str(out_dir / 'images' / name),
                     work_dir=str(args.out / f'{scene}_tmp' / name), window=(start, end), calibration=calibration[name], scale=scale,
                     threads=args.threads, lanczos=str(lanczos)) for name in names]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = {name: (K_final, width, height, count) for name, K_final, width, height, count in pool.map(extract_camera, jobs)}
        shutil.rmtree(args.out / f'{scene}_tmp')

        # calibration: extrinsics and sync copied, pinhole intrinsics at the final resolution in the OpenCV convention
        copy_calibration(source_dir, out_dir, set_near_far=not args.morel)
        intrinsics = {name: (np.array([[fx, 0.0, cx - 0.5], [0.0, fy, cy - 0.5], [0.0, 0.0, 1.0]]), width, height)
                      for name, ((fx, fy, cx, cy), width, height, _) in results.items()}
        write_intrinsics(out_dir / 'optimized' / 'intri.yml', names, intrinsics, ccms)

        # point clouds of the release: per-frame clouds of the window (named by absolute frame) and dense clouds (FreeTimeGS: the
        # nearest one, MoRel: the ones inside the window plus the last one before it)
        pcd_origin = min(int(file.stem) for file in (source_dir / 'pcds').glob('*.ply'))
        absolute_window = (pcd_origin + start, pcd_origin + end)
        copied = {}
        for directory in sorted(source_dir.glob('pcds*')):
            files = [file for file in directory.glob('*.ply') if absolute_window[0] <= int(file.stem) < absolute_window[1]]
            (out_dir / directory.name).mkdir(exist_ok=True)
            for file in files:
                shutil.copy2(file, out_dir / directory.name / file.name)
            copied[directory.name] = len(files)
        center = (absolute_window[0] + absolute_window[1] - 1) / 2
        for directory in sorted(source_dir.glob('dense_pcds*')):
            if args.morel:
                stems = sorted(int(file.stem) for file in directory.glob('*.ply'))
                files = [directory / f'{stem:06d}.ply' for stem in [stem for stem in stems if stem <= absolute_window[0]][-1:]
                         + [stem for stem in stems if absolute_window[0] < stem < absolute_window[1]]]
                copied[directory.name] = [file.name for file in files]
            else:
                files = [min(directory.glob('*.ply'), key=lambda file: (abs(int(file.stem) - center), int(file.stem)))]
                copied[directory.name] = files[0].name
            (out_dir / directory.name).mkdir(exist_ok=True)
            for file in files:
                shutil.copy2(file, out_dir / directory.name / file.name)

        metadata = dict(source_scene=f'{source}-release', mp4_window=[start, end], pcd_origin=pcd_origin, absolute_window=list(absolute_window))
        if args.morel:
            windows = {key: [s - start, s - start + n] for (key, n), s in zip(MOREL_LENGTHS.items(), starts)}
            metadata.update(windows={**windows, 'long': [0, length]}, test_camera=test_camera, morel_excluded_cameras=excluded)
        else:
            metadata.update(test_camera=test_camera)
        metadata.update(
            scale=scale, fps=60.0, image_format=f'png (compression {PNG_COMPRESSION})',
            undistortion='one-step Lanczos-3 resampling (ImageMagick-style footprint widening) of the native yuv420p planes at the final pixel '
                         'positions; geometry of colmap image_undistorter (blank_pixels 0) followed by mogrify -resize 50% (no resize at scale 1)',
            color='luma and left-sited chroma resampled separately, limited-range BT.601 -> full-range RGB, rounded',
            intrinsics_convention='OpenCV/EasyVolcap (pixel centers at integer coordinates)',
            frames_per_camera={name: result[3] for name, result in results.items()}, point_clouds=copied,
            image_size_by_camera={name: [result[1], result[2]] for name, result in results.items()},
        )
        (out_dir / ('morel_meta.json' if args.morel else 'ftgs_meta.json')).write_text(json.dumps(metadata, indent=2))
        if not args.morel and not args.skip_point_cloud:
            compute_point_cloud(out_dir, test_camera)
        print(f'{scene}: done ({sum(result[3] for result in results.values())} images)', flush=True)
    shutil.rmtree(build_dir)


if __name__ == '__main__':
    main()
