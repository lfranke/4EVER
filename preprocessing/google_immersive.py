#! /usr/bin/env python3

"""
google_immersive.py: Converts Google Immersive Light Field Video scenes (https://github.com/augmentedperception/deepview_video_dataset)
into undistorted pinhole frames for the GoogleImmersive loader.

Per camera, every frame is decoded with ffmpeg, resampled from the fisheye source into a pinhole camera (bilinear lookups at
SUPERSAMPLING x SUPERSAMPLING positions per output pixel, box averaged) at half the source resolution (1280x960), and written as
8-bit png. The pinhole camera keeps the source principal point (relative position); its focal length is the smallest multiple of
0.01 of the fisheye focal length for which every output pixel of every camera lies inside its source image (no invalid borders).
The principal points of models.json have pixel centers at +0.5 (COLMAP convention). Cameras without a video are skipped.
Output per scene: images/<camera>/<frame:06d>.png, cameras.json (pixel centers at +0.5, OpenCV camera axes, c2w; camera_0001 is the
test camera), models.json (copy), and points3d.ply (COLMAP triangulation of the first frame with the known poses, workspace in colmap/).

Requirements: ffmpeg, COLMAP (CPU is sufficient).

Usage: python src/Methods/<Method>/preprocessing/google_immersive.py --raw <dir with one directory per scene (models.json + camera_*.mp4)> \
           --out dataset/google_immersive [--scenes 02_Flames ...] [--workers 12]
"""

import json
import math
import shutil
import sqlite3
import subprocess
from argparse import ArgumentParser
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

# the seven scenes used by SpacetimeGaussians
SCENES = ['01_Welder', '02_Flames', '04_Truck', '09_Alexa_Meade_Exhibit', '10_Alexa_Meade_Face_Paint_1', '11_Alexa_Meade_Face_Paint_2', '12_Cave']
IMAGE_SCALE = 0.5
SUPERSAMPLING = 4
FPS = 30000 / 1001
TEST_CAMERA = 'camera_0001'


def rotvec_to_matrix(rotvec: list[float]) -> np.ndarray:
    """Rotation matrix of an axis-angle vector (via the quaternion, as scipy's Rotation)."""
    x, y, z = map(float, rotvec)
    angle = math.sqrt(x * x + y * y + z * z)
    scale = 0.5 - angle ** 2 / 48 + angle ** 4 / 3840 if angle <= 1e-3 else math.sin(angle / 2) / angle
    x, y, z, w = x * scale, y * scale, z * scale, math.cos(angle / 2)
    return np.array([[x * x - y * y - z * z + w * w, 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), -x * x + y * y - z * z + w * w, 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), -x * x - y * y + z * z + w * w]])


def matrix_to_quaternion(m: np.ndarray) -> np.ndarray:
    """(x, y, z, w) of a rotation matrix (as scipy's Rotation)."""
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    choice = int(np.argmax([m[0, 0], m[1, 1], m[2, 2], trace]))
    if choice == 3:
        q = [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], 1 + trace]
    else:
        i, j, k = choice, (choice + 1) % 3, (choice + 2) % 3
        q = [0.0] * 4
        q[i] = 1 - trace + 2 * m[i, i]
        q[j] = m[j, i] + m[i, j]
        q[k] = m[k, i] + m[i, k]
        q[3] = m[k, j] - m[j, k]
    q = np.array(q)
    return q / np.linalg.norm(q)


def fisheye_to_source(view: dict, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maps normalized pinhole coordinates to source pixel indices (integer pixel centers, as used by cv2.remap)."""
    k1, k2 = view['radial_distortion'][:2]
    r = np.sqrt(x * x + y * y)
    theta = np.arctan(r)
    theta2 = theta * theta
    factor = view['focal_length'] * theta * (1.0 + theta2 * (k1 + theta2 * k2)) / np.maximum(r, 1e-12)
    return view['principal_point'][0] - 0.5 + factor * x, view['principal_point'][1] - 0.5 + factor * y


def pinhole_intrinsics(view: dict, focal_scale: float) -> tuple[int, int, float, float, float]:
    """Returns width, height, focal length, and principal point (pixel centers at +0.5) of the output camera."""
    width, height = round(view['width'] * IMAGE_SCALE), round(view['height'] * IMAGE_SCALE)
    scale_x, scale_y = width / view['width'], height / view['height']
    return width, height, focal_scale * view['focal_length'] * scale_x, view['principal_point'][0] * scale_x, view['principal_point'][1] * scale_y


def is_valid(view: dict, focal_scale: float) -> bool:
    """Checks whether all output pixels (outermost supersampled positions) lie inside the source image."""
    width, height, focal, center_x, center_y = pinhole_intrinsics(view, focal_scale)
    offset = 0.5 / SUPERSAMPLING
    xs = np.concatenate([np.linspace(offset, width - offset, 2 * width), np.full(2 * height, offset), np.full(2 * height, width - offset)])
    ys = np.concatenate([np.full(width, offset), np.full(width, height - offset), np.linspace(offset, height - offset, 2 * height), np.linspace(offset, height - offset, 2 * height)])
    map_x, map_y = fisheye_to_source(view, (xs - center_x) / focal, (ys - center_y) / focal)
    # bilinear lookups need both neighbors inside the image
    return bool((map_x >= 0).all() and (map_x <= view['width'] - 1).all() and (map_y >= 0).all() and (map_y <= view['height'] - 1).all())


def count_frames(video: Path) -> int:
    output = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_packets', '-show_entries', 'stream=nb_read_packets',
                             '-of', 'csv=p=0', str(video)], check=True, capture_output=True, text=True).stdout
    return int(output.strip())


def process_camera(args: tuple) -> str:
    view, video, output_dir, focal_scale, num_frames = args
    width, height, focal, center_x, center_y = pinhole_intrinsics(view, focal_scale)
    xs = (np.arange(width * SUPERSAMPLING, dtype=np.float64) + 0.5) / SUPERSAMPLING
    ys = (np.arange(height * SUPERSAMPLING, dtype=np.float64) + 0.5) / SUPERSAMPLING
    map_x, map_y = fisheye_to_source(view, *np.meshgrid((xs - center_x) / focal, (ys - center_y) / focal))
    map_x, map_y = map_x.astype(np.float32), map_y.astype(np.float32)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_width, source_height = int(view['width']), int(view['height'])
    frame_bytes = source_width * source_height * 3 * 2
    process = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', str(video), '-frames:v', str(num_frames), '-f', 'rawvideo',
                                '-pix_fmt', 'bgr48le', '-sws_flags', 'bicubic+accurate_rnd+full_chroma_int', '-'], stdout=subprocess.PIPE)
    for frame_idx in range(num_frames):
        buffer = process.stdout.read(frame_bytes)
        if len(buffer) != frame_bytes:
            raise RuntimeError(f'{video}: frame {frame_idx} incomplete')
        frame = np.frombuffer(buffer, dtype=np.uint16).reshape(source_height, source_width, 3).astype(np.float32)
        image = cv2.remap(frame, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        image = image.reshape(height, SUPERSAMPLING, width, SUPERSAMPLING, 3).mean(axis=(1, 3))
        image = np.clip(np.rint(image * (255.0 / 65535.0)), 0, 255).astype(np.uint8)
        cv2.imwrite(str(output_dir / f'{frame_idx:06d}.png'), image)
    process.stdout.close()
    process.wait()
    return view['name']


def triangulate(scene_dir: Path, cameras: dict, num_threads: int) -> int:
    """Triangulates SIFT matches of the first frame with the known poses and writes points3d.ply."""
    work_dir = scene_dir / 'colmap'
    shutil.rmtree(work_dir, ignore_errors=True)
    image_dir = work_dir / 'images'
    image_dir.mkdir(parents=True)
    for name in cameras:
        (image_dir / f'{name}.png').symlink_to((scene_dir / 'images' / name / '000000.png').resolve())
    database = work_dir / 'database.db'
    colmap = lambda *args: subprocess.run(['colmap', *args], check=True, stdout=subprocess.DEVNULL)
    colmap('feature_extractor', '--database_path', str(database), '--image_path', str(image_dir), '--ImageReader.camera_model', 'PINHOLE',
           '--ImageReader.single_camera_per_image', '1', '--SiftExtraction.use_gpu', '0', '--SiftExtraction.num_threads', str(num_threads))
    colmap('exhaustive_matcher', '--database_path', str(database), '--SiftMatching.use_gpu', '0', '--SiftMatching.num_threads', str(num_threads))
    # known model with the database ids
    with sqlite3.connect(database) as connection:
        rows = connection.execute('SELECT image_id, camera_id, name FROM images').fetchall()
    sparse_in = work_dir / 'sparse_in'
    sparse_in.mkdir()
    camera_lines, image_lines = [], []
    for image_id, camera_id, name in rows:
        camera = cameras[Path(name).stem]
        camera_lines.append(f'{camera_id} PINHOLE {camera["width"]} {camera["height"]} {camera["focal_x"]} {camera["focal_y"]} {camera["center_x"]} {camera["center_y"]}')
        w2c = np.linalg.inv(np.array(camera['c2w']))
        qx, qy, qz, qw = matrix_to_quaternion(w2c[:3, :3])
        image_lines.append(f'{image_id} {qw} {qx} {qy} {qz} {w2c[0, 3]} {w2c[1, 3]} {w2c[2, 3]} {camera_id} {name}\n')
    (sparse_in / 'cameras.txt').write_text('\n'.join(camera_lines) + '\n')
    (sparse_in / 'images.txt').write_text('\n'.join(image_lines) + '\n')
    (sparse_in / 'points3D.txt').write_text('')
    sparse_out = work_dir / 'sparse'
    sparse_out.mkdir()
    colmap('point_triangulator', '--database_path', str(database), '--image_path', str(image_dir), '--input_path', str(sparse_in),
           '--output_path', str(sparse_out), '--Mapper.ba_refine_focal_length', '0', '--Mapper.ba_refine_principal_point', '0',
           '--Mapper.ba_refine_extra_params', '0', '--Mapper.num_threads', str(num_threads))
    colmap('model_converter', '--input_path', str(sparse_out), '--output_path', str(scene_dir / 'points3d.ply'), '--output_type', 'PLY')
    colmap('model_converter', '--input_path', str(sparse_out), '--output_path', str(sparse_out), '--output_type', 'TXT')
    return sum(1 for line in (sparse_out / 'points3D.txt').read_text().splitlines() if line and not line.startswith('#'))


def main() -> None:
    parser = ArgumentParser(description='Converts Google Immersive Light Field Video scenes for the GoogleImmersive loader.')
    parser.add_argument('--raw', type=Path, required=True, help='directory with one directory per scene (models.json + camera_*.mp4)')
    parser.add_argument('--out', type=Path, required=True, help='output directory (one subdirectory per scene)')
    parser.add_argument('--scenes', nargs='+', default=SCENES)
    parser.add_argument('--workers', type=int, default=12, help='cameras processed in parallel')
    args = parser.parse_args()

    for scene in args.scenes:
        raw_dir, scene_dir = args.raw / scene, args.out / scene
        views = [view for view in json.loads((raw_dir / 'models.json').read_text()) if (raw_dir / f'{view["name"]}.mp4').exists()]
        focal_scale = 0.5
        while not all(is_valid(view, focal_scale) for view in views):
            focal_scale = round(focal_scale + 0.01, 2)
        num_frames = min(count_frames(raw_dir / f'{view["name"]}.mp4') for view in views)
        print(f'{scene}: {len(views)} cameras, {num_frames} frames, focal scale {focal_scale:.2f}', flush=True)

        cameras = {}
        for view in views:
            width, height, focal, center_x, center_y = pinhole_intrinsics(view, focal_scale)
            c2w = np.eye(4)
            # orientation is the world-to-camera rotation (axis-angle), position the camera center
            c2w[:3, :3] = rotvec_to_matrix(view['orientation']).T
            c2w[:3, 3] = view['position']
            cameras[view['name']] = dict(width=width, height=height, focal_x=focal, focal_y=focal, center_x=center_x, center_y=center_y, c2w=c2w.tolist())
        scene_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(raw_dir / 'models.json', scene_dir / 'models.json')
        metadata = dict(fps=FPS, num_frames=num_frames, test_camera=TEST_CAMERA, focal_scale=focal_scale, image_scale=IMAGE_SCALE,
                        supersampling=SUPERSAMPLING, cameras=cameras)
        (scene_dir / 'cameras.json').write_text(json.dumps(metadata, indent=2))

        jobs = [(view, raw_dir / f'{view["name"]}.mp4', scene_dir / 'images' / view['name'], focal_scale, num_frames) for view in views]
        with Pool(args.workers) as pool:
            for name in pool.imap_unordered(process_camera, jobs):
                print(f'  {name} done', flush=True)
        print(f'{scene}: {triangulate(scene_dir, cameras, args.workers)} triangulated points', flush=True)


if __name__ == '__main__':
    main()
