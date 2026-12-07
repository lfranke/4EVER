#! /usr/bin/env python3

"""
n3dv.py: Converts Neural 3D Video scenes (https://github.com/facebookresearch/Neural_3D_Video) into the D-NeRF/Blender format of
the N3DVBlender loader, following 4DGS's n3v2blender.py (https://github.com/fudan-zvg/4d-gaussian-splatting).

Per scene: all frames of every video as png (images/cam<XX>_<frame:04d>.png), transforms_train.json / transforms_test.json (cam00 is
the test camera) computed from poses_bounds.npy, points3d.ply from a COLMAP MVS reconstruction of the first frame of all training
cameras with the known poses, and images_2 with every frame downscaled by 50% using ImageMagick (Lanczos), which the loader uses
at IMAGE_SCALE_FACTOR 0.5.

Requirements: ffmpeg, ImageMagick (mogrify), COLMAP with CUDA (patch_match_stereo).

Usage: python src/Methods/<Method>/preprocessing/n3dv.py --raw <dir with one directory per scene (cam*.mp4 + poses_bounds.npy)> \
           --out dataset/n3dv [--scenes coffee_martini ...] [--workers 8]
"""

import json
import math
import shutil
import sqlite3
import subprocess
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SCENES = ['coffee_martini', 'cook_spinach', 'cut_roasted_beef', 'flame_salmon_1', 'flame_steak', 'sear_steak']


def closest_point_2_lines(oa: np.ndarray, da: np.ndarray, ob: np.ndarray, db: np.ndarray) -> tuple[np.ndarray, float]:
    """Point closest to both rays o + t * d, and a weight that goes to 0 for parallel rays."""
    da = da / np.linalg.norm(da)
    db = db / np.linalg.norm(db)
    c = np.cross(da, db)
    denom = np.linalg.norm(c) ** 2
    t = ob - oa
    ta = np.linalg.det([t, db, c]) / (denom + 1e-10)
    tb = np.linalg.det([t, da, c]) / (denom + 1e-10)
    if ta > 0:
        ta = 0
    if tb > 0:
        tb = 0
    return (oa + ta * da + ob + tb * db) * 0.5, denom


def rotmat(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = np.dot(a, b)
    s = np.linalg.norm(v)
    kmat = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + kmat + kmat.dot(kmat) * ((1 - c) / (s ** 2 + 1e-10))


def write_transforms(scene_dir: Path, poses_bounds: np.ndarray) -> list[dict]:
    """Writes transforms_train.json / transforms_test.json and returns the training frames."""
    images = [f'images/{path.name}' for path in sorted((scene_dir / 'images').glob('*.png'))]
    cams = sorted(set(image[7:12] for image in images))
    N = poses_bounds.shape[0]
    assert N == len(cams), f'{N} poses for {len(cams)} videos'
    poses = poses_bounds[:, :15].reshape(-1, 3, 5)
    H, W, fl = poses[0, :, -1]
    # inverse of LLFF's pose convention
    poses = np.concatenate([poses[..., 1:2], poses[..., 0:1], -poses[..., 2:3], poses[..., 3:4]], -1)
    poses = np.concatenate([poses, np.tile(np.array([0, 0, 0, 1]), (len(poses), 1, 1))], axis=1)
    # colmap2nerf conventions: swap y and z, flip the world upside down, rotate the mean up vector to +z
    poses[:, 0:3, 1] *= -1
    poses[:, 0:3, 2] *= -1
    poses = poses[:, [1, 0, 2, 3], :]
    poses[:, 2, :] *= -1
    up = poses[:, 0:3, 1].sum(0)
    R = np.pad(rotmat(up / np.linalg.norm(up), [0, 0, 1]), [0, 1])
    R[-1, -1] = 1
    poses = R @ poses
    # center at the point the cameras look at, average camera distance 4
    totw = 0.0
    totp = np.array([0.0, 0.0, 0.0])
    for i in range(N):
        mf = poses[i, :3, :]
        for j in range(i + 1, N):
            mg = poses[j, :3, :]
            p, w = closest_point_2_lines(mf[:, 3], mf[:, 2], mg[:, 3], mg[:, 2])
            if w > 0.01:
                totp += p * w
                totw += w
    poses[:, :3, 3] -= totp / totw
    poses[:, :3, 3] *= 4.0 / np.linalg.norm(poses[:, :3, 3], axis=-1).mean()

    frames = {'train': [], 'test': []}
    for i in range(N):
        frames['test' if i == 0 else 'train'] += [{'file_path': image.split('.')[0], 'transform_matrix': poses[i].tolist(),
                                                   'time': int(image.split('.')[0][-4:]) / 30.} for image in images if cams[i] in image]
    for subset in ['train', 'test']:
        with open(scene_dir / f'transforms_{subset}.json', 'w') as f:
            json.dump({'w': W, 'h': H, 'fl_x': fl, 'fl_y': fl, 'cx': W // 2, 'cy': H // 2, 'frames': frames[subset]}, f, indent=2)
    return frames['train']


def compute_point_cloud(scene_dir: Path, train_frames: list[dict]) -> None:
    """COLMAP MVS on the first frame of all training cameras with the known poses and intrinsics -> points3d.ply."""
    with open(scene_dir / 'transforms_train.json') as f:
        transforms = json.load(f)
    W, H, cx, cy, fx, fy = int(transforms['w']), int(transforms['h']), transforms['cx'], transforms['cy'], transforms['fl_x'], transforms['fl_y']
    work_dir = scene_dir / 'tmp'
    shutil.rmtree(work_dir, ignore_errors=True)
    (work_dir / 'created' / 'sparse').mkdir(parents=True)
    (work_dir / 'images').mkdir()
    blender2opencv = np.diag([1, -1, -1, 1])
    images = []
    for frame in train_frames:
        if frame['time'] == 0:
            name = frame['file_path'].split('/')[-1] + '.png'
            (work_dir / 'images' / name).symlink_to((scene_dir / 'images' / name).resolve())
            pose = np.array(frame['transform_matrix']) @ blender2opencv
            R = np.linalg.inv(pose[:3, :3])
            T = -np.matmul(R, pose[:3, 3])
            q0 = 0.5 * math.sqrt(1 + R[0, 0] + R[1, 1] + R[2, 2])
            q1 = (R[2, 1] - R[1, 2]) / (4 * q0)
            q2 = (R[0, 2] - R[2, 0]) / (4 * q0)
            q3 = (R[1, 0] - R[0, 1]) / (4 * q0)
            images.append(f'{len(images) + 1} {q0} {q1} {q2} {q3} {T[0]} {T[1]} {T[2]} 1 {name}\n\n')
    (work_dir / 'created' / 'sparse' / 'cameras.txt').write_text(f'1 PINHOLE {W} {H} {fx} {fy} {cx} {cy}')
    (work_dir / 'created' / 'sparse' / 'images.txt').write_text(''.join(images))
    (work_dir / 'created' / 'sparse' / 'points3D.txt').write_text('')
    database = work_dir / 'database.db'
    colmap = lambda *args: subprocess.run(['colmap', *args], check=True)
    colmap('feature_extractor', '--database_path', str(database), '--image_path', str(work_dir / 'images'))
    # known intrinsics for camera 1
    with sqlite3.connect(database) as connection:
        connection.execute('UPDATE cameras SET model=1, width=?, height=?, params=?, prior_focal_length=1 WHERE camera_id=1',
                           (W, H, np.array([fx, fy, cx, cy], np.float64).tobytes()))
    colmap('exhaustive_matcher', '--database_path', str(database))
    (work_dir / 'triangulated' / 'sparse').mkdir(parents=True)
    colmap('point_triangulator', '--database_path', str(database), '--image_path', str(work_dir / 'images'),
           '--input_path', str(work_dir / 'created' / 'sparse'), '--output_path', str(work_dir / 'triangulated' / 'sparse'))
    colmap('model_converter', '--input_path', str(work_dir / 'triangulated' / 'sparse'), '--output_path', str(work_dir / 'created' / 'sparse'),
           '--output_type', 'TXT')
    colmap('image_undistorter', '--image_path', str(work_dir / 'images'), '--input_path', str(work_dir / 'created' / 'sparse'),
           '--output_path', str(work_dir / 'dense'))
    colmap('patch_match_stereo', '--workspace_path', str(work_dir / 'dense'))
    colmap('stereo_fusion', '--workspace_path', str(work_dir / 'dense'), '--output_path', str(scene_dir / 'points3d.ply'))
    (scene_dir / 'points3d.ply.vis').unlink()
    shutil.rmtree(work_dir)


def main() -> None:
    parser = ArgumentParser(description='Converts Neural 3D Video scenes for the N3DVBlender loader.')
    parser.add_argument('--raw', type=Path, required=True, help='directory with one directory per scene (cam*.mp4 + poses_bounds.npy)')
    parser.add_argument('--out', type=Path, required=True, help='output directory (one subdirectory per scene)')
    parser.add_argument('--scenes', nargs='+', default=SCENES)
    parser.add_argument('--workers', type=int, default=8, help='videos decoded / downscaled in parallel')
    parser.add_argument('--skip_point_cloud', action='store_true', help='do not compute points3d.ply (requires COLMAP with CUDA)')
    args = parser.parse_args()

    for scene in args.scenes:
        raw_dir, scene_dir = args.raw / scene, args.out / scene
        videos = sorted(raw_dir.glob('cam*.mp4'))
        print(f'{scene}: {len(videos)} videos', flush=True)
        (scene_dir / 'images').mkdir(parents=True, exist_ok=True)
        (scene_dir / 'images_2').mkdir(exist_ok=True)
        run = lambda command: subprocess.run(command, check=True)
        with ThreadPoolExecutor(args.workers) as pool:
            list(pool.map(run, [['ffmpeg', '-v', 'error', '-i', str(video), '-start_number', '0', str(scene_dir / 'images' / f'{video.stem}_%04d.png')]
                                for video in videos]))
            list(pool.map(run, [['mogrify', '-path', str(scene_dir / 'images_2'), '-resize', '50%', *map(str, sorted((scene_dir / 'images').glob(f'{video.stem}_*.png')))]
                                for video in videos]))
        train_frames = write_transforms(scene_dir, np.load(raw_dir / 'poses_bounds.npy'))
        if not args.skip_point_cloud:
            compute_point_cloud(scene_dir, train_frames)
        print(f'{scene}: done', flush=True)


if __name__ == '__main__':
    main()
