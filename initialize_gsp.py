# """
# Developer: keunmokoo@hanyang.ac.kr
# Date: 2024.11.27
# DO NOT USE THIS CODE IN PRODUCTION. RESEARCH PURPOSE ONLY.
# LISENSE ISSUE NOT RESOLVED.
# """
import argparse
import math
import os
import numpy as np
import functools
import trimesh
import copy
from tqdm import tqdm
import pickle
from scipy.spatial.transform import Rotation
import tempfile
import shutil
from pathlib import Path
from plyfile import PlyData, PlyElement
import time
import datetime
import eval_pose

from mast3r.model import AsymmetricMASt3R
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.cloud_opt.tsdf_optimizer import TSDFPostProcess

import mast3r.utils.path_to_dust3r  # noqa
from dust3r.image_pairs import make_pairs, make_pairs_retrieval
from dust3r.utils.image import load_images
from dust3r.utils.device import to_numpy
from dust3r.viz import add_scene_cam, CAM_COLORS, OPENGL, pts3d_to_trimesh, cat_meshes
from dust3r.demo import get_args_parser as dust3r_get_args_parser

import open3d as o3d
# from dust3r.dust3r.image_pairs import make_pairs
# from dust3r.dust3r.utils.image import load_images
# from dust3r.dust3r.utils.device import to_numpy
# from dust3r.dust3r.viz import add_scene_cam, CAM_COLORS, OPENGL, pts3d_to_trimesh, cat_meshes
# from dust3r.dust3r.demo import get_args_parser as dust3r_get_args_parser

import sys
sys.path.append("/home/keunmo/workspace/Hierarchical-Localization")
from hloc import extract_features, pairs_from_retrieval


class SparseGAState():
    def __init__(self, sparse_ga, should_delete=False, cache_dir=None, outfile_name=None):
        self.sparse_ga = sparse_ga
        self.cache_dir = cache_dir
        self.outfile_name = outfile_name
        self.should_delete = should_delete

    def __del__(self):
        if not self.should_delete:
            return
        if self.cache_dir is not None and os.path.isdir(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        self.cache_dir = None
        if self.outfile_name is not None and os.path.isfile(self.outfile_name):
            os.remove(self.outfile_name)
        self.outfile_name = None


def run_mast3r(outdir, model, device, image_dir, image_size, optim_level, lr1, niter1, lr2, niter2, 
                min_conf_thr, matching_conf_thr, clean_depth, scenegraph_type, 
                winsize, win_cyclic, refid, TSDF_thresh, shared_intrinsics, save=True, **kw):
    # load images
    filelist = sorted(os.listdir(image_dir))
    for i in range(len(filelist)):
        filelist[i] = os.path.join(image_dir, filelist[i])
    # imgs, _, folder_content = load_images(filelist, size=image_size, square_ok=True)
    # if len(imgs) == 1:
    #     imgs = [imgs[0], copy.deepcopy(imgs[0])]
    #     imgs[1]['idx'] = 1
    #     filelist = [filelist[0], filelist[0] + '_2']
    imgs = load_images(filelist, size=image_size, square_ok=True)
    filelist = [img['impath'] for img in imgs]
    if len(imgs) == 1:
        imgs = [imgs[0], copy.deepcopy(imgs[0])]
        imgs[1]['idx'] = 1
        filelist = [imgs[0]['impath'], imgs[0]['impath']+'_2']
    
    scene_graph_params = [scenegraph_type]
    if scenegraph_type in ["swin", "logwin"]:
        max_winsize = check_max_winsize(scenegraph_type, len(imgs), win_cyclic)
        if winsize > max_winsize:
            print(f"Warning: winsize {winsize} is too large for {scenegraph_type} scenegraph. Setting winsize to {max_winsize}")
            winsize = max_winsize
        scene_graph_params.append(str(winsize))
    elif scenegraph_type == "oneref":
        scene_graph_params.append(str(refid))
    if scenegraph_type in ["swin", "logwin"] and not win_cyclic:
        scene_graph_params.append('noncyclic')
    if scenegraph_type == "retrieval":
        scene_graph_params.append(str(winsize))
    scene_graph = '-'.join(scene_graph_params)

    if scene_graph.startswith('retrieval'):
        try:
            num_matches = int(scene_graph.split('-')[1])
        except Exception as e:
            num_matches = 3
        # references = [p for p in os.listdir(image_dir)]
        sfm_pairs = os.path.join(outdir, 'pairs-retrieval.txt')
        retrieval_conf = extract_features.confs['netvlad']
        global_descriptors = extract_features.main(retrieval_conf, Path(image_dir), Path(outdir), image_list=filelist)
        pairs_from_retrieval.main(Path(global_descriptors), Path(sfm_pairs), num_matched=num_matches)
        pairs = make_pairs_retrieval(sfm_pairs, image_dir, filelist, imgs, prefilter=None, symmetrize=True)
    else:
        pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True)

    # pairs = make_pairs(imgs, scene_graph=scene_graph, prefilter=None, symmetrize=True)
    if optim_level == 'coarse':
        niter2 = 0
    # Sparse GA (forward mast3r -> matching -> 3D optim -> 2D refinement -> triangulation)
    # if current_scene_state is not None and \
    #     not current_scene_state.should_delete and \
    #         current_scene_state.cache_dir is not None:
    #     cache_dir = current_scene_state.cache_dir
    # else:
    cache_dir = os.path.join(outdir, 'cache')
    os.makedirs(cache_dir, exist_ok=True)
    scene = sparse_global_alignment(filelist, pairs, cache_dir,
                                    model, lr1=lr1, niter1=niter1, lr2=lr2, niter2=niter2, device=device,
                                    opt_depth='depth' in optim_level, shared_intrinsics=shared_intrinsics,
                                    matching_conf_thr=matching_conf_thr, **kw)
    # if current_scene_state is not None and \
    #     not current_scene_state.should_delete and \
    #         current_scene_state.outfile_name is not None:
    #     outfile_name = current_scene_state.outfile_name
    # else:
    #     outfile_name = tempfile.mktemp(suffix='_scene.glb', dir=outdir)
    outfile_name = tempfile.mktemp(suffix='_scene.glb', dir=outdir)
    scene_state = SparseGAState(scene, False, cache_dir, outfile_name)

    # if scene_state is None:
    #     return None
    # outfile = scene_state.outfile_name
    # if outfile is None:
    #     return None

    # get optimized values from scene
    scene = scene_state.sparse_ga
    rgbimg = scene.imgs
    focals = scene.get_focals().cpu()
    cams2world = scene.get_im_poses().cpu()
    intrinsics = to_numpy(scene.intrinsics)
    # 3D pointcloud from depthmap, poses and intrinsics
    if TSDF_thresh > 0:
        tsdf = TSDFPostProcess(scene, TSDF_thresh=TSDF_thresh)
        pts3d, depths, confs = to_numpy(tsdf.get_dense_pts3d(clean_depth=clean_depth))
    else:
        pts3d, depths, confs = to_numpy(scene.get_dense_pts3d(clean_depth=clean_depth))
    msk = to_numpy([c > min_conf_thr for c in confs])

    # convert to numpy
    assert len(pts3d) == len(msk) <= len(imgs) <= len(cams2world) == len(focals)
    pts3d = to_numpy(pts3d)
    rgbimg = to_numpy(rgbimg)
    focals = to_numpy(focals)
    cams2world = to_numpy(cams2world)

    paths = [img['instance'] for img in imgs]
    true_shapes = [(img['true_shape'][0][0], img['true_shape'][0][1]) for img in imgs] # h, w
    orig_shapes = [(img['orig_shape'][0][0], img['orig_shape'][0][1]) for img in imgs] # h, w
    img_meta = {'names': paths, 'true_sizes': true_shapes, 'orig_sizes': orig_shapes}

    # reshape for dust3r compatibility
    for i in range(len(pts3d)):
        pts3d[i] = pts3d[i].reshape(*true_shapes[i], 3)
        depths[i] = depths[i].reshape(*true_shapes[i])
    focals = focals.reshape(-1, 1)

    if save:
        np.save(os.path.join(outdir, 'rgbimgs.npy'), rgbimg)
        np.save(os.path.join(outdir, 'depths.npy'), depths)
        np.save(os.path.join(outdir, 'confs.npy'), confs)
        np.save(os.path.join(outdir, 'focals.npy'), focals)
        np.save(os.path.join(outdir, 'cams2world.npy'), cams2world)
        np.save(os.path.join(outdir, 'pts3d.npy'), pts3d)
        np.save(os.path.join(outdir, 'masks.npy'), msk)
        np.save(os.path.join(outdir, 'intrinsics.npy'), intrinsics)
        np.save(os.path.join(outdir, 'img_meta.npy'), img_meta)
        with open(os.path.join(outdir, 'img_meta.pkl'), 'wb') as f:
            pickle.dump(img_meta, f)
        # with open(os.path.join(outdir, 'scene_state.pkl'), 'wb') as f:
        #     pickle.dump(scene_state, f)
    
    return img_meta, rgbimg, depths, confs, focals, cams2world, pts3d, msk, intrinsics


def check_max_winsize(scenegraph_type, num_files, win_cyclic):
    if scenegraph_type == "swin":
        if win_cyclic:
            max_winsize = max(1, math.ceil((num_files - 1) / 2))
        else:
            max_winsize = num_files - 1
    elif scenegraph_type == "logwin":
        if win_cyclic:
            half_size = math.ceil((num_files - 1) / 2)
            max_winsize = max(1, math.ceil(math.log(half_size, 2)))
        else:
            max_winsize = max(1, math.ceil(math.log(num_files, 2)))
    return max_winsize


def storePly(path, xyz, rgb):
    # Define the dtype for the structured array
    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    
    normals = np.zeros_like(xyz)

    elements = np.empty(xyz.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz, normals, rgb), axis=1)
    elements[:] = list(map(tuple, attributes))

    # Create the PlyData object and write to file
    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def storeDownsampledPly(path, xyz, rgb, downsample_factor=0.01):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    pcd.colors = o3d.utility.Vector3dVector(rgb / 255.0)
    downsampled_pcd = pcd.voxel_down_sample(voxel_size=downsample_factor)
    # o3d.io.write_point_cloud(path, downsampled_pcd)
    xyz_ds = np.asarray(downsampled_pcd.points, dtype=np.float32)
    rgb_ds = (np.asarray(downsampled_pcd.colors) * 255.0).astype(np.uint8)

    dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4'),
            ('nx', 'f4'), ('ny', 'f4'), ('nz', 'f4'),
            ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    normals = np.zeros_like(xyz_ds)
    elements = np.empty(xyz_ds.shape[0], dtype=dtype)
    attributes = np.concatenate((xyz_ds, normals, rgb_ds), axis=1)
    elements[:] = list(map(tuple, attributes))

    vertex_element = PlyElement.describe(elements, 'vertex')
    ply_data = PlyData([vertex_element])
    ply_data.write(path)


def get_colmap_model(pts3d, masks, rgbimgs, img_meta, focals, cams2world, colmap_path, downsample_factor):
    names = img_meta['names']
    true_sizes = img_meta['true_sizes']
    tgt_sizes = img_meta['orig_sizes']
    pts = np.concatenate([p[m] for p, m in zip(pts3d, masks)])
    col = (np.concatenate([p[m] for p, m in zip(rgbimgs, masks)])*255.0).astype(np.uint8)
    if not os.path.exists(colmap_path):
        os.makedirs(colmap_path)
    # storePly(os.path.join(colmap_path, "points3D_orig.ply"), pts, col)
    if downsample_factor == 0:
        storePly(os.path.join(colmap_path, "points3D.ply"), pts, col)
    else:
        storeDownsampledPly(os.path.join(colmap_path, "points3D.ply"), pts, col, downsample_factor)
    os.system(f"touch {os.path.join(colmap_path, 'points3D.txt')}")
    # write cameras.txt
    with open(os.path.join(colmap_path, "cameras.txt"), "w") as f:
        for i, focal in enumerate(focals):
            h_orig, w_orig = tgt_sizes[i]
            h, w = true_sizes[i]
            scale_x = w_orig / w
            scale_y = h_orig / h
            fx = focal[0] * scale_x
            fy = focal[0] * scale_y
            cx = w_orig / 2
            cy = h_orig / 2
            f.write(f"{i} PINHOLE {w_orig} {h_orig} {fx} {fy} {cx} {cy}\n")
    # write images.txt
    with open(os.path.join(colmap_path, "images.txt"), "w") as f:
        if len(focals) == 1:
            for i, pose in enumerate(cams2world):
                pose = np.linalg.inv(pose) # c2w -> w2c
                R = pose[:3, :3]
                t = pose[:3, 3]
                q = Rotation.from_matrix(R).as_quat() # x y z w
                q = np.array([q[3], q[0], q[1], q[2]]) # w x y z
                f.write(f"{i} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} 0 {names[i].split('/')[-1]}\n\n")
        else:
            for i, pose in enumerate(cams2world):
                pose = np.linalg.inv(pose) # c2w -> w2c
                R = pose[:3, :3]
                t = pose[:3, 3]
                q = Rotation.from_matrix(R).as_quat() # x y z w
                q = np.array([q[3], q[0], q[1], q[2]]) # w x y z
                f.write(f"{i} {q[0]} {q[1]} {q[2]} {q[3]} {t[0]} {t[1]} {t[2]} {i} {names[i].split('/')[-1]}\n\n")
    print("Colmap model saved at", colmap_path)


def get_formatted_traj(cams2world, gt_pose_path, outdir):
    # gt_pose_path = os.path.join(data_dir, "camPose.txt")
    gt_pose_formatted = os.path.join(outdir, "trajectory_gt.txt")
    c2w = False
    try:
        with open(gt_pose_path, "r") as f:
            lines = f.readlines()
            while lines[-1] == "\n":
                lines = lines[:-1]
            if lines[0].startswith('#') and 'World2Cam' in lines[0]: # it is actually c2w. annotation mistake...
                c2w = True
                lines = lines[1:]
            elif lines[0].startswith('#'):
                lines = lines[1:]
                
        with open(gt_pose_formatted, "w") as f:
            for line in lines:
                line = line.strip().split() # 4x4 mat, row major
                if not c2w:
                    pose_w2c = np.array(line[1:], dtype=float).reshape(4, 4)
                    pose = np.linalg.inv(pose_w2c) # w2c -> c2w
                    pose = pose[:3, :].flatten()
                    pose = " ".join(map(str, pose.tolist()))
                else:
                    pose = line[1:-4]
                    pose = " ".join(pose)
                f.write(f"{pose}\n")
        print("GT trajectory saved at", gt_pose_formatted)
    except:
        print("Ground truth pose file not found.. skipping.")
        gt_pose_formatted = None
    
    dust3r_pose = os.path.join(outdir, "trajectory_dust3r.txt")
    with open(dust3r_pose, "w") as f:
        for pose in cams2world:
            f.write(f"{pose[0,0]} {pose[0,1]} {pose[0,2]} {pose[0,3]} {pose[1,0]} {pose[1,1]} {pose[1,2]} {pose[1,3]} {pose[2,0]} {pose[2,1]} {pose[2,2]} {pose[2,3]}\n")
    print("DUSt3R trajectory saved at", dust3r_pose)
    return gt_pose_formatted, dust3r_pose


def project_points_vectorized(R, t, K, pts3d):
    pts_homogeneous = np.pad(pts3d, ((0, 0), (0, 1)), constant_values=1)
    extrinsic = np.hstack((R, t[:, None]))
    proj_mat = K @ extrinsic
    pts2d_homogeneous = proj_mat @ pts_homogeneous.T
    pts2d = pts2d_homogeneous[:2] / pts2d_homogeneous[2]
    return pts2d.T.round().astype(int)


def depth_from_pts3d(args):
    pts, pose, K, target_size = args
    R_c2w = pose[:3, :3]
    t_c2w = pose[:3, 3]
    t = -R_c2w.T @ t_c2w
    R = R_c2w.T
    h, w = pts.shape[:2]
    pts_reshaped = pts.reshape(-1, 3)
    projected_points = project_points_vectorized(R, t, K, pts_reshaped)
    depths = (R @ pts_reshaped.T + t[:, None])[2]
    depth_map = np.full(target_size, np.nan)
    valid_mask = ((projected_points[:, 0] >= 0) & 
                 (projected_points[:, 0] < target_size[1]) &
                 (projected_points[:, 1] >= 0) & 
                 (projected_points[:, 1] < target_size[0]))
    valid_points = projected_points[valid_mask]
    valid_depths = depths[valid_mask]
    depth_map[valid_points[:, 1], valid_points[:, 0]] = valid_depths
    return depth_map, projected_points


def projection(pts3ds, cams2world, tgt_sizes, tgt_intrinsics):
    args = [(pts3ds[i], cams2world[i], tgt_intrinsics[i], tgt_sizes[i]) 
            for i in range(len(pts3ds))]

    # with Pool(processes=num_processes) as pool:
    #     # project_res = pool.map(depth_from_pts3d, args)
    #     project_res = list(tqdm(pool.imap(depth_from_pts3d, args, chunksize=5), total=len(args)))
    # depth_maps, projected_coords = zip(*project_res)
    depth_maps = []
    projected_coords = []
    for arg in tqdm(args):
        depth_map, projected_coord = depth_from_pts3d(arg)
        depth_maps.append(depth_map)
        projected_coords.append(projected_coord)

    depths = np.array(depth_maps)
    valid_masks = ~np.isnan(depths)
    projected_coords = np.array(projected_coords)
    return depths, valid_masks, projected_coords


EPS_SINGLE = 2**(-23)

def norm(x):
    n = np.sqrt((x**2).sum(0))
    if n.size == 1:
        n = n.flatten()[0]
    return n

def normalize(x):
    n = norm(x) + EPS_SINGLE
    return x / n

# depth: (h, w), ray: (3, h, w). if input depth is inverse depth, normal direction is outwards.
def normal_from_depth_image(depth: np.ndarray, ray: np.ndarray):
    def compute_normal(p0, p1, p2):
        u, v = p2 - p0, p1 - p0  # u: p0->p2, v: p0->p1
        n = normalize(np.cross(u, v, axis=0))
        return n
    h, w = depth.shape[0], depth.shape[1]
    pt = depth.reshape((1, h, w)) * ray
    pt_left = np.roll(pt, 1, axis=2)
    pt_right = np.roll(pt, -1, axis=2)
    pt_up = np.roll(pt, 1, axis=1)
    pt_down = np.roll(pt, -1, axis=1)

    hmaxs = (1.0 / EPS_SINGLE) * np.ones((1, w))
    d_left = np.roll(depth, 1, axis=1)
    d_right = np.roll(depth, -1, axis=1)

    diff_left = np.abs(depth - d_left)
    diff_right = np.abs(depth - d_right)
    ud_diff = np.abs(depth[:-1, :] - depth[1:, :])
    diff_up = np.concatenate((hmaxs, ud_diff), axis=0)
    diff_down = np.concatenate((ud_diff, hmaxs), axis=0)

    is_left = diff_left < diff_right
    is_right = np.logical_not(is_left)
    if_up = diff_up < diff_down
    is_down = np.logical_not(if_up)

    normal = np.zeros_like(pt)
    lu = np.logical_and(is_left, if_up)
    ru = np.logical_and(is_right, if_up)
    ld = np.logical_and(is_left, is_down)
    rd = np.logical_and(is_right, is_down)

    normal[:, lu] = compute_normal(pt[:, lu], pt_up[:, lu], pt_left[:, lu])
    normal[:, ru] = compute_normal(pt[:, ru], pt_right[:, ru], pt_up[:, ru])
    normal[:, rd] = compute_normal(pt[:, rd], pt_down[:, rd], pt_right[:, rd])
    normal[:, ld] = compute_normal(pt[:, ld], pt_left[:, ld], pt_down[:, ld])
    return -1 * np.transpose(normal, (1, 2, 0)) # (h, w, 3)


def rays_from_intrinsic(h, w, intrinsic):
    # w, h, f, cx, cy, k = intrinsic
    f = intrinsic[0, 0]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))

    xs = (xs - cx) / f
    ys = (ys - cy) / f
    zs = np.ones_like(xs)

    ray = np.stack((xs, ys, zs), axis=0)
    return np.ascontiguousarray(ray)  # (3, h, w)


def make_geom_data(pts3ds, dust3r_depths, cams2world, intrinsics, true_sizes, tgt_sizes, tgt_intrinsics):
    # get depthmaps
    # num_proc = os.cpu_count()
    depths, valid_masks, projected_coords = projection(pts3ds, cams2world, tgt_sizes, tgt_intrinsics)
    # get normals
    rays = [rays_from_intrinsic(sz[0], sz[1], intr) for sz, intr in zip(true_sizes, intrinsics)]
    normals_dust3r = [normal_from_depth_image(depth, ray) for depth, ray in zip(dust3r_depths, rays)]
    normals_resized = []
    for i, normal in tqdm(enumerate(normals_dust3r)):
        h, w = normal.shape[:2]
        normal_size = (tgt_sizes[i][0], tgt_sizes[i][1], 3)
        normal_resized = np.full(normal_size, np.nan)
        proj_coords = np.array(projected_coords[i]).reshape(h, w, 2)
        src_indices = np.indices((h, w))
        src_v, src_u = src_indices[0].flatten(), src_indices[1].flatten()
        tgt_u = proj_coords[:, :, 0].flatten()  # w coordinates
        tgt_v = proj_coords[:, :, 1].flatten()  # h coordinates
        normal_resized[tgt_v, tgt_u] = normal[src_v, src_u]
        normals_resized.append(normal_resized)
    return depths, np.array(normals_resized), np.array(normals_dust3r), valid_masks


# def make_depth_data(pts3ds, cams2world, tgt_sizes, tgt_intrinsics):
#     # get depthmaps
#     # num_proc = os.cpu_count()
#     depths, valid_masks, _ = projection(pts3ds, cams2world, tgt_sizes, tgt_intrinsics)
#     return depths, valid_masks


if __name__ == '__main__':
    curr_dir = os.path.dirname(os.path.realpath(__file__))
    weights_path = os.path.join(curr_dir, "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_path", type=str, default=weights_path)
    # parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--image_dir", type=str, default="images")
    parser.add_argument("--image_size", type=int, default=512)
    # parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--outdir", type=str, default="output")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--optim_level", type=str, default="coarse", choices=["coarse", "refine", "refine+depth"]) 
    parser.add_argument("--lr1", type=float, default=0.07)      # "Coarse LR", value=0.07, minimum=0.01, maximum=0.2, step=0.01
    parser.add_argument("--lr2", type=float, default=0.014)      # "Fine LR", value=0.014, minimum=0.005, maximum=0.05, step=0.001
    parser.add_argument("--niter1", type=int, default=500)      # "For coarse alignment!", minimum=0, maximum=10_000
    parser.add_argument("--niter2", type=int, default=300)      # "For refinement!", minimum=0, maximum=10_000
    parser.add_argument("--scenegraph_type", type=str, default="complete", choices=["complete", "swin", "logwin", "oneref", "retrieval"])
    parser.add_argument("--winsize", type=int, default=3)
    parser.add_argument("--win_cyclic", type=bool, default=False) # "Cyclic sequence"
    parser.add_argument("--refid", type=int, default=0)
    # parser.add_argument("--prefilter", type=str, default=None)
    parser.add_argument("--min_conf_thr", type=float, default=1.5) # default=1.5, minimum=0.0, maximum=10
    parser.add_argument("--matching_conf_thr", type=float, default=5.0) # minimum=0., maximum=30
    # parser.add_argument("--as_pcd", type=bool, default=True)
    # parser.add_argument("--mask_sky", type=bool, default=False)
    parser.add_argument("--clean_depth", type=bool, default=True)
    parser.add_argument("--tsdf_thresh", type=float, default=0.0)  # minimum=0., maximum=1. cuda OOM if non-zero..
    parser.add_argument("--downsample_factor", type=float, default=0)
    parser.add_argument("--shared_intrinsics", type=bool, default=True)
    parser.add_argument("--save", type=bool, default=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    # data_dir = "/media/keunmo/hdd2/dataset/mrlab_prof_room"
    # args.image_dir = os.path.join(data_dir, "img_intv_ncp")
    # data_dir = "/home/keunmo/workspace/mast3r/dataset2/replica_capture/room_0_circle_outwards"
    data_dir = "/media/keunmo/HDD1/dataset/superswift"
    experiment_name = "samp10_mast3r_retrieval3"
    # data_dir = "/home/keunmo/workspace/mast3r/dataset2/scanCapture/ITBT818/ipad_fr3/sessions"
    # data_dir = "/home/keunmo/workspace/mast3r/dataset2/mrlab_prof_room"
    # data_dir = "/media/keunmo/hdd2/dataset/kitti_odometry/kitti_colmap/seq06_315_373_logwin5"
    # data_dir = "/media/keunmo/hdd2/dataset/replica_capture/room_0_circle_outwards2"
    # args.image_dir = os.path.join(data_dir, "images_intv30")
    args.image_dir = os.path.join(data_dir, "frames_samp10")
    # args.image_dir = os.path.join(data_dir, "ipad_fr3_000/raw_data/images")
    # args.image_dir = "/media/keunmo/hdd2/dataset/kitti_odometry/data_odometry_color/dataset/sequences/06/image_2_315_373"
    # args.image_dir = "/home/keunmo/workspace/depth_to_3d/dataset/mrlab_prof_room/img_intv_ncp"
    # args.image_dir = "/media/keunmo/hdd2/dataset/mrlab_prof_room/images_intv30"
    args.outdir = os.path.join(data_dir, experiment_name)
    # args.outdir = "/media/keunmo/hdd2/dataset/kitti_odometry/kitti_colmap/seq10_intv3_mast3r_logwin/mast3r_refine_logwin4"
    args.optim_level = "refine"  # "coarse"
    # args.min_conf_thr = 1.0
    args.scenegraph_type = "retrieval"
    # args.matching_conf_thr = 3.0

    args.winsize = 3 # ignored if scenegraph_type is complete
    # num_images = len(os.listdir(args.image_dir))
    # args.winsize = max(3, round(num_images/10))

    args.downsample_factor = 0.003
    args.win_cyclic = False
    args.save = True
    # args.resume = True
    colmap_path = os.path.join(args.outdir, os.pardir, f"sparse/{experiment_name}")
    # colmap_path = os.path.join(args.outdir, "sparse/mast3r")

    if not os.path.exists(args.image_dir):
        raise FileNotFoundError(f"Image directory {args.image_dir} not found")
    if not os.path.exists(args.outdir):
        os.makedirs(args.outdir)
    if not os.path.exists(colmap_path):
        os.makedirs(colmap_path)
    if not args.resume:
        args_txt = os.path.join(args.outdir, "args.txt")
        with open(args_txt, "w") as f:
            for arg in vars(args):
                f.write(f"{arg}: {getattr(args, arg)}\n")
        os.system(f"cp {args.outdir}/args.txt {colmap_path}/args.txt")

        start = time.time()
        
        model = AsymmetricMASt3R.from_pretrained(weights_path).to(args.device)
        out = run_mast3r(args.outdir, model, args.device, args.image_dir, args.image_size, args.optim_level, args.lr1, args.niter1, args.lr2, args.niter2,
                        args.min_conf_thr, args.matching_conf_thr, args.clean_depth, args.scenegraph_type, args.winsize, args.win_cyclic, args.refid, args.tsdf_thresh, args.shared_intrinsics, args.save)

        running_time = str(datetime.timedelta(seconds=time.time() - start))
        print(f"Running time: {running_time}")
        with open(args_txt, "a") as f:
            f.write(f"Running time: {running_time}\n")

        img_meta, rgbimgs, depths, confs, focals, cams2world, pts3d, masks, intrinsics = out
    
    else:
        print("Resuming previous run")
        # filelist = os.listdir(args.image_dir)
        # for i in range(len(filelist)):
        #     filelist[i] = os.path.join(args.image_dir, filelist[i])
        # imgs = load_images(filelist, size=args.image_size)

        rgbimgs = np.load(os.path.join(args.outdir, "rgbimgs.npy"))
        depths = np.load(os.path.join(args.outdir, "depths.npy"))
        confs = np.load(os.path.join(args.outdir, "confs.npy"))
        focals = np.load(os.path.join(args.outdir, "focals.npy"))
        cams2world = np.load(os.path.join(args.outdir, "cams2world.npy"))
        pts3d = np.load(os.path.join(args.outdir, "pts3d.npy"))
        masks = np.load(os.path.join(args.outdir, "masks.npy"))
        intrinsics = np.load(os.path.join(args.outdir, "intrinsics.npy"))
        with open(os.path.join(args.outdir, "img_meta.pkl"), "rb") as f:
            img_meta = pickle.load(f)
        
    ref_traj = None
    if "replica" in args.outdir:
        gt_pose_path = os.path.join(data_dir, "camPose.txt")
    else:
        gt_pose_path = None
    ref_traj, est_traj = get_formatted_traj(cams2world, gt_pose_path, args.outdir)
    
    # this is for 3dgs. 3dgs max image size is 1600.
    tgt_sizes = img_meta['orig_sizes']
    for i, tgt_size in enumerate(tgt_sizes):
        if max(tgt_size) > 1600:
            if tgt_size[0] > tgt_size[1]:
                tgt_sizes[i] = (1600, int(tgt_size[1] * 1600 / tgt_size[0]))
            else:
                tgt_sizes[i] = (int(tgt_size[0] * 1600 / tgt_size[1]), 1600)
    
    tgt_intrinsics = []
    for i, K in enumerate(intrinsics):
        h_orig, w_orig = tgt_sizes[i]
        h, w = img_meta['true_sizes'][i]
        scale_x = w_orig / w
        scale_y = h_orig / h
        fx = K[0,0] * scale_x
        fy = K[1,1] * scale_y
        cx = K[0,2] * scale_x
        cy = K[1,2] * scale_y
        K_new = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        tgt_intrinsics.append(K_new)
    
    # colmap_path = os.path.join(args.outdir, os.pardir, "sparse/mast3r")
    img_meta_new = {'names': img_meta['names'], 'true_sizes': img_meta['true_sizes'], 'orig_sizes': tgt_sizes}
    get_colmap_model(pts3d, masks, rgbimgs, img_meta_new, focals, cams2world, colmap_path, args.downsample_factor)

    depths_resized, normals_resized, normals, val_masks = make_geom_data(pts3d, depths, cams2world, intrinsics, img_meta['true_sizes'], tgt_sizes, tgt_intrinsics)
    # save as npy
    depth_resized_dir = os.path.join(args.outdir, "depths_resized")
    normal_resized_dir = os.path.join(args.outdir, "normals_resized")
    val_masks_dir = os.path.join(args.outdir, "val_masks")
    if not os.path.exists(depth_resized_dir):
        os.makedirs(depth_resized_dir)
    if not os.path.exists(normal_resized_dir):
        os.makedirs(normal_resized_dir)
    if not os.path.exists(val_masks_dir):
        os.makedirs(val_masks_dir)
    for i in range(len(rgbimgs)):
        name = img_meta['names'][i].split('/')[-1]
        ext = name.split('.')[-1]
        depth_name = name.replace("frame", "depth").replace(ext, "npy")
        normal_name = name.replace("frame", "normal").replace(ext, "npy")
        mask_name = name.replace("frame", "valmsk").replace(ext, "npy")
        np.save(os.path.join(depth_resized_dir, depth_name), depths_resized[i])
        np.save(os.path.join(normal_resized_dir, normal_name), normals_resized[i])
        np.save(os.path.join(val_masks_dir, mask_name), val_masks[i])

    # rays = [rays_from_intrinsic(sz[0], sz[1], intr) for sz, intr in zip(img_meta['true_sizes'], intrinsics)]
    # normals = [normal_from_depth_image(depth, ray) for depth, ray in zip(depths, rays)]

    depth_true_size_dir = os.path.join(args.outdir, "depths")
    normals_dir = os.path.join(args.outdir, "normals")
    mask_true_size_dir = os.path.join(args.outdir, "val_masks_trsz")
    if not os.path.exists(depth_true_size_dir):
        os.makedirs(depth_true_size_dir)
    if not os.path.exists(normals_dir):
        os.makedirs(normals_dir)
    if not os.path.exists(mask_true_size_dir):
        os.makedirs(mask_true_size_dir)
    for i in range(len(rgbimgs)):
        name = img_meta['names'][i].split('/')[-1]
        ext = name.split('.')[-1]
        depth_name = name.replace("frame", "depth").replace(ext, "npy")
        normal_name = name.replace("frame", "normal").replace(ext, "npy")
        mask_name = name.replace("frame", "valmsk").replace(ext, "npy")
        np.save(os.path.join(depth_true_size_dir, depth_name), depths[i])
        np.save(os.path.join(normals_dir, normal_name), normals[i])
        np.save(os.path.join(mask_true_size_dir, mask_name), masks[i])
    
    print("Depth and normal maps saved at", depth_true_size_dir, normals_dir)
    # TODO: to reduce memory usage, save at each iter in make_geom_data

    if not ref_traj is None:
        eval_pose.main(ref_traj, est_traj, args.outdir)