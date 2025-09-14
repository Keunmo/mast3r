# """
# Developer: keunmo@seerslab.com
# Date: 2025.03.21
# DO NOT USE THIS CODE IN PRODUCTION. RESEARCH & DEMONSRTATION PURPOSE ONLY.
# LISENSE ISSUE NOT RESOLVED.
# """
import argparse
import math
import os
import numpy as np
import copy
import pickle
import tempfile
import shutil
import open3d as o3d
from pathlib import Path

from mast3r.model import AsymmetricMASt3R
from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
from mast3r.cloud_opt.tsdf_optimizer import TSDFPostProcess

import mast3r.utils.path_to_dust3r  # noqa
from dust3r.image_pairs import make_pairs, make_pairs_retrieval
from dust3r.utils.image import load_images
from dust3r.utils.device import to_numpy



# import sys
# sys.path.append("/home/keunmo/workspace/Hierarchical-Localization")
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


def run_mast3r(outdir, model, device, image_dir, image_size, sample_interval, optim_level, lr1, niter1, lr2, niter2, 
                min_conf_thr, matching_conf_thr, clean_depth, scenegraph_type, 
                winsize, win_cyclic, refid, TSDF_thresh, shared_intrinsics, save=True, **kw):
    # load images
    filelist = sorted(os.listdir(image_dir))
    for i in range(len(filelist)):
        filelist[i] = os.path.join(image_dir, filelist[i])
    # imgs, _, filelist = load_images(filelist, size=image_size, square_ok=True, interval=sample_interval)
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


def reconstruction(image_dir, outdir, sample_interval=30, downsample_factor=0.003, nb_neighbors=20, std_ratio=2.0, 
                   image_size=512, weights_path=None, device="cuda", optim_level="refine", lr1=0.07, lr2=0.014,
                   niter1=500, niter2=300, scenegraph_type="retrieval", winsize=4, win_cyclic=False, refid=0, 
                   min_conf_thr=1.5, matching_conf_thr=5.0, clean_depth=True, tsdf_thresh=0.0, 
                   shared_intrinsics=True):
    if weights_path is None:
        curr_dir = os.path.dirname(os.path.realpath(__file__))
        weights_path = os.path.join(curr_dir, "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    model = AsymmetricMASt3R.from_pretrained(weights_path).to(device)
    out = run_mast3r(outdir, model, device, image_dir, image_size, sample_interval, optim_level, lr1, niter1, 
                     lr2, niter2, min_conf_thr, matching_conf_thr, clean_depth, scenegraph_type, winsize, win_cyclic, 
                     refid, tsdf_thresh, shared_intrinsics, save=False)
    img_meta, rgbimgs, depths, confs, focals, cams2world, pts3d, masks, intrinsics = out
    pts = np.concatenate([p[m] for p, m in zip(pts3d, masks)])
    col = np.concatenate([p[m] for p, m in zip(rgbimgs, masks)])
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(col)
    pcd_down = pcd.voxel_down_sample(voxel_size=downsample_factor)
    # print num points
    print("Number of points:", len(pcd_down.points))
    _, ind = pcd_down.remove_statistical_outlier(nb_neighbors, std_ratio)
    pcd_down = pcd_down.select_by_index(ind)
    print("Number of points after outlier removal:", len(pcd_down.points))
    o3d.io.write_point_cloud(os.path.join(outdir, "points3D.ply"), pcd_down)
    print("Point cloud saved at", os.path.join(outdir, "points3D.ply"))
    
    return os.path.join(outdir, "points3D.ply")


if __name__ == "__main__":
    # image_dir = "/home/keunmo/workspace/garage/temp_data"
    # outdir = "/home/keunmo/workspace/garage/recon_out6"
    # reconstruction(image_dir, outdir, sample_interval=20)
    curr_dir = os.path.dirname(os.path.realpath(__file__))
    weights_path = os.path.join(curr_dir, "checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--sample_interval", type=int, default=30)
    parser.add_argument("--downsample_factor", type=float, default=0.003)
    parser.add_argument("--nb_neighbors", type=int, default=20)
    parser.add_argument("--std_ratio", type=float, default=2.0)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--weights_path", type=str, default=weights_path)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--optim_level", type=str, default="refine")
    parser.add_argument("--lr1", type=float, default=0.07)
    parser.add_argument("--lr2", type=float, default=0.014)
    parser.add_argument("--niter1", type=int, default=500)
    parser.add_argument("--niter2", type=int, default=300)
    parser.add_argument("--scenegraph_type", type=str, default="retrieval")
    parser.add_argument("--winsize", type=int, default=4)
    parser.add_argument("--win_cyclic", type=bool, default=False)
    parser.add_argument("--refid", type=int, default=0)
    parser.add_argument("--min_conf_thr", type=float, default=1.5)
    parser.add_argument("--matching_conf_thr", type=float, default=5.0)
    parser.add_argument("--clean_depth", type=bool, default=True)
    parser.add_argument("--tsdf_thresh", type=float, default=0.0)
    parser.add_argument("--shared_intrinsics", type=bool, default=True)
    args = parser.parse_args()
    reconstruction(args.image_dir, args.outdir, args.sample_interval, args.downsample_factor, args.nb_neighbors, 
                   args.std_ratio, args.image_size, args.weights_path, args.device, args.optim_level, args.lr1, 
                   args.lr2, args.niter1, args.niter2, args.scenegraph_type, args.winsize, args.win_cyclic, args.refid, 
                   args.min_conf_thr, args.matching_conf_thr, args.clean_depth, args.tsdf_thresh, args.shared_intrinsics)
