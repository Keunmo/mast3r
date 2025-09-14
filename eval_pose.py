import copy
import logging
import sys
import os
import pprint
import json
from evo.core import metrics
from evo.core.units import Unit
import evo.core.lie_algebra as lie
from evo.core import trajectory
from evo.tools import plot, file_interface, log
from evo.core.trajectory import PosePath3D

from scipy.spatial.transform import Rotation

import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger("evo")
log.configure_logging(verbose=True)


def manual_scale_alignment(traj_ref, traj_est, traj_est_init):
    x_min_ref = np.inf
    x_max_ref = -np.inf
    y_min_ref = np.inf
    y_max_ref = -np.inf
    for pose in traj_ref.poses_se3:
        trs = pose[0:3, 3]
        x_min_ref = min(x_min_ref, trs[0])
        x_max_ref = max(x_max_ref, trs[0])
        y_min_ref = min(y_min_ref, trs[1])
        y_max_ref = max(y_max_ref, trs[1])
    # print(x_min_ref, x_max_ref, y_min_ref, y_max_ref)
    x_range_ref = abs(x_max_ref - x_min_ref)
    y_range_ref = abs(y_max_ref - y_min_ref)
    # print(x_range_ref, y_range_ref)

    if x_range_ref == 0 and y_range_ref == 0:
        scale = 1.0
    else:
        x_min_est = np.inf
        x_max_est = -np.inf
        y_min_est = np.inf
        y_max_est = -np.inf
        for pose in traj_est.poses_se3:
            trs = pose[0:3, 3]
            x_min_est = min(x_min_est, trs[0])
            x_max_est = max(x_max_est, trs[0])
            y_min_est = min(y_min_est, trs[1])
            y_max_est = max(y_max_est, trs[1])
        # print(x_min_est, x_max_est, y_min_est, y_max_est)
        x_range_est = abs(x_max_est - x_min_est)
        y_range_est = abs(y_max_est - y_min_est)
        # print(x_range_est, y_range_est)
        if x_range_est == 0 and y_range_est == 0:
            scale = 1.0
        else:
            x_scale = x_range_ref / x_range_est
            y_scale = y_range_ref / y_range_est
            # print(x_scale, y_scale)
            scale = (x_scale + y_scale) / 2
            # scale = min(x_scale, y_scale)
        if scale != 1.0:
            orig = traj_est_init.poses_se3[0]
            traj_est_init.transform(np.linalg.inv(orig))
            traj_est_init.scale(scale)
            traj_est_init.transform(orig)
    return np.eye(3), np.zeros(3), scale, traj_est_init


# traj_gt: trajectory.PosePath3D, traj_dust3r: trajectory.PosePath3D
# def gt_to_dust3r_align(traj_gt, traj_dust3r):
#     traj_gt2dust3r = copy.deepcopy(traj_gt)
#     init_tf = traj_gt2dust3r.align_origin(traj_dust3r)
#     umeyama = True
#     try:
#         r, t, s = traj_gt2dust3r.align(traj_dust3r, correct_scale=True)
#     except:
#         r, t, s, traj_gt2dust2r = manual_scale_alignment(traj_dust3r, traj_gt, traj_gt2dust3r)
#         umeyama = False
#     return init_tf, r, t, s, traj_gt2dust3r, umeyama


# def dust3r_to_gt_align(traj_gt, traj_dust3r):
#     traj_dust3r_to_gt = copy.deepcopy(traj_dust3r)
#     init_tf = traj_dust3r_to_gt.align_origin(traj_gt)
#     umeyama = True
#     try:
#         r, t, s = traj_dust3r_to_gt.align(traj_gt, correct_scale=True)
#     except:
#         r, t, s, traj_dust3r_to_gt = manual_scale_alignment(traj_gt, traj_dust3r, traj_dust3r_to_gt)
#         umeyama = False
#     return init_tf, r, t, s, traj_dust3r_to_gt, umeyama


def est_to_ref_align(traj_est, traj_ref):
    traj_est_to_gt = copy.deepcopy(traj_est)
    init_tf = traj_est_to_gt.align_origin(traj_ref)
    umeyama = True
    try:
        r, t, s = traj_est_to_gt.align(traj_ref, correct_scale=True)
    except:
        r, t, s, traj_est_to_gt = manual_scale_alignment(traj_ref, traj_est, traj_est_to_gt)
        umeyama = False
    return init_tf, r, t, s, traj_est_to_gt, umeyama


# pose transformer to transform GT test pose to dust3r frame's pose. pose: 4x4 np array. one cam pose.
def tranform_pose(pose, initial_tf, umeyama_r, umeyama_t, umeyama_s):
    traj = trajectory.PosePath3D(poses_se3=[pose])
    traj.transform(initial_tf)
    traj.scale(umeyama_s)
    traj.transform(lie.se3(umeyama_r, umeyama_t))
    return traj.poses_se3[0]


def draw_traj(traj_ref, traj_est, outdir, show=False):
    fig = plt.figure(figsize=(8, 8))
    plot_mode = plot.PlotMode.xy
    ax = plot.prepare_axis(fig, plot_mode)
    plot.traj(ax, plot_mode, traj_ref, '--', 'gray')
    plot.traj(ax, plot_mode, traj_est, '-', 'blue')
    fig.axes.append(ax)
    plt.title('Reference and estimated trajectory')
    plt.savefig(os.path.join(outdir, 'traj.png'))
    if show:
        plt.show()


def calc_ape(traj_ref, traj_est, outdir): # ref, est(aligned)
    pose_relation = metrics.PoseRelation.translation_part
    data = (traj_ref, traj_est)
    ape_metric = metrics.APE(pose_relation)
    ape_metric.process_data(data)
    ape_stats = ape_metric.get_all_statistics()
    pprint.pprint(ape_stats)
    with open(os.path.join(outdir, 'ape.json'), 'w') as f:
        json.dump(ape_stats, f, indent=4)


def calc_rpe(traj_ref, traj_est, outdir): # ref, est(not aligned)
    pose_relation_r = metrics.PoseRelation.rotation_angle_deg
    pose_relation_t = metrics.PoseRelation.translation_part
    delta = 1
    delta_unit = Unit.frames
    all_pairs = True
    data = (traj_ref, traj_est)

    rpe_metric_r = metrics.RPE(pose_relation_r, delta, delta_unit, all_pairs)
    rpe_metric_r.process_data(data)
    rpe_stats_r = rpe_metric_r.get_all_statistics()
    pprint.pprint(rpe_stats_r)

    rpe_metric_t = metrics.RPE(pose_relation_t, delta, delta_unit, all_pairs)
    rpe_metric_t.process_data(data)
    rpe_stats_t = rpe_metric_t.get_all_statistics()
    pprint.pprint(rpe_stats_t)
  
    with open(os.path.join(outdir, 'rpe.json'), 'w') as f:
        json.dump({"rpe_rotation":rpe_stats_r, "rpe_translation":rpe_stats_t}, f, indent=4)


def colmap_to_evo_poses(colmap_traj_path):
    poses = []
    order = []
    with open(colmap_traj_path, 'r') as fc:
        lines = fc.readlines()
        for line in lines:
            if line.startswith('#'):
                continue
            line = line.strip().split()
            if len(line) != 10:
                continue
            idx, cam, name = line[0], line[-2], line[-1]
            order.append((idx, cam, name))
            r = Rotation.from_quat([float(x) for x in (line[2:5]+[line[1]])])
            t = np.array([float(x) for x in line[5:8]])
            pose = np.eye(4)
            pose[:3, :3] = r.as_matrix()
            pose[:3, 3] = t
            pose = np.linalg.inv(pose)
            poses.append(pose)
    # sort pose and order by name
    poses = [pose for _, pose in sorted(zip([x[-1] for x in order], poses))]
    order = sorted(order, key=lambda x: x[-1])
    return PosePath3D(poses_se3=poses), order


def gaussian_json_to_evo_poses(gaussian_cam_json_path):
    poses = []
    with open(gaussian_cam_json_path, "r") as cam_json:
        cam_json = json.load(cam_json)
    for cam_dict in cam_json:
        # id = cam_dict['id']
        img_name = cam_dict['img_name']
        # width = cam_dict['width']
        # height = cam_dict['height']
        C2W = np.eye(4, dtype=np.float64)
        C2W[:3, :3] = np.array(cam_dict['rotation'], dtype=np.float64)
        C2W[:3, 3] = np.array(cam_dict['position'], dtype=np.float64)
        poses.append((C2W, img_name))
        # poses.append(C2W)
    poses = sorted(poses, key=lambda x: x[1])
    return PosePath3D(poses_se3=[x[0] for x in poses])
    # return PosePath3D(poses_se3=poses)


def main(ref_pose_path, est_pose_path, outdir):
    # ref_traj = file_interface.read_kitti_poses_file(ref_pose_path)
    # est_traj = file_interface.read_kitti_poses_file(est_pose_path)
    # ref_traj = file_interface.read_tum_trajectory_file(ref_pose_path)
    # est_traj = file_interface.read_tum_trajectory_file(est_pose_path)
    ref_traj, _ = colmap_to_evo_poses(ref_pose_path)
    est_traj, _ = colmap_to_evo_poses(est_pose_path)
    init_tf, r, t, s, est_traj_aligned, umeyama = est_to_ref_align(est_traj, ref_traj)
    if umeyama:
        print("Using Umeyama alignment.")
        # calc_ape(ref_traj, est_traj_aligned, outdir)
        calc_rpe(ref_traj, est_traj, outdir)
        draw_traj(ref_traj, est_traj_aligned, outdir, show=True)
    else:
        calc_rpe(ref_traj, est_traj, outdir)
        draw_traj(ref_traj, est_traj_aligned, outdir, show=True)

def eval_with_json(ref_pose_path, est_pose_path, outdir):
    # ref_traj = file_interface.read_kitti_poses_file(ref_pose_path)
    # est_traj = file_interface.read_kitti_poses_file(est_pose_path)
    # ref_traj = file_interface.read_tum_trajectory_file(ref_pose_path)
    # est_traj = file_interface.read_tum_trajectory_file(est_pose_path)
    ref_traj, _ = colmap_to_evo_poses(ref_pose_path)
    est_traj = gaussian_json_to_evo_poses(est_pose_path)
    init_tf, r, t, s, est_traj_aligned, umeyama = est_to_ref_align(est_traj, ref_traj)
    if umeyama:
        print("Using Umeyama alignment.")
        # calc_ape(ref_traj, est_traj_aligned, outdir)
        calc_rpe(ref_traj, est_traj, outdir)
        draw_traj(ref_traj, est_traj_aligned, outdir, show=True)
    else:
        print("Using manual alignment.")
        calc_rpe(ref_traj, est_traj, outdir)
        draw_traj(ref_traj, est_traj_aligned, outdir, show=True)
        print("Please check the alignment result. Maybe failed to align the trajectory.")


if __name__ == '__main__':
    ref_pose_path = sys.argv[1]
    est_pose_path = sys.argv[2]
    outdir = sys.argv[3]
    main(ref_pose_path, est_pose_path, outdir)
    # eval_with_json(ref_pose_path, est_pose_path, outdir)