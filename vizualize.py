# """
# Developer: keunmo@seerslab.com
# Date: 2025.03.21
# DO NOT USE THIS CODE IN PRODUCTION. DEVELOPMENT & DEMONSRTATION PURPOSE ONLY.
# LISENSE ISSUE NOT RESOLVED.
# """
import argparse
import os
import numpy as np

import mast3r.utils.path_to_dust3r  # noqa
from dust3r.viz import show_raw_pointcloud_with_cams

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--point_size", type=float, default=2.0)
    parser.add_argument("--cam_size", type=float, default=0.2)
    args = parser.parse_args()

    rgbimgs = np.load(os.path.join(args.data_dir, "rgbimgs.npy"))
    focals = np.load(os.path.join(args.data_dir, "focals.npy"))
    cams2world = np.load(os.path.join(args.data_dir, "cams2world.npy"))
    pts3d = np.load(os.path.join(args.data_dir, "pts3d.npy"))
    masks = np.load(os.path.join(args.data_dir, "masks.npy"))

    show_raw_pointcloud_with_cams(rgbimgs, pts3d, masks, focals, cams2world, point_size=args.point_size, cam_size=args.cam_size)