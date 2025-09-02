#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from errno import EEXIST
from os import makedirs, path
import os

def mkdir_p(folder_path):
    # Creates a directory. equivalent to using mkdir -p on the command line
    try:
        makedirs(folder_path)
    except OSError as exc: # Python >2.5
        if exc.errno == EEXIST and path.isdir(folder_path):
            pass
        else:
            raise

def searchForMaxIteration(folder):
    saved_iters = [int(fname.split("_")[-1]) for fname in os.listdir(folder)]
    return max(saved_iters)

def find_sparse_path(base_path, relative_path):
    """Try sparse/0/ first, fallback to sparse/ if not found."""
    path0 = os.path.join(base_path, "sparse/0")
    path1 = os.path.join(base_path, "sparse")
    if os.path.exists(path0):
        return os.path.join(path0, relative_path)
    elif os.path.exists(path1):
        return os.path.join(path1, relative_path)
    else:
        return os.path.join(path0, relative_path)  # default to sparse/0/ for error messages
