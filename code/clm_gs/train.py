#
# Copyright (C) 2023, Inria GRAPHDECO research group
# Copyright (C) 2025, New York University
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE file.
#
# Original 3D Gaussian Splatting code from:
# https://github.com/graphdeco-inria/gaussian-splatting
#
# CLM-GS modifications by NYU Systems Group
# https://github.com/nyu-systems/CLM-GS
#

import os
import sys
import json
import gc
import psutil
import time
import importlib
import numpy as np
import random
from typing import Dict, List, Optional, Tuple

# import faulthandler

# faulthandler_log = open("fault.log", "w")
# faulthandler.enable(file=faulthandler_log, all_threads=True)

import torch
import torch.multiprocessing
from torch.cuda import nvtx
from torch.utils.data import DataLoader
from tqdm import tqdm
import torchvision
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from argparse import ArgumentParser, RawDescriptionHelpFormatter
from arguments import (
    AuxiliaryParams,
    ModelParams,
    PipelineParams,
    OptimizationParams,
    BenchmarkParams,
    DebugParams,
    print_all_args,
    init_args,
)

from scene import Scene, OffloadSceneDataset
from strategies.naive_offload import (
    GaussianModelNaiveOffload,
    naive_offload_train_one_batch,
    naive_offload_eval_one_cam,
)
from strategies.clm_offload import (
    GaussianModelCLMOffload,
    clm_offload_train_one_batch,
    clm_offload_eval_one_cam,
)
from strategies.no_offload import (
    GaussianModelNoOffload,
    baseline_accumGrads_impl,
    baseline_accumGrads_micro_step,
)

from utils.general_utils import safe_state, prepare_output_and_logger
import utils.general_utils as utils
from utils.timer import Timer, End2endTimer
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.graphics_utils import getWorld2View2, fov2focal

from densification import gsplat_densification

torch.set_flush_denormal(True)


DATASET_ROOT = os.environ.get("DATA_ROOT", "/path/to/3DGS")

def build_lpips():
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=False).to("cuda")
    lpips.eval()
    for param in lpips.parameters():
        param.requires_grad_(False)
    return lpips


def make_train_preset(
    source_path: str,
    model_path: str,
    position_lr_init: float,
    position_lr_final: float,
    scaling_lr: float,
    *,
    bsz: int = 8,
    resolution: float = -1.0,
    images: str = "images",
    llffhold: Optional[int] = None,
    test_after: Optional[int] = None,
    dense_ply_file: str = "",
) -> Dict[str, object]:
    preset = {
        "source_path": source_path,
        "model_path": model_path,
        "bsz": bsz,
        "eval": True,
        "clm_offload": True,
        "naive_offload": False,
        "no_offload": False,
        "position_lr_init": position_lr_init,
        "position_lr_final": position_lr_final,
        "scaling_lr": scaling_lr,
    }
    if resolution != -1:
        preset["resolution"] = resolution
    if images != "images":
        preset["images"] = images
    if llffhold is not None:
        preset["llffhold"] = llffhold
    if test_after is not None:
        preset["test_after"] = test_after
    if dense_ply_file:
        preset["dense_ply_file"] = dense_ply_file
    return preset


TRAIN_PRESETS = {
    "sztu": make_train_preset(
        f"{DATASET_ROOT}/GauU_Scene/SZTU",
        "./results/sztu",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=3.4175,
        llffhold=10,
    ),
    "sziit": make_train_preset(
        f"{DATASET_ROOT}/GauU_Scene/SZIIT",
        "./results/sziit",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=3.4175,
        llffhold=10,
    ),
    "lfls": make_train_preset(
        f"{DATASET_ROOT}/GauU_Scene/LFLS",
        "./results/lfls",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=3.4175,
        llffhold=10,
    ),
    "rubble": make_train_preset(
        f"{DATASET_ROOT}/mill19/rubble-pixsfm",
        "./results/rubble",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=4,
        llffhold=83,
    ),
    "building": make_train_preset(
        f"{DATASET_ROOT}/mill19/building-pixsfm",
        "./results/building",
        8e-6,
        8e-8,
        2.5e-3,
        resolution=4,
        llffhold=97,
    ),
    "aerial": make_train_preset(
        f"{DATASET_ROOT}/MatrixCity/aerial",
        "./results/aerial",
        8e-6,
        8e-8,
        2.5e-3,
        resolution=1.2,
        test_after=5620,
        dense_ply_file=f"{DATASET_ROOT}/MatrixCity/aerial/sparse/0/points.ply",
    ),
    "residence": make_train_preset(
        f"{DATASET_ROOT}/urban_scene_3d/residence-pixsfm",
        "./results/residence",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=4,
        test_after=2561,
    ),
    "sciart": make_train_preset(
        f"{DATASET_ROOT}/urban_scene_3d/sci-art-pixsfm",
        "./results/sciart",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=4,
        test_after=2998,
    ),
    "alameda": make_train_preset(
        f"{DATASET_ROOT}/zip-nerf/alameda",
        "./results/alameda",
        1.6e-5,
        1.6e-7,
        5e-3,
        resolution=2,
        llffhold=8,
    ),
}

TRAIN_PRESET_ALIASES = {
    "sci-art": "sciart",
}

TRAIN_PRESET_DESCRIPTIONS = {
    "sztu": "GauU Scene SZTU",
    "sziit": "GauU Scene SZIIT",
    "lfls": "GauU Scene LFLS",
    "rubble": "Mill19 Rubble",
    "building": "Mill19 Building",
    "aerial": "MatrixCity Aerial",
    "residence": "UrbanScene3D Residence",
    "sciart": "UrbanScene3D Sci-Art",
    "alameda": "Zip-Nerf Alameda",
}


def canonicalize_train_preset(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    return TRAIN_PRESET_ALIASES.get(name, name)


def resolve_train_preset(argv: List[str]) -> Tuple[Optional[str], List[str]]:
    resolved_argv = list(argv)
    preset_name = None

    if resolved_argv and not resolved_argv[0].startswith("-"):
        candidate = canonicalize_train_preset(resolved_argv[0])
        if candidate in TRAIN_PRESETS:
            preset_name = candidate
            resolved_argv = resolved_argv[1:]

    if "--preset" in resolved_argv:
        preset_idx = resolved_argv.index("--preset")
        if preset_idx + 1 >= len(resolved_argv):
            raise SystemExit("error: --preset expects one of: " + ", ".join(sorted(TRAIN_PRESETS)))
        candidate = canonicalize_train_preset(resolved_argv[preset_idx + 1])
        if candidate not in TRAIN_PRESETS:
            raise SystemExit(
                "error: unknown preset '{}'. Available presets: {}".format(
                    resolved_argv[preset_idx + 1], ", ".join(sorted(TRAIN_PRESETS))
                )
            )
        if preset_name is not None and preset_name != candidate:
            raise SystemExit(
                "error: conflicting presets '{}' and '{}'".format(
                    preset_name, candidate
                )
            )
        preset_name = candidate
        resolved_argv[preset_idx + 1] = candidate

    return preset_name, resolved_argv


def format_train_presets() -> str:
    lines = []
    for name in sorted(TRAIN_PRESETS):
        lines.append(f"  {name:<10} {TRAIN_PRESET_DESCRIPTIONS[name]}")
    return "\n".join(lines)


def _packed_population_count(bitmap_rows, bitcount, chunk_size=512):
    count_chunks = []
    for start in range(0, bitmap_rows.shape[0], chunk_size):
        count_chunk = torch.take(bitcount, bitmap_rows[start : start + chunk_size].long()).sum(dim=1)
        count_chunks.append(count_chunk)
    return torch.cat(count_chunks, dim=0)


def inter_batch_edge_costs_from_order(order_np: np.ndarray, pair_cost: np.ndarray) -> np.ndarray:
    if order_np.size <= 1:
        return np.zeros(0, dtype=np.int64)
    return pair_cost[order_np[:-1], order_np[1:]].astype(np.int64, copy=False)


def inter_batch_order_key(order_np: np.ndarray, pair_cost: np.ndarray) -> Tuple[int, int]:
    edge_costs = inter_batch_edge_costs_from_order(order_np, pair_cost)
    if edge_costs.size == 0:
        return 0, 0
    return int(edge_costs.sum()), int(edge_costs.max())


def inter_batch_exact_path_small(nodes: np.ndarray, pair_cost: np.ndarray) -> np.ndarray:
    node_count = int(nodes.size)
    if node_count <= 1:
        return nodes.copy()

    local_cost = pair_cost[np.ix_(nodes, nodes)].astype(np.int64, copy=False)
    full_mask = 1 << node_count
    inf = 1 << 60
    dp = np.full((full_mask, node_count), inf, dtype=np.int64)
    parent = np.full((full_mask, node_count), -1, dtype=np.int16)

    for i in range(node_count):
        dp[1 << i, i] = 0

    for mask in range(full_mask):
        for last in range(node_count):
            curr = int(dp[mask, last])
            if curr >= inf:
                continue
            remaining = (~mask) & (full_mask - 1)
            while remaining:
                bit = remaining & -remaining
                nxt = bit.bit_length() - 1
                new_mask = mask | bit
                cand = curr + int(local_cost[last, nxt])
                if cand < dp[new_mask, nxt]:
                    dp[new_mask, nxt] = cand
                    parent[new_mask, nxt] = last
                remaining ^= bit

    last = int(np.argmin(dp[full_mask - 1]))
    order_local = []
    mask = full_mask - 1
    while last >= 0:
        order_local.append(last)
        prev = int(parent[mask, last])
        mask ^= 1 << last
        last = prev
    order_local.reverse()
    return nodes[np.asarray(order_local, dtype=np.int64)]


def inter_batch_balanced_spectral_split(nodes: np.ndarray, pair_cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    node_count = int(nodes.size)
    
    weights = pair_cost[np.ix_(nodes, nodes)].astype(np.float64, copy=False)
    np.fill_diagonal(weights, 0.0)
    degree = weights.sum(axis=1)

    safe_degree = np.where(degree > 0.0, degree, 1.0)
    norm = 1.0 / np.sqrt(safe_degree)
    laplacian = np.eye(node_count, dtype=np.float64) - (norm[:, None] * weights) * norm[None, :]
    _, eigvecs = np.linalg.eigh(laplacian)
    fiedler = eigvecs[:, 1]
    sort_idx = np.lexsort((nodes, fiedler))

    mid = node_count // 2
    left = nodes[sort_idx[:mid]]
    right = nodes[sort_idx[mid:]]
    return left.astype(np.int64, copy=False), right.astype(np.int64, copy=False)


def inter_batch_alternating_merge(
    left_order: np.ndarray,
    right_order: np.ndarray,
    pair_cost: np.ndarray,
) -> np.ndarray:
    def merge_two_orders(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        m, n = len(a), len(b)
        inf = 1 << 60

        sum_a = np.full((m + 1, n + 1), inf, dtype=np.int64)
        max_a = np.full((m + 1, n + 1), inf, dtype=np.int64)
        prev_a = np.full((m + 1, n + 1), -2, dtype=np.int8)

        sum_b = np.full((m + 1, n + 1), inf, dtype=np.int64)
        max_b = np.full((m + 1, n + 1), inf, dtype=np.int64)
        prev_b = np.full((m + 1, n + 1), -2, dtype=np.int8)

        def try_update(dst_sum, dst_max, dst_prev, i, j, cand_sum, cand_max, prev_side):
            if cand_sum < dst_sum[i, j] or (cand_sum == dst_sum[i, j] and cand_max < dst_max[i, j]):
                dst_sum[i, j] = cand_sum
                dst_max[i, j] = cand_max
                dst_prev[i, j] = prev_side

        sum_a[1, 0] = 0
        max_a[1, 0] = 0
        prev_a[1, 0] = -1
        sum_b[0, 1] = 0
        max_b[0, 1] = 0
        prev_b[0, 1] = -1

        for i in range(m + 1):
            for j in range(n + 1):
                if i >= 1 and prev_a[i, j] != -2:
                    curr_sum = int(sum_a[i, j])
                    curr_max = int(max_a[i, j])
                    if i < m:
                        edge = int(pair_cost[int(a[i - 1]), int(a[i])])
                        try_update(sum_a, max_a, prev_a, i + 1, j, curr_sum + edge, max(curr_max, edge), 0)
                    if j < n:
                        edge = int(pair_cost[int(a[i - 1]), int(b[j])])
                        try_update(sum_b, max_b, prev_b, i, j + 1, curr_sum + edge, max(curr_max, edge), 0)

                if j >= 1 and prev_b[i, j] != -2:
                    curr_sum = int(sum_b[i, j])
                    curr_max = int(max_b[i, j])
                    if i < m:
                        edge = int(pair_cost[int(b[j - 1]), int(a[i])])
                        try_update(sum_a, max_a, prev_a, i + 1, j, curr_sum + edge, max(curr_max, edge), 1)
                    if j < n:
                        edge = int(pair_cost[int(b[j - 1]), int(b[j])])
                        try_update(sum_b, max_b, prev_b, i, j + 1, curr_sum + edge, max(curr_max, edge), 1)

        end_a = (int(sum_a[m, n]), int(max_a[m, n]))
        end_b = (int(sum_b[m, n]), int(max_b[m, n]))
        side = 0 if end_a <= end_b else 1
        i, j = m, n
        merged_rev: List[int] = []

        while True:
            if side == 0:
                merged_rev.append(int(a[i - 1]))
                prev_side = int(prev_a[i, j])
                if prev_side == -1:
                    break
                i -= 1
                side = prev_side
            else:
                merged_rev.append(int(b[j - 1]))
                prev_side = int(prev_b[i, j])
                if prev_side == -1:
                    break
                j -= 1
                side = prev_side

        merged_rev.reverse()
        return np.asarray(merged_rev, dtype=np.int64)

    candidates = []
    for left_variant in (left_order, left_order[::-1]):
        for right_variant in (right_order, right_order[::-1]):
            candidates.append(merge_two_orders(left_variant, right_variant))

    return min(candidates, key=lambda cand: inter_batch_order_key(cand, pair_cost))


def inter_batch_recursive_partition_order(
    nodes: np.ndarray,
    pair_cost: np.ndarray,
    exact_leaf_size: int = 8,
) -> np.ndarray:
    node_count = int(nodes.size)
    if node_count <= 1:
        return nodes.copy()
    if node_count <= exact_leaf_size:
        return inter_batch_exact_path_small(nodes, pair_cost)

    left_nodes, right_nodes = inter_batch_balanced_spectral_split(nodes, pair_cost)
    left_order = inter_batch_recursive_partition_order(left_nodes, pair_cost, exact_leaf_size)
    right_order = inter_batch_recursive_partition_order(right_nodes, pair_cost, exact_leaf_size)
    return inter_batch_alternating_merge(left_order, right_order, pair_cost)


def inter_batch_solve_recursive_partition(pair_cost: np.ndarray) -> np.ndarray:
    num_nodes = pair_cost.shape[0]
    if num_nodes <= 1:
        return np.arange(num_nodes, dtype=np.int64)
    nodes = np.arange(num_nodes, dtype=np.int64)
    return inter_batch_recursive_partition_order(nodes, pair_cost)


def _load_reorder_ops(log_file):
    try:
        reorder_ops = importlib.import_module("reorder_ops")
        reorder_ops.ensure_available()
        return reorder_ops
    except Exception as exc:
        message = (
            "[dataset_reordering] failed to import local reorder_ops. "
            "Build it with `cd reorder_ops && python setup.py build_ext --inplace`."
        )
        log_file.write(f"{message}\n")
        log_file.flush()
        raise RuntimeError(message) from exc


def reorder_train_camera_infos(camera_infos, gaussians, log_file):
    """Build schedules from Main-paper Sec. 4.1 and Sec. 5.5."""
    if len(camera_infos) <= 1:
        return camera_infos

    args = utils.get_args()
    method_aliases = {
        "ours_ir": "ours",
        "ours_window1": "window1",
        "prev_only": "window1",
        "previous_only": "window1",
        "overlap_only": "naive_overlap",
        "random_constraint": "constraint_random",
        "lod": "lod_knn",
        "lod_naive": "lod_knn",
        "nearest": "lod_knn",
    }
    method = method_aliases.get(args.reorder_method, args.reorder_method)
    valid_methods = {
        "ours",
        "naive_overlap",
        "no_angle",
        "window1",
        "constraint_random",
        "lod_knn",
        "random",
        "original",
    }
    if method not in valid_methods:
        raise ValueError(
            "Unknown --reorder_method '{}'. Expected one of: {}".format(
                args.reorder_method, ", ".join(sorted(valid_methods))
            )
        )
    args.reorder_method = method

    n_images = len(camera_infos)
    device = gaussians.get_xyz.device
    rng = np.random.default_rng(int(args.reorder_random_seed))
    torch_rng = torch.Generator(device=device)
    torch_rng.manual_seed(int(args.reorder_random_seed))
    start_points = max(1, min(n_images, int(args.reorder_start_points)))
    comp_window = 1 if method == "window1" else max(1, int(args.reorder_window))
    sim_th = float(args.reorder_cos_threshold)
    overlap_min_ratio = float(args.reorder_overlap_min_ratio)

    def camera_center_np(cam_info):
        return np.linalg.inv(getWorld2View2(cam_info.R, cam_info.T))[:3, 3].copy()

    def build_repeated_schedule(orders):
        rev_orders = [list(reversed(o)) for o in orders]
        groups = orders + rev_orders
        rng.shuffle(groups)
        return [idx for group in groups for idx in group]

    def finish_with_order(big_order, stats):
        stats = dict(stats)
        stats.update(
            {
                "num_images": int(n_images),
                "schedule_length": int(len(big_order)),
                "method": method,
                "window": int(comp_window),
                "cos_threshold": float(sim_th),
                "overlap_min_ratio": float(overlap_min_ratio),
            }
        )
        args.reorder_order_stats = stats
        msg = "[dataset_reordering] order_stats {}".format(
            json.dumps(stats, sort_keys=True)
        )
        utils.print_rank_0(msg)
        log_file.write(msg + "\n")
        log_file.flush()
        return [camera_infos[i] for i in big_order]

    log_file.write(
        "[dataset_reordering] method={} n_images={} start_points={} window={} "
        "cos_threshold={} overlap_min_ratio={}\n".format(
            method, n_images, start_points, comp_window, sim_th, overlap_min_ratio
        )
    )
    log_file.flush()
    utils.print_rank_0(
        "[dataset_reordering] method={} n_images={}".format(method, n_images)
    )

    if method in {"original", "random"}:
        order = list(range(n_images))
        if method == "random":
            rng.shuffle(order)
        return finish_with_order(order, {"order_score": 0.0})

    if method == "lod_knn":
        # Main-paper Sec. 5.5 / Table 7 and Supplementary Section B.5 /
        # Table 3: reproduce the LoD comparison with the camera-position graph
        # and random-walk policy from its reference.
        from third_party.lod_of_gaussians import view_graph_utils as lod_view_graph_utils

        sorted_camera_pairs = sorted(
            enumerate(camera_infos), key=lambda pair: pair[1].image_name
        )
        sorted_to_input_idx = [idx for idx, _info in sorted_camera_pairs]
        centers_np = np.stack(
            [camera_center_np(info) for _idx, info in sorted_camera_pairs], axis=0
        )
        lod_k = max(1, min(n_images - 1, int(args.reorder_lod_k)))
        random_interval = int(args.reorder_lod_random_interval)
        schedule_length = max(n_images, int(args.iterations))
        bsz = max(1, int(args.bsz))
        schedule_length = ((schedule_length + bsz - 1) // bsz) * bsz

        view_graph, lod_graph_stats = (
            lod_view_graph_utils.construct_distance_graph_from_points(
                centers_np, k=lod_k, torch_device=device
            )
        )

        random_state = random.getstate()
        random.seed(int(args.reorder_random_seed))
        try:
            current_idx = int(list(view_graph.nodes())[0])
            big_order = []
            for step in range(schedule_length):
                next_idx = lod_view_graph_utils.random_walk_node(
                    view_graph, current_idx
                )
                if next_idx is None:
                    next_idx = random.randint(0, n_images - 1)
                current_idx = int(next_idx)
                big_order.append(current_idx)

                if random_interval > 0 and step % random_interval == 0:
                    current_idx = random.randint(0, n_images - 1)
        finally:
            random.setstate(random_state)

        eval_order = big_order[:n_images]
        if len(eval_order) > 1:
            eval_centers = centers_np[np.asarray(eval_order, dtype=np.int64)]
            adjacent_dists = np.linalg.norm(
                eval_centers[1:] - eval_centers[:-1], axis=1
            )
            distance_stats = {
                "mean_adjacent_camera_distance": float(adjacent_dists.mean()),
                "max_adjacent_camera_distance": float(adjacent_dists.max()),
                "order_score": float(adjacent_dists.sum()),
            }
        else:
            distance_stats = {
                "mean_adjacent_camera_distance": 0.0,
                "max_adjacent_camera_distance": 0.0,
                "order_score": 0.0,
            }
        distance_stats.update(
            {
                "lod_k": int(lod_k),
                "lod_distance_offset": 20.0,
                "lod_random_interval": int(random_interval),
                "lod_sampling": "lod_view_graph_utils.random_walk_node",
                "lod_camera_order": "image_name_sorted",
                "lod_source": "third_party.lod_of_gaussians.view_graph_utils",
            }
        )
        distance_stats.update(lod_graph_stats)
        input_order = [sorted_to_input_idx[idx] for idx in big_order]
        return finish_with_order(
            input_order,
            distance_stats,
        )

    reorder_ops = _load_reorder_ops(log_file)
    average_overlap_op = reorder_ops.average_overlap
    frustum_culling_op = reorder_ops.frustum_culling

    width = int(utils.get_img_width())
    height = int(utils.get_img_height())
    means = gaussians.get_xyz.detach()
    quats = gaussians.get_rotation.detach()
    scales = gaussians.get_scaling.detach()
    full_gaussian_count = means.shape[0]
    # Supplementary Section C / Table 4: Aerial samples 10% of initial
    # Gaussians only while constructing the order; full training retains the
    # complete point set.
    reorder_downsample = float(args.reorder_downsample)
    if reorder_downsample < 1.0 and full_gaussian_count > 1:
        sampled_count = max(1, int(full_gaussian_count * reorder_downsample))
        if sampled_count < full_gaussian_count:
            perm_generator = torch.Generator(device=device)
            perm_generator.manual_seed(int(args.reorder_random_seed))
            sampled_idx = torch.randperm(
                full_gaussian_count, generator=perm_generator, device=device
            )[:sampled_count]
            sampled_idx, _ = torch.sort(sampled_idx)
            means = means.index_select(0, sampled_idx)
            quats = quats.index_select(0, sampled_idx)
            scales = scales.index_select(0, sampled_idx)
        else:
            sampled_count = full_gaussian_count
    else:
        sampled_count = full_gaussian_count

    packed_width = (means.shape[0] + 7) // 8
    progress_interval = max(1, n_images // 10)
    bitmap_np = np.zeros((n_images, packed_width), dtype=np.uint8)
    camera_centers = torch.empty((n_images, 3), dtype=torch.float32, device=device)

    utils.print_rank_0("Precomputing dataset reordering filters")
    log_file.write(f"Precomputing dataset reordering for {n_images} cameras.\n")
    log_file.write(
        "[dataset_reordering] reorder_downsample={:.4f} using {}/{} gaussians\n".format(
            reorder_downsample,
            sampled_count,
            full_gaussian_count,
        )
    )
    log_file.write(
        "[dataset_reordering] using local reorder_ops frustum culling + average_overlap\n"
    )
    log_file.flush()
    utils.print_rank_0(
        "[dataset_reordering] reorder_downsample={:.4f} using {}/{} gaussians".format(
            reorder_downsample,
            sampled_count,
            full_gaussian_count,
        )
    )

    # Main-paper Sec. 4.1: encode each camera's visible Gaussian set as a packed
    # bitmap so LDR can evaluate pairwise overlap without image rendering.
    with torch.no_grad():
        for cam_idx, cam_info in enumerate(camera_infos):
            world_to_view = torch.from_numpy(getWorld2View2(cam_info.R, cam_info.T)).to(
                device=device, dtype=torch.float32
            )
            K = torch.tensor(
                [
                    [fov2focal(cam_info.FovX, width), 0.0, width / 2.0],
                    [0.0, fov2focal(cam_info.FovY, height), height / 2.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=torch.float32,
                device=device,
            )
            valid_ids = frustum_culling_op(
                means,
                quats,
                scales,
                world_to_view.unsqueeze(0).contiguous(),
                K.unsqueeze(0).contiguous(),
                width,
                height,
                0.3,
                0.01,
                1e10,
            )
            valid_ids_cpu = valid_ids.cpu().numpy()
            np.bitwise_or.at(
                bitmap_np[cam_idx],
                valid_ids_cpu // 8,
                np.left_shift(np.uint8(1), (valid_ids_cpu % 8).astype(np.uint8)),
            )
            camera_centers[cam_idx] = torch.from_numpy(camera_center_np(cam_info)).to(
                device=device, dtype=torch.float32
            )

            if (
                cam_idx == 0
                or cam_idx == n_images - 1
                or (cam_idx + 1) % progress_interval == 0
            ):
                utils.print_rank_0(
                    f"[dataset_reordering] culling {cam_idx + 1}/{n_images} cameras done"
                )
                log_file.write(
                    f"[dataset_reordering] culling {cam_idx + 1}/{n_images} cameras done\n"
                )
                log_file.flush()

    bitmap_gpu = torch.from_numpy(bitmap_np).to(device=device, non_blocking=True)
    bitcount = torch.tensor(
        [bin(i).count("1") for i in range(256)], dtype=torch.int16, device=device
    )

    needs_similarity = method in {"ours", "window1", "constraint_random"}
    sim_matrix = None
    if needs_similarity:
        sim_matrix = torch.zeros((n_images, n_images), device=device)
        utils.print_rank_0(
            f"[dataset_reordering] similarity preprocessing for {n_images} cameras"
        )
        log_file.write(
            f"Dataset reorder similarity preprocessing for {n_images} cameras\n"
        )
        log_file.flush()

        # Main-paper Sec. 4.1 and Fig. 6: compare viewing directions at the shared
        # Gaussian centroid only after the minimum visible-overlap test.
        with torch.no_grad():
            for cam_idx in range(n_images):
                bitmap_i = bitmap_gpu[cam_idx]
                num_gaussians = torch.take(bitcount, bitmap_i.long()).sum(dim=0)
                threshold = num_gaussians * overlap_min_ratio
                compare = torch.bitwise_and(bitmap_gpu, bitmap_i).contiguous()
                overlap = _packed_population_count(compare, bitcount)

                sim_matrix[cam_idx][overlap < threshold] = -1
                candidate = (overlap >= threshold).nonzero(as_tuple=False).flatten().long()
                if candidate.numel() > 0:
                    mean_xyzs = average_overlap_op(means, compare)
                    mean_xyz = mean_xyzs.index_select(0, candidate)
                    dir_i = camera_centers[cam_idx] - mean_xyz
                    dir_j = camera_centers.index_select(0, candidate) - mean_xyz
                    sim = (dir_i * dir_j).sum(dim=-1) / (
                        dir_i.norm(dim=-1) * dir_j.norm(dim=-1) + 1e-12
                    )
                    sim_matrix[cam_idx][candidate] = sim

                if (
                    cam_idx == 0
                    or cam_idx == n_images - 1
                    or (cam_idx + 1) % progress_interval == 0
                ):
                    utils.print_rank_0(
                        f"[dataset_reordering] similarity {cam_idx + 1}/{n_images} rows done"
                    )
                    log_file.write(
                        f"[dataset_reordering] similarity {cam_idx + 1}/{n_images} rows done\n"
                    )
                    log_file.flush()

    utils.print_rank_0(
        f"[dataset_reordering] ordering search with {start_points} start points"
    )
    log_file.write(
        f"Dataset reorder ordering search with {start_points} start points\n"
    )
    log_file.flush()

    def adjacent_visibility_stats(order):
        eval_order = order[:n_images]
        if len(eval_order) <= 1:
            return {
                "mean_adjacent_overlap": 0.0,
                "max_adjacent_overlap": 0,
                "mean_adjacent_jaccard": 0.0,
                "window_violation_rate": 0.0,
                "window_pair_count": 0,
            }

        prev_idx = torch.tensor(eval_order[:-1], dtype=torch.long, device=device)
        next_idx = torch.tensor(eval_order[1:], dtype=torch.long, device=device)
        prev_bitmap = bitmap_gpu.index_select(0, prev_idx)
        next_bitmap = bitmap_gpu.index_select(0, next_idx)

        inter_bitmap = prev_bitmap.clone()
        inter_bitmap.bitwise_and_(next_bitmap)
        overlaps = _packed_population_count(inter_bitmap, bitcount)

        union_bitmap = prev_bitmap.clone()
        union_bitmap.bitwise_or_(next_bitmap)
        unions = _packed_population_count(union_bitmap, bitcount).clamp_min(1)
        jaccards = overlaps.float() / unions.float()

        violations = 0
        pair_count = 0
        if sim_matrix is not None:
            for pos in range(1, len(eval_order)):
                recent = eval_order[max(0, pos - comp_window) : pos]
                if not recent:
                    continue
                recent_idx = torch.tensor(recent, dtype=torch.long, device=device)
                sims = sim_matrix[recent_idx, eval_order[pos]]
                violations += int((sims > sim_th).sum().item())
                pair_count += len(recent)

        return {
            "mean_adjacent_overlap": float(overlaps.float().mean().item()),
            "max_adjacent_overlap": int(overlaps.max().item()),
            "mean_adjacent_jaccard": float(jaccards.mean().item()),
            "window_violation_rate": (
                float(violations) / float(pair_count) if pair_count > 0 else 0.0
            ),
            "window_pair_count": int(pair_count),
        }

    best_order = None
    best_overlap = -1.0
    orders = []
    # Main-paper Sec. 4.1, Algorithm 1: enforce diversity against the recent
    # window, then choose the candidate with maximum current-view overlap.
    with torch.no_grad():
        for start_rank in range(start_points):
            start_idx = start_rank * (n_images // start_points)
            utils.print_rank_0(
                f"[dataset_reordering] start candidate {start_rank + 1}/{start_points} (camera idx {start_idx})"
            )
            log_file.write(
                f"[dataset_reordering] start candidate {start_rank + 1}/{start_points} (camera idx {start_idx})\n"
            )
            log_file.flush()

            order = [int(start_idx)]
            remaining_mask = torch.ones(n_images, dtype=torch.bool, device=device)
            remaining_mask[start_idx] = False
            total_overlap = 0.0

            while remaining_mask.any():
                curr_idx = order[-1]
                cand_idx = remaining_mask.nonzero(as_tuple=False).squeeze(1)
                pool = cand_idx.clone()
                is_satisfied = method in {"naive_overlap", "no_angle"}

                if needs_similarity:
                    is_satisfied = False
                    for prev_idx in order[-comp_window:][::-1]:
                        sim_back = sim_matrix[prev_idx][pool]
                        mask_back = sim_back <= sim_th
                        if mask_back.any():
                            pool = pool[mask_back]
                            is_satisfied = True
                        else:
                            is_satisfied = False
                            break

                if is_satisfied:
                    if method == "constraint_random":
                        rand_pos = torch.randint(
                            pool.numel(), (1,), device=device, generator=torch_rng
                        )
                        pick = pool[rand_pos]
                    else:
                        curr_bytes = bitmap_gpu[curr_idx]
                        cand_sub = bitmap_gpu.index_select(0, pool)
                        cand_sub.bitwise_and_(curr_bytes)
                        overlap = _packed_population_count(cand_sub, bitcount)

                        max_idx = torch.argmax(overlap)
                        total_overlap += float(overlap[max_idx].item())
                        pick = pool[max_idx]
                else:
                    rand_pos = torch.randint(
                        cand_idx.numel(), (1,), device=device, generator=torch_rng
                    )
                    pick = cand_idx[rand_pos]

                order.append(int(pick.item()))
                remaining_mask[pick] = False

            orders.append(order.copy())
            if total_overlap > best_overlap:
                best_overlap = total_overlap
                best_order = order
                utils.print_rank_0(
                    f"[dataset_reordering] new best overlap {best_overlap:.1f} at candidate {start_rank + 1}"
                )
                log_file.write(
                    f"[dataset_reordering] new best overlap {best_overlap:.1f} at candidate {start_rank + 1}\n"
                )
                log_file.flush()

    assert best_order is not None
    big_order = build_repeated_schedule(orders)
    stats = adjacent_visibility_stats(big_order)
    stats["order_score"] = float(best_overlap)
    log_file.write(
        f"Dataset reordering enabled. Best overlap score: {best_overlap:.1f}\n"
    )
    utils.print_rank_0(
        f"Dataset reordering enabled. Best overlap score: {best_overlap:.1f}"
    )
    return finish_with_order(big_order, stats)


def training(dataset_args, opt_args, pipe_args, args, log_file):
    """
    Main training loop for Gaussian Splatting with parameter offloading.
    """

    # ============================================================================
    # STAGE 1: INITIALIZATION
    # ============================================================================

    # FIXME: add support for load_from_cpuram_on_demand
    assert args.dataset_cache_and_stream_mode in [
        "load_from_disk_on_demand"
    ], f"Only load_from_disk_on_demand is supported for now, but got {args.dataset_cache_and_stream_mode}"
    # ------------------------------------------------------------------------
    # 1.1: Setup auxiliary tools and GPU configuration
    # ------------------------------------------------------------------------
    gc.disable()  # Disable Python GC for better performance control
    throughput_measure_tic = time.time()

    torch.cuda.set_device(args.gpu)
    timers = Timer(args)
    utils.set_timers(timers)
    prepare_output_and_logger(dataset_args)
    utils.log_cpu_memory_usage("at the beginning of training")
    start_from_this_iteration = 1

    # Configure multiprocessing sharing strategy if needed
    if args.sharing_strategy != "default":
        torch.multiprocessing.set_sharing_strategy(args.sharing_strategy)

    # ------------------------------------------------------------------------
    # 1.2: Initialize scene and gaussian model
    # ------------------------------------------------------------------------
    # Select the appropriate Gaussian model based on offload strategy
    if args.naive_offload:
        gaussians = GaussianModelNaiveOffload(sh_degree=dataset_args.sh_degree)
        utils.print_rank_0("Using GaussianModelNaiveOffload")
        log_file.write("Using GaussianModelNaiveOffload\n")
    elif args.clm_offload:
        # Automatically calculate prealloc_capacity if not specified
        if args.prealloc_capacity == -1:
            # Get available CPU memory in bytes
            available_memory = psutil.virtual_memory().available

            # Calculate capacity using formula: (remaining CPU memory × 0.7) / (48 × 4 × 4 bytes)
            # 48 = spherical harmonic coefficients, 4 = bytes per float32, 4 = (param + grad + 2 optimizer states)
            args.prealloc_capacity = (
                int((available_memory * 0.7) / (48 * 4 * 4)) // 16 * 16
            )  # round to the nearest multiple of 16

            utils.print_rank_0(
                f"Auto-calculated prealloc_capacity: {args.prealloc_capacity:,} Gaussians ({available_memory / (1024**3):.2f} GB available CPU memory)"
            )
            log_file.write(
                f"Auto-calculated prealloc_capacity: {args.prealloc_capacity:,} Gaussians ({available_memory / (1024**3):.2f} GB available CPU memory)\n"
            )
        gaussians = GaussianModelCLMOffload(sh_degree=dataset_args.sh_degree)
        utils.print_rank_0("Using GaussianModelCLMOffload")
        log_file.write("Using GaussianModelCLMOffload\n")
    elif args.no_offload:
        gaussians = GaussianModelNoOffload(sh_degree=dataset_args.sh_degree)
        utils.print_rank_0("Using GaussianModelNoOffload (no offload, GPU-only)")
        log_file.write("Using GaussianModelNoOffload (no offload, GPU-only)\n")
    else:
        raise ValueError(
            f"Invalid offload configuration: naive_offload={args.naive_offload}, clm_offload={args.clm_offload}, no_offload={args.no_offload}"
        )

    with torch.no_grad():
        scene = Scene(args, gaussians)
        gaussians.training_setup(opt_args)

        # Restore from checkpoint if specified
        if args.start_checkpoint != "":
            model_params, start_from_this_iteration = utils.load_checkpoint(args)
            gaussians.restore(model_params, opt_args)
            utils.print_rank_0(
                "Restored from checkpoint: {}".format(args.start_checkpoint)
            )
            log_file.write(
                "Restored from checkpoint: {}\n".format(args.start_checkpoint)
            )

        scene.log_scene_info_to_file(log_file, "Scene Info Before Training")
    utils.check_initial_gpu_memory_usage("after init and before training loop")

    # ------------------------------------------------------------------------
    # 1.3: Initialize data loader
    # ------------------------------------------------------------------------
    original_train_camera_infos = scene.getTrainCamerasInfo()
    measure_epoch_batch_steps = max(1, len(original_train_camera_infos) // args.bsz)

    train_camera_infos = original_train_camera_infos
    reordering_time = 0.0
    if args.dataset_reordering:
        torch.cuda.synchronize()
        reordering_tic = time.time()
        torch.cuda.reset_peak_memory_stats()
        train_camera_infos = reorder_train_camera_infos(
            train_camera_infos, gaussians, log_file
        )
        torch.cuda.synchronize()
        reordering_time = time.time() - reordering_tic
        reorder_alloc_mem = torch.cuda.max_memory_allocated() / 1024**3
        reorder_res_mem = torch.cuda.max_memory_reserved() / 1024**3
        reorder_msg = (
            "[dataset_reordering] time={:.3f}s peak cuda memory allocated={:.2f} GB reserved={:.2f} GB".format(
                reordering_time,
                reorder_alloc_mem, reorder_res_mem
            )
        )
        utils.print_rank_0(reorder_msg)
        log_file.write(reorder_msg + "\n")
        log_file.flush()

    train_dataset = OffloadSceneDataset(train_camera_infos)
    dataloader = DataLoader(
        train_dataset,
        batch_size=args.bsz,
        num_workers=1,  # Single worker for sequential loading
        shuffle=not args.dataset_reordering,
        drop_last=True,  # Drop incomplete batches
        persistent_workers=True,  # Keep workers alive between epochs
        pin_memory=True,  # Enable faster GPU transfers
        collate_fn=(lambda batch: batch),
    )
    dataloader_iter = iter(dataloader)
    
    measure_after_mcmc_relocation = args.mcmc
    if measure_after_mcmc_relocation:
        measure_start_batch_step = None
        measure_end_batch_step = None
    else:
        refine_stop_iter = args.densify_until_iter
        refine_stop_batch_step = (refine_stop_iter - 1) // args.bsz + 1
        measure_start_batch_step = refine_stop_batch_step + 1
        measure_end_batch_step = (
            measure_start_batch_step + measure_epoch_batch_steps - 1
        )
    stats_dir = os.path.join(args.model_path, "stats")
    os.makedirs(stats_dir, exist_ok=True)
    local_tic = None
    measurement_finished = False
    mcmc_relocation_done_time = None
    mcmc_relocation_done_reason = None
    mcmc_relocation_done_iteration = None
    mcmc_relocation_pending = None

    log_file.write(
        "[MEASURE] original_epoch_batches={} reordered_epoch_batches={} "
        "mcmc_after_relocation_measure={} refinement_until_iter={} measure_start_batch_step={} "
        "measure_end_batch_step={} reordering_time={:.3f}s\n".format(
            measure_epoch_batch_steps,
            len(dataloader),
            measure_after_mcmc_relocation,
            args.densify_until_iter,
            measure_start_batch_step,
            measure_end_batch_step,
            reordering_time,
        )
    )

    # ------------------------------------------------------------------------
    # 1.4: Initialize background and CUDA streams
    # ------------------------------------------------------------------------
    background = None
    bg_color = [1, 1, 1] if dataset_args.white_background else None

    if bg_color is not None:
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # Dedicated stream for CPU↔GPU communication (overlapped with compute)
    comm_stream = torch.cuda.Stream(device=args.gpu, priority=args.comm_stream_priority)

    # ------------------------------------------------------------------------
    # 1.5: Initialize training loop state
    # ------------------------------------------------------------------------
    end2end_timers = End2endTimer(args)
    end2end_timers.start()
    progress_bar = tqdm(range(1, opt_args.iterations + 1), desc="Training progress")
    progress_bar.update(start_from_this_iteration - 1)
    num_trained_batches = 0

    # Random number generator for camera ordering in retention-based offloading
    perm_generator = torch.Generator(device="cuda")
    perm_generator.manual_seed(int(args.retention_random_seed))

    # Training state variables
    ema_loss_for_log = 0
    means3D_all = None  # Handle to means3D on GPU (for densification)
    send2gpu_filter = None  # Handle to send2gpu_filter on GPU
    send2gpu_filter_cpu = None  # Handle to send2gpu_filter on CPU
    # ============================================================================
    # STAGE 2: MAIN TRAINING LOOP
    # ============================================================================

    # from torch.profiler import profile, record_function, ProfilerActivity
    # with profile(on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/temp')) as p:
    # with profile(schedule=torch.profiler.schedule(wait=1875, warmup=0, active=2), on_trace_ready=torch.profiler.tensorboard_trace_handler('./log/test_cache_all')) as p:
    for iteration in range(
        start_from_this_iteration, opt_args.iterations + 1, args.bsz
    ):
        # print(len(gaussians._xyz))
        # if iteration > 130 * 8:
        #     exit(0)
        batch_step = (iteration - 1) // args.bsz + 1
        measure_window_active = (
            local_tic is not None
            and measure_end_batch_step is not None
            and batch_step <= measure_end_batch_step
        )
        # # rewrite the checking iterations
        # ------------------------------------------------------------------------
        # 2.1: Iteration setup and profiling
        # ------------------------------------------------------------------------
        # Optional: trace CUDA memory usage for debugging
        if args.trace_cuda_mem:
            if (iteration % args.log_interval) == 1 or (
                iteration % args.densification_interval
            ) == 0:
                torch.cuda.memory._record_memory_history()
                log_file.write(
                    "[ITER {}] Tracing cuda memory usage.\n".format(iteration)
                )

        # Update progress bar and iteration state
        if iteration // args.bsz % 30 == 0:
            progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}"})
        progress_bar.update(args.bsz)
        utils.set_cur_iter(iteration)
        last_xyz_lr = gaussians.update_learning_rate(iteration)  # Learning rate scheduling
        num_trained_batches += 1

        # Optional: reset memory tracking for per-iteration profiling
        if args.reset_each_iter:
            torch.cuda.reset_max_memory_cached()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.reset_max_memory_allocated()

        # Start timing this iteration
        timers.clear()
        timers.start("[iteration end2end]")
        
        if (
            local_tic is None
            and measure_start_batch_step is not None
            and batch_step == measure_start_batch_step
        ):
            torch.cuda.synchronize()
            # torch.cuda.reset_max_memory_cached()
            # torch.cuda.reset_peak_memory_stats()
            # torch.cuda.reset_max_memory_allocated()
            local_tic = time.time()

        # Optional: NSight Systems profiling
        if args.nsys_profile:
            if iteration in (
                args.nsys_profile_start_iter,
                args.nsys_profile_second_start_iter,
            ):
                torch.cuda.cudart().cudaProfilerStart()
            if (
                iteration
                in (
                    args.nsys_profile_end_iter,
                    args.nsys_profile_second_end_iter,
                )
                or iteration == opt_args.iterations
            ):
                torch.cuda.cudart().cudaProfilerStop()
            if (
                args.nsys_profile_start_iter
                <= iteration
                < args.nsys_profile_end_iter
                or args.nsys_profile_second_start_iter
                <= iteration
                < args.nsys_profile_second_end_iter
            ):
                nvtx.range_push(f"iteration[{iteration},{iteration+args.bsz})")
                nvtx.range_push("breakdown/STEP")

        # Gradually increase spherical harmonics degree (every 1000 iterations)
        if utils.check_update_at_this_iter(iteration, args.bsz, 1000, 0):
            gaussians.oneupSHdegree()

        # ------------------------------------------------------------------------
        # 2.2: Load training data (camera images)
        # ------------------------------------------------------------------------
        timers.start("dataloader: load the next image from disk and decode")
        try:
            batched_cameras = next(dataloader_iter)
        except StopIteration:
            # Reached end of dataset, restart from beginning
            dataloader_iter = iter(dataloader)
            batched_cameras = next(dataloader_iter)
        timers.stop("dataloader: load the next image from disk and decode")

        # Assign unique IDs within the batch (for tracking)
        # TODO: camera.uid should be the id within a batch. Currently we use a postfix as workaround.
        for uid, c in enumerate(batched_cameras):
            c.uid = uid

        # ------------------------------------------------------------------------
        # 2.3: Transfer camera matrices to GPU
        # ------------------------------------------------------------------------
        timers.start("send cam matrices to gpu")
        # Transfer world-view and projection transforms
        for camera in batched_cameras:
            camera.world_view_transform = camera.world_view_transform.cuda()
            camera.full_proj_transform = camera.full_proj_transform.cuda()

        # Create camera intrinsics (K matrix) and compute camera-to-world transforms
        batched_world_view_transform = []
        for camera in batched_cameras:
            camera.K = camera.create_k_on_gpu()
            batched_world_view_transform.append(
                camera.world_view_transform.transpose(0, 1)
            )

        # Batch process: compute inverse transforms for all cameras
        batched_world_view_transform = torch.stack(batched_world_view_transform)
        batched_world_view_transform_inverse = torch.inverse(
            batched_world_view_transform
        )
        batched_world_view_transform_inverse = torch.unbind(
            batched_world_view_transform_inverse, dim=0
        )

        # Store camera-to-world transforms (for view direction computation)
        for camera, wvt in zip(batched_cameras, batched_world_view_transform_inverse):
            camera.camtoworlds = wvt.unsqueeze(0)
        # TODO: maybe we can save them on GPU during initialization. After all, they do not take up lots of memory.
        timers.stop("send cam matrices to gpu")

        # ------------------------------------------------------------------------
        # 2.4: Load ground-truth images to GPU
        # ------------------------------------------------------------------------
        with torch.no_grad():
            timers.start("load_cameras")
            for camera in batched_cameras:
                camera.original_image = camera.original_image_backup.cuda()
            timers.stop("load_cameras")
        # ------------------------------------------------------------------------
        # 2.5: Forward/Backward Pass - Choose offloading strategy
        # ------------------------------------------------------------------------
        if args.naive_offload:
            # BASELINE: Simple bulk parameter transfer strategy
            # Load all params → process all cameras → offload all gradients
            N = gaussians._xyz.shape[0]

            losses, visibility = naive_offload_train_one_batch(
                gaussians,
                scene,
                batched_cameras,
                background,
                sparse_adam=args.sparse_adam,
            )
            batched_screenspace_pkg = {}

            # Aggregate and log losses
            timers.start("sync_loss_and_log")
            batched_losses = torch.stack(losses)
            batched_loss_cpu = batched_losses.cpu().numpy()

            # Exponential moving average for smoother loss tracking
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )

            # Update dataset statistics (for adaptive sampling)
            train_dataset.update_losses(batched_loss_cpu)

            # Log iteration results
            batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
            log_string = "iteration[{},{}), loss: {} image: {}\n".format(
                iteration,
                iteration + args.bsz,
                batched_loss_cpu,
                [viewpoint_cam.image_name for viewpoint_cam in batched_cameras],
            )
            log_file.write(log_string)

        elif args.clm_offload:
            # OPTIMIZED: Retention-based parameter offloading with overlapped comm/compute
            # Selective loading → retention across cameras → concurrent CPU Adam
            assert args.bsz > 1, "Pipelined offload requires batch size > 1"

            N = gaussians._xyz.shape[0]

            losses, ordered_cams, sparsity = clm_offload_train_one_batch(
                gaussians,
                scene,
                batched_cameras,
                gaussians.parameters_grad_buffer,
                background,
                pipe_args,
                comm_stream,
                perm_generator,
            )

            batched_screenspace_pkg = {}
            # Reorder cameras to match the optimized processing order
            batched_cameras = [batched_cameras[i] for i in ordered_cams]

            # Aggregate and log losses
            timers.start("sync_loss_and_log")
            batched_losses = torch.stack(losses)
            batched_loss_cpu = batched_losses.cpu().numpy()

            # Exponential moving average for smoother loss tracking
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )

            # Update dataset statistics (for adaptive sampling)
            train_dataset.update_losses(batched_loss_cpu)

            # Log iteration results (including sparsity metric)
            batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
            log_string = "iteration[{},{}), loss: {} sparsity: {} image: {}\n".format(
                iteration,
                iteration + args.bsz,
                batched_loss_cpu,
                sparsity,  # Measures parameter reuse efficiency
                [viewpoint_cam.image_name for viewpoint_cam in batched_cameras],
            )
            log_file.write(log_string)

        elif args.no_offload:  # This is GPU baseline.
            losses, visibility = baseline_accumGrads_impl(
                gaussians,
                scene,
                batched_cameras,
                background,
                sparse_adam=args.sparse_adam,
            )
            batched_screenspace_pkg = {}

            batched_loss = torch.stack(losses)
            batched_loss_cpu = batched_loss.cpu().numpy()
            ema_loss_for_log = (
                batched_loss_cpu.mean()
                if ema_loss_for_log is None
                else 0.6 * ema_loss_for_log + 0.4 * batched_loss_cpu.mean()
            )
            # Update Epoch Statistics
            train_dataset.update_losses(batched_loss_cpu)
            # Logging
            batched_loss_cpu = [round(loss, 6) for loss in batched_loss_cpu]
            log_string = "iteration[{},{}) loss: {} image: {}\n".format(
                iteration,
                iteration + args.bsz,
                batched_loss_cpu,
                [viewpoint_cam.image_name for viewpoint_cam in batched_cameras],
            )
            log_file.write(log_string)
        else:
            raise ValueError("Invalid configuration")

        if args.mcmc:
            reg_loss = (
                args.mcmc_opacity_reg * gaussians.get_opacity.mean()
                + args.mcmc_scale_reg * gaussians.get_scaling.mean()
            )
            reg_loss.backward()

        with torch.no_grad():
            # ------------------------------------------------------------------------
            # 2.6: Periodic evaluation on validation set
            # ------------------------------------------------------------------------
            end2end_timers.stop()
            training_report(
                iteration,
                l1_loss,
                args.test_iterations,
                scene,
                pipe_args,
                background,
            )
            end2end_timers.start()

            # ------------------------------------------------------------------------
            # 2.7: Adaptive densification (add/split/prune gaussians)
            # ------------------------------------------------------------------------
            mcmc_stats = gsplat_densification(
                iteration, scene, gaussians, batched_screenspace_pkg
            )
            if (
                measure_after_mcmc_relocation
                and mcmc_relocation_done_time is None
                and mcmc_relocation_pending is None
            ):
                if (
                    mcmc_stats
                    and mcmc_stats.get("ran")
                    and iteration + args.bsz > args.densify_until_iter
                ):
                    mcmc_relocation_pending = ("densify_until_iter", mcmc_stats)
                elif iteration > args.densify_until_iter:
                    mcmc_relocation_pending = ("densify_until_iter", None)

            # Perform actual densification at specified intervals
            if (
                not args.disable_auto_densification
                and iteration <= args.densify_until_iter
                and iteration > args.densify_from_iter
                and utils.check_update_at_this_iter(
                    iteration, args.bsz, args.densification_interval, 0
                )
            ):
                # Invalidate cached data (gaussians may be added/removed)
                means3D_all = None
                send2gpu_filter = None
                send2gpu_filter_cpu = None

            # ------------------------------------------------------------------------
            # 2.8: Free temporary activation states
            # ------------------------------------------------------------------------
            batched_screenspace_pkg = None
            batched_image = None
            batched_compute_locally = None

            # ------------------------------------------------------------------------
            # 2.9: Save trained gaussians (if at save iteration)
            # ------------------------------------------------------------------------
            if any(
                [
                    iteration <= save_iteration < iteration + args.bsz
                    for save_iteration in args.save_iterations
                ]
            ):
                utils.print_rank_0("\n[ITER {}] Saving End2end".format(iteration))
                end2end_timers.stop()
                end2end_timers.print_time(log_file, iteration + args.bsz)

                if not args.do_not_save:
                    utils.print_rank_0("\n[ITER {}] Saving Gaussians".format(iteration))
                    log_file.write("[ITER {}] Saving Gaussians\n".format(iteration))

                    if args.save_tensors:
                        # Save as PyTorch tensors (.pt format) for faster loading
                        utils.print_rank_0(
                            "NOTE: Saving model as .pt files instead of .ply file."
                        )
                        scene.save_tensors(iteration)
                    else:
                        # Save as PLY point cloud (standard format)
                        scene.save(iteration)

                end2end_timers.start()

            # ------------------------------------------------------------------------
            # 2.10: Save training checkpoint (for resuming)
            # ------------------------------------------------------------------------
            if any(
                [
                    iteration <= checkpoint_iteration < iteration + args.bsz
                    for checkpoint_iteration in args.checkpoint_iterations
                ]
            ):
                end2end_timers.stop()
                utils.print_rank_0("\n[ITER {}] Saving Checkpoint".format(iteration))
                log_file.write("[ITER {}] Saving Checkpoint\n".format(iteration))

                save_folder = scene.model_path + "/checkpoints/" + str(iteration) + "/"
                os.makedirs(save_folder, exist_ok=True)
                torch.save(
                    (
                        gaussians.capture(),
                        iteration + args.bsz,
                    ),  # Model state + iteration number
                    save_folder + "/chkpnt.pth",
                )
                end2end_timers.start()

            # ------------------------------------------------------------------------
            # 2.11: Optimizer step (for non-overlapped strategies only)
            # ------------------------------------------------------------------------
            # Note: For clm_offload and naive_offload, optimizer step
            # is performed inside their respective engine implementations
            if (
                iteration < opt_args.iterations
                and not args.clm_offload
                and not args.naive_offload
            ):
                timers.start("optimizer_step")

                # Scale gradients by batch size (unless using gradient accumulation mode)
                torch.cuda.nvtx.range_push("scale grad")
                if args.lr_scale_mode != "accumu":
                    for param in gaussians.all_parameters():
                        if param.grad is not None:
                            param.grad /= args.bsz
                torch.cuda.nvtx.range_pop()

                # Apply optimizer update
                if not args.stop_update_param:
                    torch.cuda.nvtx.range_push("optimizer step")
                    if args.sparse_adam:
                        # Sparse Adam: only update parameters that received gradients
                        if args.naive_offload:
                            sparse_indices = (
                                torch.nonzero(visibility.squeeze())
                                .flatten()
                                .to(torch.int32)
                            )
                            sparse_indices = sparse_indices.to("cpu")
                            gaussians.optimizer.sparse_step(
                                sparse_indices=sparse_indices
                            )
                        elif args.clm_offload:
                            gaussians.optimizer.step(visibility=visibility)
                        elif args.no_offload:
                            gaussians.optimizer.step(visibility=visibility)
                        else:
                            raise ValueError("Invalid offload value")
                        del visibility
                    else:
                        # Dense Adam: update all parameters
                        gaussians.optimizer.step()
                    torch.cuda.nvtx.range_pop()

                # Clear gradients for next iteration
                torch.cuda.nvtx.range_push("zero_grad")
                gaussians.optimizer.zero_grad(set_to_none=True)
                torch.cuda.nvtx.range_pop()
                timers.stop("optimizer_step")
                utils.check_initial_gpu_memory_usage("after optimizer step")

                # Clear gradient buffer for offloading strategies
                if args.clm_offload:
                    timers.start("zero out grads")
                    gaussians.parameters_grad_buffer[:N, :].zero_()
                    timers.stop("zero out grads")

                if args.mcmc:
                    gaussians.add_noise_to_gs(last_xyz_lr)

        # ------------------------------------------------------------------------
        # 2.12: Iteration cleanup
        # ------------------------------------------------------------------------
        torch.cuda.synchronize()  # Ensure all GPU operations are complete

        if (
            mcmc_relocation_pending is not None
            and mcmc_relocation_done_time is None
        ):
            mcmc_relocation_done_reason, last_mcmc_stats = mcmc_relocation_pending
            mcmc_relocation_done_iteration = iteration
            mcmc_relocation_done_time = time.time() - throughput_measure_tic
            measure_start_batch_step = batch_step + 1
            measure_end_batch_step = batch_step + measure_epoch_batch_steps
            stats_suffix = ""
            if last_mcmc_stats is not None:
                stats_suffix = (
                    " relocated={relocated} added={added} total={total}".format(
                        **last_mcmc_stats
                    )
                )
            relocation_msg = (
                "[MEASURE] mcmc_relocation_done reason={} "
                "until_iter={} done_iteration={} relocation_time={:.3f}s "
                "reordering_time={:.3f}s measure_start_batch_step={} "
                "measure_end_batch_step={}{}".format(
                    mcmc_relocation_done_reason,
                    args.densify_until_iter,
                    mcmc_relocation_done_iteration,
                    mcmc_relocation_done_time,
                    reordering_time,
                    measure_start_batch_step,
                    measure_end_batch_step,
                    stats_suffix,
                )
            )
            utils.print_rank_0(relocation_msg)
            log_file.write(relocation_msg + "\n")
            log_file.flush()
        
        if local_tic is not None and batch_step == measure_end_batch_step:
            alloc_mem = torch.cuda.max_memory_allocated() / 1024**3
            res_mem = torch.cuda.max_memory_reserved() / 1024**3
            epoch_time = time.time() - local_tic
            stats = {
                "batch_step": batch_step,
                "iteration": iteration,
                "allocated_mem": alloc_mem,
                "reserved_mem": res_mem,
                "epoch_time": epoch_time,
                "ellipse_time": epoch_time,
                "relocation_time": mcmc_relocation_done_time,
                "reordering_time": reordering_time,
                "mcmc_relocation_done_reason": mcmc_relocation_done_reason,
                "mcmc_relocation_until_iter": args.densify_until_iter,
                "mcmc_relocation_done_iteration": mcmc_relocation_done_iteration,
                "epoch_size": measure_epoch_batch_steps,
                "num_GS": len(gaussians._xyz),
            }
            stats.update(
                {
                    "dataset_reordering": bool(args.dataset_reordering),
                    "reorder_method": (
                        args.reorder_method
                        if args.dataset_reordering
                        else (
                            "clm_dataloader_random"
                            if args.disable_clm_tsp
                            else "clm_tsp"
                        )
                    ),
                    "disable_clm_tsp": bool(args.disable_clm_tsp),
                    "reorder_window": int(args.reorder_window),
                    "reorder_cos_threshold": float(args.reorder_cos_threshold),
                    "reorder_overlap_min_ratio": float(args.reorder_overlap_min_ratio),
                }
            )
            for key, value in getattr(args, "reorder_order_stats", {}).items():
                if key == "method":
                    continue
                stats[f"reorder_{key}"] = value
            print("Step:", batch_step, stats)
            log_file.write(f"[MEASURE] Step: {batch_step} {stats}\n")
            summary_msg = (
                "[MEASURE] epoch_done epoch_time={:.3f}s "
                "relocation_time={} reordering_time={:.3f}s "
                "epoch_size={} num_GS={}".format(
                    epoch_time,
                    (
                        "None"
                        if mcmc_relocation_done_time is None
                        else f"{mcmc_relocation_done_time:.3f}s"
                    ),
                    reordering_time,
                    measure_epoch_batch_steps,
                    len(gaussians._xyz),
                )
            )
            utils.print_rank_0(summary_msg)
            log_file.write(summary_msg + "\n")
            with open(
                os.path.join(stats_dir, f"train_step{batch_step:04d}.json"),
                "w",
            ) as f:
                json.dump(stats, f)
            log_file.flush()
            measurement_finished = (
                measure_after_mcmc_relocation
                and not args.continue_after_measurement
            )

        # Release camera image memory
        for viewpoint_cam in batched_cameras:
            viewpoint_cam.original_image = None

        # End profiling range if active
        if args.nsys_profile:
            if (
                args.nsys_profile_start_iter
                <= iteration
                < args.nsys_profile_end_iter
                or args.nsys_profile_second_start_iter
                <= iteration
                < args.nsys_profile_second_end_iter
            ):
                nvtx.range_pop()  # breakdown/STEP
                nvtx.range_pop()

        # Print timing statistics
        if utils.check_enable_python_timer():
            timers.stop("[iteration end2end]")
            timers.printTimers(iteration, mode="sum")

        # Dump CUDA memory trace if enabled
        if args.trace_cuda_mem:
            if (iteration % args.log_interval) == 1 or (
                iteration % args.densification_interval
            ) == 0:
                dump_name = args.model_path + f"/trace_dump/iter={iteration}"
                torch.cuda.memory._dump_snapshot(filename=dump_name)
                torch.cuda.memory._record_memory_history(enabled=None)

        utils.memory_report("at the end of the iteration")
        log_file.flush()
        # p.step()
        if measurement_finished:
            break

    # ============================================================================
    # STAGE 3: POST-TRAINING CLEANUP AND REPORTING
    # ============================================================================

    # Clean up CUDA resources
    del comm_stream

    # Print final timing statistics
    if not measurement_finished and opt_args.iterations not in args.save_iterations:
        end2end_timers.print_time(log_file, opt_args.iterations)

    # Log peak memory usage
    log_file.write(
        "Max Memory usage: {} GB.\n".format(
            torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024
        )
    )
    with torch.no_grad():
        dead_gaussian_threshold = 1 / 255
        opacity = gaussians.get_opacity.squeeze(-1)
        active_gaussian_count = (opacity >= dead_gaussian_threshold).sum().item()
        total_gaussian_count = opacity.shape[0]
        dead_gaussian_count = total_gaussian_count - active_gaussian_count
    dead_gaussian_msg = (
        f"Dead Gaussians (opacity < 1/255): "
        f"{dead_gaussian_count}/{total_gaussian_count}"
    )
    utils.print_rank_0(dead_gaussian_msg)
    log_file.write(dead_gaussian_msg + "\n")

    # Close progress bar and clean up scene
    progress_bar.close()
    scene.clean_up()

    # Stop profiler if active
    if args.nsys_profile:
        torch.cuda.cudart().cudaProfilerStop()

    # Log CPU Adam trailing overhead statistics (if measured)
    if args.log_cpu_adam_trailing_overhead:
        # Calculate average overhead (excluding first 3 warmup iterations)
        average_cpu_adam_trailing_from_default_stream = args.cpu_adam_trailing_overhead[
            "from_default_stream"
        ] / (args.cpu_adam_trailing_overhead["step"] - 3)
        average_cpu_adam_trailing_from_comm_stream = args.cpu_adam_trailing_overhead[
            "from_comm_stream"
        ] / (args.cpu_adam_trailing_overhead["step"] - 3)

        # Trailing overhead: time spent waiting for CPU Adam to finish after GPU is done
        log_file.write(
            "CPU Adam trailing [from default stream]: {} ms.\n".format(
                average_cpu_adam_trailing_from_default_stream
            )
        )
        log_file.write(
            "CPU Adam trailing [from comm stream]: {} ms.\n".format(
                average_cpu_adam_trailing_from_comm_stream
            )
        )


def training_report(
    iteration, l1_loss, testing_iterations, scene: Scene, pipe_args, background
):
    args = utils.get_args()
    log_file = utils.get_log_file()
    # Report test and samples of training set
    while len(testing_iterations) > 0 and iteration > testing_iterations[0]:
        testing_iterations.pop(0)
    if len(testing_iterations) > 0 and utils.check_update_at_this_iter(
        iteration, utils.get_args().bsz, testing_iterations[0], 0
    ):
        evaluation_step = testing_iterations.pop(0)
        utils.print_rank_0("\n[ITER {}] Start Testing".format(iteration))
        lpips = build_lpips()
        
        test_cameras_info = scene.getTestCamerasInfo() or []
        train_cameras_info = scene.getTrainCamerasInfo() or []

        validation_configs = (
            {
                "name": "test",
                "cameras_info": test_cameras_info,
                "num_cameras": len(test_cameras_info),
            },
            {
                "name": "train",
                "cameras_info": train_cameras_info,
                "num_cameras": (
                    0
                    if len(train_cameras_info) == 0
                    else max(len(train_cameras_info) // args.llffhold, 1)
                ),
            },
        )

        # init workload division strategy
        for config in validation_configs:
            # Dataset is offloaded to disk
            l1_test = torch.scalar_tensor(0.0, device="cuda")
            psnr_test = torch.scalar_tensor(0.0, device="cuda")
            ssim_test = torch.scalar_tensor(0.0, device="cuda")
            lpips_test = torch.scalar_tensor(0.0, device="cuda")
            lpips.reset()

            # TODO: if not divisible by world size
            num_cameras = min(config["num_cameras"], args.max_num_images_to_evaluate)
            eval_dataset = OffloadSceneDataset(config["cameras_info"])
            # Init dataloader: num_workers = 0
            dataloader = DataLoader(
                eval_dataset,
                batch_size=1,
                # shuffle=True,
                num_workers=1,
                pin_memory=True,
                collate_fn=(lambda batch: batch),
            )
            dataloader_iter = iter(dataloader)

            for idx in range(1, num_cameras + 1, 1):
                num_camera_to_load = min(1, num_cameras - idx + 1)
                # FIXME: may have problems when bsz > 1
                try:
                    batched_cameras = next(dataloader_iter)
                except StopIteration:
                    dataloader_iter = iter(dataloader)
                    batched_cameras = next(dataloader_iter)
                # batched_cameras = eval_dataset.get_batched_cameras(
                #     num_camera_to_load
                # )
                # Load ground-truth images to GPU
                for camera in batched_cameras:
                    camera.original_image = camera.original_image_backup.cuda()

                batched_image = []
                for cam_id, camera in enumerate(batched_cameras):
                    # FIXME: quick workaround for verifying the correctness
                    camera.world_view_transform = camera.world_view_transform.cuda()
                    camera.full_proj_transform = camera.full_proj_transform.cuda()
                    camera.K = camera.create_k_on_gpu()
                    camera.camtoworlds = torch.inverse(
                        camera.world_view_transform.transpose(0, 1)
                    ).unsqueeze(0)

                    if args.naive_offload:
                        rendered_image = naive_offload_eval_one_cam(
                            camera=camera,
                            gaussians=scene.gaussians,
                            background=background,
                            scene=scene,
                        )
                        batched_image.append(rendered_image)

                    elif args.clm_offload:
                        rendered_image = clm_offload_eval_one_cam(
                            camera=camera,
                            gaussians=scene.gaussians,
                            background=background,
                            scene=scene,
                        )
                        batched_image.append(rendered_image)

                    elif args.no_offload:
                        rendered_image, _, _, _ = baseline_accumGrads_micro_step(
                            means3D=scene.gaussians.get_xyz,
                            opacities=scene.gaussians.get_opacity,
                            scales=scene.gaussians.get_scaling,
                            rotations=scene.gaussians.get_rotation,
                            shs=scene.gaussians.get_features,
                            sh_degree=scene.gaussians.active_sh_degree,
                            camera=camera,
                            background=background,
                            mode="eval",
                        )
                        batched_image.append(rendered_image)
                    else:
                        raise ValueError("Invalid offload value")

                for camera_id, (image, gt_camera) in enumerate(
                    zip(batched_image, batched_cameras)
                ):
                    if (
                        image is None or len(image.shape) == 0
                    ):  # The image is not rendered locally.
                        image = torch.zeros(
                            gt_camera.original_image.shape,
                            device="cuda",
                            dtype=torch.float32,
                        )

                    image = torch.clamp(image, 0.0, 1.0)
                    gt_image = torch.clamp(gt_camera.original_image / 255.0, 0.0, 1.0)

                    if idx + camera_id < num_cameras + 1:
                        l1_test += l1_loss(image, gt_image).mean().double().item()
                        psnr_test += psnr(image, gt_image).mean().double().item()
                        ssim_test += ssim(image.unsqueeze(0), gt_image.unsqueeze(0)).mean().double().item()
                        lpips_test += lpips(image.unsqueeze(0), gt_image.unsqueeze(0)).mean().double().item()

                    # Save rendered and ground-truth images
                    if idx < args.num_save_images_during_eval:
                        # Create output directories for train/test
                        save_dir = os.path.join(args.model_path, config["name"])
                        os.makedirs(save_dir, exist_ok=True)

                        # Get the original image name (without extension)
                        img_name = gt_camera.image_name.replace("/", "_")

                        # Create filenames: {iteration}_{original_name}_render.png and {iteration}_{original_name}_gt.png
                        render_filename = f"{iteration:06d}_{img_name}_render.png"
                        gt_filename = f"{iteration:06d}_{img_name}_gt.png"

                        # Save rendered image
                        torchvision.utils.save_image(
                            image, os.path.join(save_dir, render_filename)
                        )

                        # Save ground-truth image
                        torchvision.utils.save_image(
                            gt_image, os.path.join(save_dir, gt_filename)
                        )

                    gt_camera.original_image = None

            psnr_test /= num_cameras
            l1_test /= num_cameras
            ssim_test /= num_cameras
            lpips_test /= num_cameras
            utils.print_rank_0(
                "\n[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {} LPIPS {}".format(
                    iteration, config["name"], l1_test, psnr_test, ssim_test, lpips_test
                )
            )
            log_file.write(
                "[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {} LPIPS {}\n".format(
                    iteration, config["name"], l1_test, psnr_test, ssim_test, lpips_test
                )
            )
            stats_dir = os.path.join(args.model_path, "stats")
            os.makedirs(stats_dir, exist_ok=True)
            eval_stats = {
                "iteration": int(iteration),
                "evaluation_step": int(evaluation_step),
                "split": config["name"],
                "num_cameras": int(num_cameras),
                "l1": float(l1_test),
                "psnr": float(psnr_test),
                "ssim": float(ssim_test),
                "lpips": float(lpips_test),
                "dataset_reordering": bool(args.dataset_reordering),
                "reorder_method": (
                    args.reorder_method
                    if args.dataset_reordering
                    else (
                        "clm_dataloader_random"
                        if args.disable_clm_tsp
                        else "clm_tsp"
                    )
                ),
                "disable_clm_tsp": bool(args.disable_clm_tsp),
                "reorder_window": int(args.reorder_window),
                "reorder_cos_threshold": float(args.reorder_cos_threshold),
                "reorder_overlap_min_ratio": float(args.reorder_overlap_min_ratio),
            }
            for key, value in getattr(args, "reorder_order_stats", {}).items():
                if key == "method":
                    continue
                eval_stats[f"reorder_{key}"] = value
            with open(
                os.path.join(
                    stats_dir, f"eval_{config['name']}_iter{iteration:06d}.json"
                ),
                "w",
            ) as f:
                json.dump(eval_stats, f)
            # The batch starts at `iteration`; the launcher/collector identify
            # evaluations by the requested step, which can be inside the batch.
            with open(
                os.path.join(stats_dir, f"{config['name']}_step{evaluation_step}.json"),
                "w",
            ) as f:
                json.dump(eval_stats, f)
            log_file.flush()

        torch.cuda.empty_cache()


if __name__ == "__main__":
    # Set up command line argument parser
    preset_name, argv = resolve_train_preset(sys.argv[1:])

    parser = ArgumentParser(
        description="Training script parameters",
        epilog=(
            "Preset usage:\n"
            "  python train.py rubble\n"
            "  python train.py building --model_path ./results/test\n\n"
            "Available presets:\n"
            f"{format_train_presets()}"
        ),
        formatter_class=RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--preset",
        default=preset_name,
        choices=sorted(TRAIN_PRESETS),
        help="Apply dataset defaults. Also supported as the first positional argument.",
    )
    parser.add_argument(
        "--list_presets",
        action="store_true",
        help="Print available dataset presets and exit.",
    )
    ap = AuxiliaryParams(parser)
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    bench_p = BenchmarkParams(parser)
    debug_p = DebugParams(parser)
    if preset_name is not None:
        parser.set_defaults(**TRAIN_PRESETS[preset_name], preset=preset_name)
    args = parser.parse_args(argv)

    if args.list_presets:
        print(format_train_presets())
        sys.exit(0)

    # Allow explicit offload flags to override the preset's default offload mode.
    if args.no_offload:
        args.naive_offload = False
        args.clm_offload = False
    elif args.naive_offload:
        args.no_offload = False
        args.clm_offload = False
    elif args.clm_offload:
        args.no_offload = False
        args.naive_offload = False

    ## Prepare arguments.
    # Check arguments
    init_args(args)

    args = utils.get_args()

    # create log folder
    os.makedirs(args.log_folder, exist_ok=True)
    os.makedirs(args.model_path, exist_ok=True)
    with open(args.log_folder + "/args.json", "w") as f:
        json.dump(vars(args), f)

    # create cuda trace dump folder
    if args.trace_cuda_mem:
        os.makedirs(os.path.join(args.model_path, "trace_dump"))

    # Initialize system state (RNG)
    safe_state(args.quiet, args.seed)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # Initialize log file and print all args
    log_file = open(
        args.log_folder + "/python.log",
        "a" if args.auto_start_checkpoint else "w",
    )
    utils.set_log_file(log_file)
    print_all_args(args, log_file)

    p = psutil.Process()
    log_file.write(
        f"Initial pinned memory: {p.memory_info().shared / 1024 / 1024 / 1024} GB\n"
    )

    training(lp.extract(args), op.extract(args), pp.extract(args), args, log_file)

    # All done
    utils.print_rank_0("\nTraining complete.")

# clm_offload, naive_offload, no_offload
