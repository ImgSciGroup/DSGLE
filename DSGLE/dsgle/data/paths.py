"""Standard-library-only pairing and split discovery helpers."""

import glob
import os
import random
import re

CLOUD_COVER_ORDER = ["0-20%", "20%-40%", "40%-60%", "60%-80%", "80%-100%"]


def _pairing_id(path):
    """Return the shared sample id across cloudy/SAR/target filenames.

    Example:
    ROIs1158_spring_s2_cloudy_1_p100.tif -> ROIs1158_spring_p100
    ROIs1158_spring_s1_1_p100.tif        -> ROIs1158_spring_p100
    ROIs1158_spring_s2_1_p100.tif        -> ROIs1158_spring_p100
    """
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = re.sub(r"_s2_cloudy_\d+_", "_", stem)
    stem = re.sub(r"_s1_\d+_", "_", stem)
    stem = re.sub(r"_s2_\d+_", "_", stem)
    return stem


def _path_map_by_stem(paths, name):
    path_map = {}
    duplicates = []
    for path in paths:
        stem = _pairing_id(path)
        if stem in path_map:
            duplicates.append(stem)
        path_map[stem] = path
    if duplicates:
        raise ValueError(f"Duplicate {name} file ids found: {duplicates[:10]}")
    return path_map


def build_paired_paths(cloudy_dir, sar_dir, target_dir):
    cloudy_map = _path_map_by_stem(sorted(glob.glob(os.path.join(cloudy_dir, "*.tif"))), "cloudy")
    sar_map = _path_map_by_stem(sorted(glob.glob(os.path.join(sar_dir, "*.tif"))), "SAR")
    target_map = _path_map_by_stem(sorted(glob.glob(os.path.join(target_dir, "*.tif"))), "target")

    common_ids = sorted(set(cloudy_map) & set(sar_map) & set(target_map))
    if not common_ids:
        raise ValueError("No paired files found by exact filename stem. "
                         "Please make cloudy/SAR/target filenames share the same id before .tif.")

    missing_sar = sorted(set(cloudy_map) - set(sar_map))
    missing_target = sorted(set(cloudy_map) - set(target_map))
    extra_sar = sorted(set(sar_map) - set(cloudy_map))
    extra_target = sorted(set(target_map) - set(cloudy_map))
    if missing_sar or missing_target or extra_sar or extra_target:
        print(
            "[WARN] File pairing is not complete. "
            f"paired={len(common_ids)}, "
            f"cloudy_without_sar={len(missing_sar)}, cloudy_without_target={len(missing_target)}, "
            f"sar_without_cloudy={len(extra_sar)}, target_without_cloudy={len(extra_target)}",
            flush=True)
        if missing_sar:
            print(f"[WARN] First cloudy_without_sar ids: {missing_sar[:5]}", flush=True)
        if missing_target:
            print(f"[WARN] First cloudy_without_target ids: {missing_target[:5]}", flush=True)

    cloudy_paths = [cloudy_map[file_id] for file_id in common_ids]
    sar_paths = [sar_map[file_id] for file_id in common_ids]
    target_paths = [target_map[file_id] for file_id in common_ids]
    return cloudy_paths, sar_paths, target_paths


def build_recursive_paired_paths(data_root):
    """Recursively pair Data/cloud, Data/S1, Data/S2 images across all subfolders."""
    cloudy_dir = os.path.join(data_root, "cloud")
    sar_dir = os.path.join(data_root, "S1")
    target_dir = os.path.join(data_root, "S2")

    cloudy_paths = sorted(glob.glob(os.path.join(cloudy_dir, "*", "*.tif")))
    sar_paths = sorted(glob.glob(os.path.join(sar_dir, "*", "*.tif")))
    target_paths = sorted(glob.glob(os.path.join(target_dir, "*", "*.tif")))

    cloudy_map = _path_map_by_stem(cloudy_paths, "cloudy")
    sar_map = _path_map_by_stem(sar_paths, "SAR")
    target_map = _path_map_by_stem(target_paths, "target")

    common_ids = sorted(set(cloudy_map) & set(sar_map) & set(target_map))
    if not common_ids:
        raise ValueError("No paired files found under Data/cloud, Data/S1 and Data/S2. "
                         "Please check filename pairing.")

    missing_sar = sorted(set(cloudy_map) - set(sar_map))
    missing_target = sorted(set(cloudy_map) - set(target_map))
    extra_sar = sorted(set(sar_map) - set(cloudy_map))
    extra_target = sorted(set(target_map) - set(cloudy_map))
    if missing_sar or missing_target or extra_sar or extra_target:
        print(
            "[WARN] Recursive file pairing is not complete. "
            f"paired={len(common_ids)}, "
            f"cloudy_without_sar={len(missing_sar)}, cloudy_without_target={len(missing_target)}, "
            f"sar_without_cloudy={len(extra_sar)}, target_without_cloudy={len(extra_target)}",
            flush=True,
        )
        if missing_sar:
            print(f"[WARN] First cloudy_without_sar ids: {missing_sar[:5]}", flush=True)
        if missing_target:
            print(f"[WARN] First cloudy_without_target ids: {missing_target[:5]}", flush=True)

    cloudy = [cloudy_map[file_id] for file_id in common_ids]
    sar = [sar_map[file_id] for file_id in common_ids]
    target = [target_map[file_id] for file_id in common_ids]
    return cloudy, sar, target


def split_paired_paths(cloudy_paths, sar_paths, target_paths, seed=42):
    """Split paired paths into train/val/test with an 8:1:1 ratio."""
    assert len(cloudy_paths) == len(sar_paths) == len(target_paths), \
        f"Path count mismatch: cloudy={len(cloudy_paths)}, sar={len(sar_paths)}, target={len(target_paths)}"

    indices = list(range(len(cloudy_paths)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    train_split = int(len(indices) * 0.8)
    val_split = int(len(indices) * 0.9)

    def take(paths, selected):
        return [paths[i] for i in selected]

    train_idx = indices[:train_split]
    val_idx = indices[train_split:val_split]
    test_idx = indices[val_split:]

    return {
        "train": (take(cloudy_paths, train_idx), take(sar_paths,
                                                      train_idx), take(target_paths, train_idx)),
        "val": (take(cloudy_paths, val_idx), take(sar_paths, val_idx), take(target_paths, val_idx)),
        "test": (take(cloudy_paths, test_idx), take(sar_paths,
                                                    test_idx), take(target_paths, test_idx)),
    }


def build_data_splits(data_root, seed=42):
    cloudy_paths, sar_paths, target_paths = build_recursive_paired_paths(data_root)
    print(f"Paired files: {len(cloudy_paths)}", flush=True)
    return split_paired_paths(cloudy_paths, sar_paths, target_paths, seed=seed)


def split_paired_paths_in_order(cloudy_paths, sar_paths, target_paths):
    """Split already-sorted paired paths into train/val/test with an 8:1:1 ratio."""
    assert len(cloudy_paths) == len(sar_paths) == len(target_paths), \
        f"Path count mismatch: cloudy={len(cloudy_paths)}, sar={len(sar_paths)}, target={len(target_paths)}"

    n = len(cloudy_paths)
    train_split = int(n * 0.8)
    val_split = int(n * 0.9)

    return {
        "train": (
            cloudy_paths[:train_split],
            sar_paths[:train_split],
            target_paths[:train_split],
        ),
        "val": (
            cloudy_paths[train_split:val_split],
            sar_paths[train_split:val_split],
            target_paths[train_split:val_split],
        ),
        "test": (
            cloudy_paths[val_split:],
            sar_paths[val_split:],
            target_paths[val_split:],
        ),
    }


def build_group_ordered_data_splits(data_root, group_ids=("1", "3", "4", "8")):
    """Split each Data group independently in sorted order, then merge splits.

    For each group id, this uses:
        Data/cloud/s2_cloudy_{id}
        Data/S1/s1_{id}
        Data/S2/s2_{id}

    Each group is split by sorted filename order with an 8:1:1 ratio. The final
    train/val/test sets are the concatenation of the corresponding split from
    every group.
    """
    merged = {
        "train": ([], [], []),
        "val": ([], [], []),
        "test": ([], [], []),
    }

    total_pairs = 0
    for group_id in group_ids:
        cloudy_dir = os.path.join(data_root, "cloud", f"s2_cloudy_{group_id}")
        sar_dir = os.path.join(data_root, "S1", f"s1_{group_id}")
        target_dir = os.path.join(data_root, "S2", f"s2_{group_id}")

        cloudy_paths, sar_paths, target_paths = build_paired_paths(cloudy_dir, sar_dir, target_dir)
        group_splits = split_paired_paths_in_order(cloudy_paths, sar_paths, target_paths)
        total_pairs += len(cloudy_paths)

        print(
            f"Group {group_id}: total={len(cloudy_paths)}, "
            f"train={len(group_splits['train'][0])}, "
            f"val={len(group_splits['val'][0])}, "
            f"test={len(group_splits['test'][0])}",
            flush=True,
        )

        for split_name in ("train", "val", "test"):
            for i in range(3):
                merged[split_name][i].extend(group_splits[split_name][i])

    print(f"Paired files: {total_pairs}", flush=True)
    return merged


def _read_split_filelist(filelist_path):
    with open(filelist_path, "r", encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]
    if not names:
        raise ValueError(f"Empty split file: {filelist_path}")
    return names


def _resolve_modality_dir(parent_dir, *names):
    for name in names:
        path = os.path.join(parent_dir, name)
        if os.path.isdir(path):
            return path
    raise FileNotFoundError(
        f"Required modality directory not found under {parent_dir}. Tried: {', '.join(names)}")


def _sar_name_from_cloud_name(cloud_name):
    return cloud_name.replace("_s2_cloudy_", "_s1_")


def _target_name_from_cloud_name_in_dir(target_dir, cloud_name):
    same_name = os.path.join(target_dir, cloud_name)
    if os.path.exists(same_name):
        return cloud_name

    s2_name = cloud_name.replace("_s2_cloudy_", "_s2_")
    if os.path.exists(os.path.join(target_dir, s2_name)):
        return s2_name

    raise FileNotFoundError(
        f"Target file not found for {cloud_name}. Tried {cloud_name} and {s2_name} in {target_dir}")


def _target_name_from_cloud_name(split_dir, cloud_name):
    target_dir = _resolve_modality_dir(split_dir, "S2", "s2")
    return _target_name_from_cloud_name_in_dir(target_dir, cloud_name)


def _is_cloud_cover_split(split_dir):
    return all(
        os.path.isdir(os.path.join(split_dir, cloud_cover, "cloud"))
        for cloud_cover in CLOUD_COVER_ORDER)


def build_cloud_cover_split_paths(split_dir, split_name):
    cloudy_paths, sar_paths, target_paths = [], [], []
    missing = []

    for cloud_cover in CLOUD_COVER_ORDER:
        bin_dir = os.path.join(split_dir, cloud_cover)
        cloud_dir = _resolve_modality_dir(bin_dir, "cloud")
        sar_dir = _resolve_modality_dir(bin_dir, "S1", "s1")
        target_dir = _resolve_modality_dir(bin_dir, "S2", "s2")

        cloud_names = sorted(name for name in os.listdir(cloud_dir)
                             if name.lower().endswith((".tif", ".tiff")))
        if not cloud_names:
            raise ValueError(f"{split_name}/{cloud_cover}: no tif files found in {cloud_dir}")

        for cloud_name in cloud_names:
            cloud_path = os.path.join(cloud_dir, cloud_name)
            sar_path = os.path.join(sar_dir, _sar_name_from_cloud_name(cloud_name))
            target_path = os.path.join(target_dir,
                                       _target_name_from_cloud_name_in_dir(target_dir, cloud_name))

            if not os.path.exists(sar_path):
                missing.append(sar_path)
            if not os.path.exists(target_path):
                missing.append(target_path)

            cloudy_paths.append(cloud_path)
            sar_paths.append(sar_path)
            target_paths.append(target_path)

        print(f"{split_name}/{cloud_cover}: {len(cloud_names)} paired candidates", flush=True)

    if missing:
        raise FileNotFoundError(
            f"{split_name}: missing {len(missing)} paired files. First examples: {missing[:10]}")
    if not cloudy_paths:
        raise ValueError(f"{split_name}: no paired files found under {split_dir}")

    return cloudy_paths, sar_paths, target_paths


def build_dataset_split_paths(dataset_root, split_name):
    """Build paired cloudy/SAR/target paths from dataset/{split}/cloud,S1,S2.

    The filelist uses cloudy optical filenames. SAR filenames are converted by:
    *_s2_cloudy_* -> *_s1_*.
    Target files are matched by the same name first, then *_s2_* fallback.
    """
    split_dir = os.path.join(dataset_root, split_name)
    if _is_cloud_cover_split(split_dir):
        return build_cloud_cover_split_paths(split_dir, split_name)

    filelist_path = os.path.join(dataset_root, f"{split_name}_set.txt")
    cloud_dir = _resolve_modality_dir(split_dir, "cloud")
    sar_dir = _resolve_modality_dir(split_dir, "S1", "s1")
    target_dir = _resolve_modality_dir(split_dir, "S2", "s2")

    if os.path.exists(filelist_path):
        cloud_names = _read_split_filelist(filelist_path)
    else:
        cloud_names = sorted(name for name in os.listdir(cloud_dir)
                             if name.lower().endswith((".tif", ".tiff")))
        if not cloud_names:
            raise ValueError(f"{split_name}: no tif files found in {cloud_dir}")

    cloudy_paths, sar_paths, target_paths = [], [], []
    missing = []

    for cloud_name in cloud_names:
        cloud_path = os.path.join(cloud_dir, cloud_name)
        sar_name = _sar_name_from_cloud_name(cloud_name)
        sar_path = os.path.join(sar_dir, sar_name)
        target_name = _target_name_from_cloud_name_in_dir(target_dir, cloud_name)
        target_path = os.path.join(target_dir, target_name)

        if not os.path.exists(cloud_path):
            missing.append(cloud_path)
        if not os.path.exists(sar_path):
            missing.append(sar_path)
        if not os.path.exists(target_path):
            missing.append(target_path)

        cloudy_paths.append(cloud_path)
        sar_paths.append(sar_path)
        target_paths.append(target_path)

    if missing:
        raise FileNotFoundError(
            f"{split_name}: missing {len(missing)} files. First examples: {missing[:10]}")

    return cloudy_paths, sar_paths, target_paths


def build_cloud_cover_test_paths(test_sr_root):
    cloud_cover_order = ["0-20%", "20%-40%", "40%-60%", "60%-80%", "80%-100%"]
    grouped_paths = []

    for cloud_cover in cloud_cover_order:
        bin_dir = os.path.join(test_sr_root, cloud_cover)
        if not os.path.isdir(bin_dir):
            continue

        cloud_dir = _resolve_modality_dir(bin_dir, "cloud")
        sar_dir = _resolve_modality_dir(bin_dir, "S1", "s1")
        target_dir = _resolve_modality_dir(bin_dir, "S2", "s2")

        cloud_names = sorted(name for name in os.listdir(cloud_dir)
                             if name.lower().endswith((".tif", ".tiff")))
        if not cloud_names:
            print(f"Warning: no tif files found in {cloud_dir}")
            continue

        missing = []
        cloudy_paths, sar_paths, target_paths = [], [], []
        for cloud_name in cloud_names:
            cloudy_path = os.path.join(cloud_dir, cloud_name)
            sar_path = os.path.join(sar_dir, _sar_name_from_cloud_name(cloud_name))
            target_path = os.path.join(target_dir,
                                       _target_name_from_cloud_name(bin_dir, cloud_name))

            if not os.path.exists(sar_path):
                missing.append(sar_path)
            if not os.path.exists(target_path):
                missing.append(target_path)

            cloudy_paths.append(cloudy_path)
            sar_paths.append(sar_path)
            target_paths.append(target_path)

        if missing:
            raise FileNotFoundError(
                f"{cloud_cover}: missing {len(missing)} paired files. First examples: {missing[:10]}"
            )

        grouped_paths.append((cloud_cover, cloudy_paths, sar_paths, target_paths))

    if not grouped_paths:
        raise ValueError(f"No cloud-cover test groups found under {test_sr_root}")

    return grouped_paths
