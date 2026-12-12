import os
import sys
import json
import copy
from pathlib import Path
from fractions import Fraction

if __package__ in (None, ""):
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from continuloc.engine.compat_runtime import preload_conda_libstdcpp

preload_conda_libstdcpp()

os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = pow(2,40).__str__()
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # Disable the limit.
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import random
import  torchvision.transforms as T

from continuloc.geometry.image_transforms import mk_pil_transform,mk_tensor_transform
from continuloc.geometry.parameterized_transforms import mk_pil_transform_with_params, apply_augment_to_coords
from continuloc.geometry.batch_rotation import batch_rotate_images_per_sample
from continuloc.config.data import resolve_filter_scale_before_edge


# ------------------------------------------------------------------
# deug
# ------------------------------------------------------------------
def debug_plot_scale_hist(
        satimgsize_scale_to_ref_m,
        aff2d_corrected_mask,
        lower_bound,  # Consider requiring an explicit value to prevent accidental use of the default.
        upper_bound,  # Consider removing the default value.
        lower_label="lower",  # Lower-bound label
        upper_label="upper",  # Upper-bound label
        title=None,
        save_path=None,
):
    import matplotlib.pyplot as plt
    import numpy as np  # Ensure NumPy is imported.

    plt.figure(figsize=(6, 4))

    # Plot the histogram.
    plt.hist(satimgsize_scale_to_ref_m, bins=80, alpha=0.6, label="all")
    plt.hist(satimgsize_scale_to_ref_m[aff2d_corrected_mask], bins=80, alpha=0.6, label="aff2d_corrected")

    # Draw the lower bound with its label and value.
    if lower_bound is not None:
        plt.axvline(
            lower_bound,
            color="r",
            linestyle="--",
            linewidth=1,
            label=f"{lower_label} ({lower_bound:.2f})"  # Show both the label and numeric value.
        )

    # Draw the upper bound with its label and value.
    if upper_bound is not None:
        plt.axvline(
            upper_bound,
            color="g",
            linestyle="--",
            linewidth=1,
            label=f"{upper_label} ({upper_bound:.2f})"  # Show both the label and numeric value.
        )

    plt.title(title or "satimgsize_scale_to_ref_m")
    plt.xlabel("scale (ref_m)")
    plt.ylabel("count")
    plt.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()

# ------------------------------------------------------------------
# tools be used by dataset
# ------------------------------------------------------------------
def get_valid_range_mad(data, thresh=3.5):
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    # Multiply by 1.4826 to approximate standard deviation for normally distributed data.
    # For denoising, mad * thresh can also be used directly; normalization follows below.
    modified_z_score = 0.6745 * (data - median) / mad

    mask = np.abs(modified_z_score) <= thresh
    # Return the filtered data extrema or the theoretical bounds.
    valid_data = data[mask]
    return valid_data.min(), valid_data.max()

def get_valid_range_iqr(data, k=1.5):
    q1 = np.percentile(data, 25)
    q3 = np.percentile(data, 75)
    iqr = q3 - q1
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    return lower, upper

def _series_to_bool_numpy(series):
    if pd.api.types.is_bool_dtype(series):
        return series.to_numpy(dtype=bool, copy=False)

    normalized = series.fillna("").astype(str).str.strip().str.lower()
    true_values = {"1", "true", "t", "yes", "y"}
    false_values = {"0", "false", "f", "no", "n", "", "nan", "none", "null"}
    invalid_mask = ~normalized.isin(true_values | false_values)
    if invalid_mask.any():
        invalid_values = sorted(set(normalized[invalid_mask].tolist()))
        raise ValueError(f"Boolean column contains unsupported values: {invalid_values}")
    return normalized.isin(true_values).to_numpy(dtype=bool)

def _infer_split_suffix(train_ratio):
    train_ratio = float(train_ratio)
    test_ratio = 1.0 - train_ratio

    train_digit = int(round(train_ratio * 10))
    test_digit = int(round(test_ratio * 10))
    if (
        abs(train_ratio * 10 - train_digit) < 1e-8
        and abs(test_ratio * 10 - test_digit) < 1e-8
        and 0 <= train_digit <= 9
        and 0 <= test_digit <= 9
    ):
        return f"{train_digit}{test_digit}"

    return f"{int(round(train_ratio * 100)):02d}"

def _build_split_column_name(split_mode, train_ratio):
    split_mode = str(split_mode).strip().lower()
    if split_mode not in ("segment", "interval", "random"):
        raise ValueError(f"Unsupported split_mode for split column naming: {split_mode!r}")
    return f"split_{split_mode}{_infer_split_suffix(train_ratio)}"

def _resolve_split_column(df, split_mode, train_ratio):
    column_name = _build_split_column_name(split_mode, train_ratio)
    if column_name not in df.columns:
        return {
            "has_split_column": False,
            "column_name": column_name,
            "split_labels": None,
            "selected_mask": None,
            "train_mask": None,
            "test_mask": None,
        }

    split_labels = df[column_name].fillna("").astype(str).str.strip().str.lower()
    split_labels = split_labels.replace({"nan": "", "none": "", "null": ""})
    split_labels = split_labels.replace({"validation": "val"})
    valid_values = {"", "train", "val", "test"}
    invalid_mask = ~split_labels.isin(valid_values)
    if invalid_mask.any():
        invalid_values = sorted(set(split_labels[invalid_mask].tolist()))
        raise ValueError(
            f"Split column '{column_name}' contains unsupported values: {invalid_values}. "
            "Only 'train', 'val', 'test', or empty values are allowed."
        )

    train_mask = (split_labels == "train").to_numpy(dtype=bool)
    test_mask = (split_labels == "test").to_numpy(dtype=bool)
    # Samples selected for this experiment; this is not a quality-validity mask.
    selected_mask = train_mask | test_mask | (split_labels == "val").to_numpy(dtype=bool)
    if int(train_mask.sum()) == 0 or int(test_mask.sum()) == 0:
        raise ValueError(
            f"Split column '{column_name}' must contain at least one 'train' and one 'test' sample."
        )

    return {
        "has_split_column": True,
        "column_name": column_name,
        "split_labels": split_labels.to_numpy(dtype=object),
        "selected_mask": selected_mask,
        "train_mask": train_mask,
        "test_mask": test_mask,
    }

def _check_scale_values(uav_h_cover_m, valid_mask):
    """Validate physical scales and report MAD outliers without selecting samples."""
    values = np.asarray(uav_h_cover_m, dtype=float)
    valid_mask = np.asarray(valid_mask, dtype=bool)
    if not valid_mask.any():
        raise ValueError("No quality-valid samples remain.")
    invalid = valid_mask & (~np.isfinite(values) | (values <= 0))
    if invalid.any():
        raise ValueError(
            "h_cover_m must be finite and positive for quality-valid samples; "
            f"CSV row indices: {np.flatnonzero(invalid).tolist()}"
        )
    source = values[valid_mask]
    median = np.median(source)
    mad = np.median(np.abs(source - median))
    scores = np.full(values.shape, np.nan, dtype=float)
    if mad > 0:
        scores[valid_mask] = 0.6745 * (source - median) / mad
    else:
        # With zero MAD there is no finite standardization for unequal values.
        delta = source - median
        scores[valid_mask] = np.where(delta == 0, 0.0, np.where(delta > 0, np.inf, -np.inf))
    return {
        "modified_z": scores,
        "mad": float(mad),
        "mad_outlier_mask": valid_mask & (np.abs(scores) > 3.5),
    }


def _compute_scale_ref_from_mask(uav_h_cover_m, aff2d_corrected_mask, selected_mask, scale_ref_m=None):
    selected_mask = np.asarray(selected_mask, dtype=bool)
    if not selected_mask.any():
        raise ValueError("Cannot infer scale_ref_m from an empty selected sample set.")
    if np.any(selected_mask & ~np.asarray(aff2d_corrected_mask, dtype=bool)):
        raise ValueError("Selected samples must pass aff2d_corrected quality filtering.")
    source = np.asarray(uav_h_cover_m, dtype=float)[selected_mask]
    if not np.all(np.isfinite(source) & (source > 0)):
        raise ValueError("Selected h_cover_m values must be finite and positive.")
    resolved = float(scale_ref_m) if scale_ref_m is not None else float((source.mean() // 10 + 1) * 10)
    if not np.isfinite(resolved) or resolved <= 0:
        raise ValueError("scale_ref_m must be finite and positive.")
    return resolved


def _filter_scale_samples(heights, corrected, geo_res_m, dataset_name,
                          scale_ref_m, enable_scale_filter, scale_filter_mode):
    """Compute optional scale filtering using exactly the supplied baseline mask."""
    diagnostics = _check_scale_values(heights, corrected)
    valid_mask = corrected.copy()
    if scale_filter_mode in {"percentile", "mad"}:
        source = heights[corrected]
        if scale_filter_mode == "percentile":
            # Historical Wingtra branch: strict P2/P99, fixed 200 m reference.
            lower, upper = np.percentile(source, [2, 99])
            valid_mask &= (heights > lower) & (heights < upper)
            scale_ref_m = 200.0
        else:
            # master generic branch used by scene names zurich/zuchwil.
            # Compute reference BEFORE rejection, preserving historical normalization.
            scale_ref_m = _compute_scale_ref_from_mask(heights, corrected, corrected, scale_ref_m)
            normalized = source / scale_ref_m
            median = float(np.median(normalized))
            mad = float(np.median(np.abs(normalized - median)))
            values = heights / scale_ref_m
            if mad <= np.finfo(np.float64).eps:
                valid_mask &= np.isclose(values, median, rtol=1e-6, atol=1e-8)
            else:
                lower, upper = get_valid_range_mad(normalized)
                # Keep observed endpoints, as master does.
                values = (heights / geo_res_m) * geo_res_m / scale_ref_m
                valid_mask &= (values >= lower) & (values <= upper)
    elif scale_filter_mode is None and enable_scale_filter:
        if diagnostics["mad"] == 0 and "wingtra" not in str(dataset_name).lower():
            raise ValueError("Legacy scale filtering is undefined for zero MAD; disable it.")
        legacy = _compute_legacy_scale_mask(
            heights, corrected, geo_res_m, dataset_name, scale_ref_m=scale_ref_m)
        valid_mask &= legacy["scale_mask"]
        scale_ref_m = legacy["scale_ref_m"]
    if not valid_mask.any():
        raise ValueError("No samples remain after scale filtering.")
    return valid_mask, scale_ref_m, diagnostics


def _resolve_json_sample_selection(df, split_mode, geo_res_m, scene_name,
                                   scale_ref_m, enable_scale_filter, scale_filter_mode,
                                   p_split_json, p_uav_geocsv, enable_edge_filter, split_profile):
    """Select a frozen filter profile and its labels without rerunning filters."""
    from continuloc.datasets.fixed_splits import read_fixed_split
    if split_profile is None and scale_filter_mode is None and enable_scale_filter:
        raise ValueError('Fixed JSON requires explicit scale_filter_mode')
    split_info = read_fixed_split(df, p_split_json, p_uav_geocsv, scene_name, split_mode,
                                  enable_edge_filter, scale_filter_mode, split_profile)
    reference = split_info['scale_ref_m']
    if scale_ref_m is not None and not np.isclose(scale_ref_m, reference):
        raise ValueError('scale_ref_m does not match the fixed JSON profile')
    return dict(valid_mask=split_info['selected_mask'], selected_mask=split_info['selected_mask'],
                scale_ref_m=reference, diagnostics=split_info['diagnostics'],
                filter_profile=split_info['filter_profile'],
                manual_filter_mask=split_info['manual_filter_mask'], split_info=split_info)


def _satellite_edge_mask(df, baseline, context):
    """Apply the conservative satellite margin to the supplied sample set."""
    from continuloc.datasets.transform_raster_rcs import georc_to_raster_rc
    epsg = getattr(context, 'geo_rc_epsg_code', None)
    if epsg is None:
        candidates = [column[len('geo_row_proj'):] for column in df.columns
                      if column.startswith('geo_row_proj') and
                      'geo_col_proj'+column[len('geo_row_proj'):] in df.columns]
        target = str(context.epsg_code)
        if target in candidates:
            epsg = target
        elif len(candidates) == 1:
            epsg = candidates[0]
        else:
            raise ValueError('Specify geo_rc_epsg_code for satellite edge filtering')
    rows, cols = georc_to_raster_rc(
        df[f'geo_row_proj{epsg}'].to_numpy(), df[f'geo_col_proj{epsg}'].to_numpy(),
        int(epsg), context.epsg_code, context.geo_transform)
    # Match the old UAV normalized-coordinate float32 comparisons exactly.
    nr = (rows/context.satmap_hw_max).astype(np.float32)
    nc = (cols/context.satmap_hw_max).astype(np.float32)
    edge = float(np.asarray(df['h_cover_m'])[baseline].max()/context.geo_res_m + 224)
    nr_range = [edge/context.satmap_hw_max, (context.satmap_h-edge)/context.satmap_hw_max]
    nc_range = [edge/context.satmap_hw_max, (context.satmap_w-edge)/context.satmap_hw_max]
    mask = baseline & (nr >= nr_range[0]-1e-6) & (nr <= nr_range[1]+1e-6)
    mask &= (nc >= nc_range[0]-1e-6) & (nc <= nc_range[1]+1e-6)
    return mask, dict(normalized_row_range=nr_range, normalized_col_range=nc_range,
                      edge_pixels=edge, boundary_epsilon=1e-6,
                      source_epsg_code=int(epsg), satellite_epsg_code=int(context.epsg_code))


def _resolve_sample_selection(df, split_mode, train_ratio, geo_res_m, dataset_name,
                              scale_ref_m=None, enable_scale_filter=False, split_source="generated",
                              scale_filter_mode=None, p_split_json=None, p_uav_geocsv=None,
                              enable_edge_filter=True, sat_sampling_context=None,
                              filter_scale_before_edge=False, split_profile=None):
    """Select frozen labels or filter samples before generating the split."""
    if not isinstance(enable_edge_filter, (bool, np.bool_)):
        raise ValueError('enable_edge_filter must be a boolean')
    if not isinstance(filter_scale_before_edge, (bool, np.bool_)):
        raise ValueError('filter_scale_before_edge must be a boolean')
    if not isinstance(enable_scale_filter, (bool, np.bool_)):
        raise ValueError("enable_scale_filter must be a boolean.")
    if scale_filter_mode is not None and scale_filter_mode not in {"none", "percentile", "mad"}:
        raise ValueError("scale_filter_mode must be none, percentile, or mad.")
    if split_source == 'json':
        return _resolve_json_sample_selection(
            df, split_mode, geo_res_m, dataset_name, scale_ref_m,
            enable_scale_filter, scale_filter_mode, p_split_json, p_uav_geocsv, enable_edge_filter, split_profile)
    if split_profile is not None:
        raise ValueError('split_profile requires split_source=json')
    heights = np.asarray(df['h_cover_m'], dtype=float)
    corrected_raw = _series_to_bool_numpy(df['aff2d_corrected'])
    if 'manual_filter_reason' in df.columns:
        manual_reason = df['manual_filter_reason'].fillna('').astype(str).str.strip()
        manual_filter_mask = manual_reason.ne('').to_numpy(dtype=bool)
    else:
        manual_filter_mask = np.zeros(len(df), dtype=bool)
    # A recorded manual rejection is authoritative even if aff2d_corrected was
    # not updated in the same CSV edit.
    corrected = corrected_raw & ~manual_filter_mask
    edge_mask = corrected
    edge_geometry = None
    generated_with_geometry = split_source == 'generated' and sat_sampling_context is not None
    apply_edge_filter = generated_with_geometry and enable_edge_filter
    apply_scale_filter = (scale_filter_mode in {'percentile', 'mad'}
                          or (scale_filter_mode is None and enable_scale_filter))
    scale_first = apply_edge_filter and apply_scale_filter and filter_scale_before_edge
    if generated_with_geometry:
        # A mandatory numeric check protects geometry calculations; it does not select rows.
        _check_scale_values(heights, corrected)
        scale_ref_m = _compute_scale_ref_from_mask(heights, corrected, corrected, scale_ref_m)
    if apply_edge_filter and not scale_first:
        edge_mask, edge_geometry = _satellite_edge_mask(df, corrected, sat_sampling_context)
    scale_mask, scale_ref_m, diagnostics = _filter_scale_samples(
        heights, edge_mask, geo_res_m, dataset_name, scale_ref_m,
        enable_scale_filter, scale_filter_mode)
    if scale_first:
        edge_mask, edge_geometry = _satellite_edge_mask(df, scale_mask, sat_sampling_context)
    valid_mask = edge_mask if scale_first else scale_mask
    if split_source not in {"generated", "csv"}:
        raise ValueError("split_source must be generated, csv, or json")
    if split_source == "csv":
        split_info = _resolve_split_column(df, split_mode, train_ratio)
        if not split_info["has_split_column"]:
            raise ValueError(f"Requested CSV split column is missing: {split_info['column_name']}")
    else:
        split_info = {"has_split_column": False,
                      "column_name": _build_split_column_name(split_mode, train_ratio),
                      "split_labels": None, "selected_mask": None,
                      "train_mask": None, "test_mask": None}
    selected_mask = valid_mask.copy()
    if split_info["has_split_column"]:
        selected_mask = np.asarray(split_info["selected_mask"], dtype=bool)
        invalid_selection = selected_mask & ~valid_mask
        if invalid_selection.any():
            raise ValueError(
                f"Split column '{split_info['column_name']}' selects invalid samples; "
                f"CSV row indices: {np.flatnonzero(invalid_selection).tolist()}"
            )
    # Reference scale is a normalization value, never a membership rule.
    reference = _compute_scale_ref_from_mask(heights, corrected, selected_mask, scale_ref_m)
    return {
        "valid_mask": valid_mask,
        "selected_mask": selected_mask,
        "scale_ref_m": reference,
        "diagnostics": diagnostics,
        "manual_filter_mask": manual_filter_mask,
        "split_info": split_info,
        "quality_mask": corrected,
        "edge_mask": edge_mask,
        "edge_geometry": edge_geometry,
        # Historical Wingtra defines satellite sampling from the percentile pool
        # before removing UAV centers outside the resulting satellite margins.
        "sampling_scale_mask": scale_mask if scale_first and scale_filter_mode == 'percentile' else selected_mask,
    }


def _compute_legacy_scale_mask(uav_h_cover_m, aff2d_corrected_mask, geo_res_m, dataset_name, scale_ref_m=None):
    dataset_name = str(dataset_name or "")
    aff2d_corrected_mask = np.asarray(aff2d_corrected_mask, dtype=bool)
    if "wingtra" in dataset_name.lower():
        resolved_scale_ref_m = 200
        uav_h_cover_m_corrected = uav_h_cover_m[aff2d_corrected_mask]
        satimgsize_scale_to_ref_m_corrected = (
            np.array(uav_h_cover_m_corrected / geo_res_m) * geo_res_m / resolved_scale_ref_m
        )
        lower_bound = np.percentile(satimgsize_scale_to_ref_m_corrected, 2)
        upper_bound = np.percentile(satimgsize_scale_to_ref_m_corrected, 99)
        satimgsize_scale_to_ref_m = (
            np.array(uav_h_cover_m / geo_res_m) * geo_res_m / resolved_scale_ref_m
        )
        scale_mask = (
            (satimgsize_scale_to_ref_m > lower_bound)
            * (satimgsize_scale_to_ref_m < upper_bound)
            * aff2d_corrected_mask
        )
        return {
            "scale_ref_m": resolved_scale_ref_m,
            "scale_mask": np.asarray(scale_mask, dtype=bool),
        }

    resolved_scale_ref_m = _compute_scale_ref_from_mask(
        uav_h_cover_m=uav_h_cover_m,
        aff2d_corrected_mask=aff2d_corrected_mask,
        selected_mask=aff2d_corrected_mask,
        scale_ref_m=scale_ref_m,
    )
    satimgsize_scale_to_ref_m_corrected = np.array(uav_h_cover_m[aff2d_corrected_mask]) / resolved_scale_ref_m
    satimgsize_scale_to_ref_m = np.array(uav_h_cover_m / geo_res_m) * geo_res_m / resolved_scale_ref_m
    lower_bound, upper_bound = get_valid_range_mad(satimgsize_scale_to_ref_m_corrected)
    scale_mask = (
        (satimgsize_scale_to_ref_m > lower_bound)
        * (satimgsize_scale_to_ref_m < upper_bound)
        * aff2d_corrected_mask
    )
    return {
        "scale_ref_m": resolved_scale_ref_m,
        "scale_mask": np.asarray(scale_mask, dtype=bool),
    }

def _compute_scale_filter_from_df(df, geo_res_m, scale_ref_m=None):
    uav_h_cover_m = np.array(df['h_cover_m'])
    aff2d_corrected_mask = _series_to_bool_numpy(df['aff2d_corrected'])
    uav_h_cover_m_corrected = uav_h_cover_m[aff2d_corrected_mask]
    scale_ref_m = _compute_scale_ref_from_mask(
        uav_h_cover_m=uav_h_cover_m,
        aff2d_corrected_mask=aff2d_corrected_mask,
        selected_mask=aff2d_corrected_mask,
        scale_ref_m=scale_ref_m,
    )
    satimgsize_scale_to_ref_m_corrected = np.array(uav_h_cover_m_corrected) / scale_ref_m
    satimgsize_scale_to_ref_m = np.array(uav_h_cover_m / geo_res_m) * geo_res_m / scale_ref_m
    lower_bound, upper_bound = get_valid_range_mad(satimgsize_scale_to_ref_m_corrected)
    scale_mask = (satimgsize_scale_to_ref_m > lower_bound) * (satimgsize_scale_to_ref_m < upper_bound) * aff2d_corrected_mask
    return {
        "uav_h_cover_m": uav_h_cover_m,
        "aff2d_corrected_mask": aff2d_corrected_mask,
        "scale_ref_m": scale_ref_m,
        "satimgsize_scale_to_ref_m_corrected": satimgsize_scale_to_ref_m_corrected,
        "satimgsize_scale_to_ref_m": satimgsize_scale_to_ref_m,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound,
        "scale_mask": scale_mask,
    }


def _compute_split_indices(n_samples, train_ratio=0.9, split_mode='segment'):
    n_samples = int(n_samples)
    train_ratio = float(train_ratio)
    split_mode = str(split_mode).strip().lower()

    if n_samples <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")
    if split_mode not in ('segment', 'interval', 'random'):
        raise ValueError(f"split_mode must be 'segment', 'interval', or 'random', got {split_mode!r}")

    indices = np.arange(n_samples, dtype=np.int64)
    if split_mode == 'segment':
        n_train = int(n_samples * train_ratio)
        n_train = min(max(n_train, 1), max(n_samples - 1, 1))
        return indices[:n_train], indices[n_train:]

    if split_mode == 'random':
        n_train = int(n_samples * train_ratio)
        n_train = min(max(n_train, 1), max(n_samples - 1, 1))
        rng = np.random.RandomState(2026)
        perm = rng.permutation(indices)
        train_indices = np.sort(perm[:n_train])
        test_indices = np.sort(perm[n_train:])
        return train_indices, test_indices

    ratio_frac = Fraction(str(train_ratio)).limit_denominator(1000)
    period = int(ratio_frac.denominator)
    train_per_period = int(ratio_frac.numerator)
    offset_in_period = indices % period
    train_mask = offset_in_period < train_per_period
    train_indices = indices[train_mask]
    test_indices = indices[~train_mask]
    if len(train_indices) == 0 or len(test_indices) == 0:
        n_train = int(n_samples * train_ratio)
        n_train = min(max(n_train, 1), max(n_samples - 1, 1))
        return indices[:n_train], indices[n_train:]
    return train_indices, test_indices


class SatDataset(object):
    def __init__(self,
                 p_satinfo_json,
                 imgsize2net = 224,
                 device='cpu',
                 scale_ref_m=None,
                 p_uav_geocsv=None,
                 split_train_ratio=0.9,
                 split_mode='segment',
                 split_source='generated',
                 return_pair=False,
                 name=None,
                 pad_mode=None,
                 enable_scale_filter=False,
                 scale_filter_mode=None,
                 sat_scale_sampling_mode='empirical',
                 sat_scale_jitter_enabled=True,
                 sat_scale_jitter_half_span_ratio=0.05,
                 satellite_filepaths=None,
                 global_negative_sampling_grid=None,
                 p_split_json=None,
                 load_satmaps=True,
                 enable_edge_filter=True,
                 geo_rc_epsg_code=None,
                 percentile_before_edge_filter=None,
                 *,
                 filter_scale_before_edge=None,
                 split_profile=None,
                 **kwargs,
                 ):
        # config device for cached tensors
        self.device = torch.device(device) if isinstance(device, str) else device
        if 'cuda' in str(self.device) and not torch.cuda.is_available():
            raise ValueError("CUDA device requested but torch.cuda.is_available() is False.")

        # read corresponding mate info
        if not isinstance(enable_edge_filter, (bool, np.bool_)):
            raise ValueError('enable_edge_filter must be a boolean')
        if split_source == 'json':
            from continuloc.datasets.fixed_splits import validate_fixed_metadata, select_filter_profile
            select_filter_profile(enable_edge_filter, scale_filter_mode, split_profile)
            validate_fixed_metadata(p_split_json, 'satellite', p_satinfo_json, enable_edge_filter or split_profile is not None)
        self.global_negative_sampling_grid = global_negative_sampling_grid
        self.p_satinfo_json = p_satinfo_json
        self.name = name if name is not None else os.path.splitext(os.path.basename(p_satinfo_json))[0]
        with open(p_satinfo_json, "r") as f:
            sat_infodict = json.load(f)
        if satellite_filepaths is not None:
            if len(satellite_filepaths) != len(sat_infodict["filepaths"]):
                raise ValueError("Manifest satellite count must match metadata normalization statistics")
            sat_infodict["filepaths"] = list(satellite_filepaths)
        self.satinfo_dict= sat_infodict
        self.pad_mode = str(pad_mode).lower() if pad_mode is not None else None
        self.geo_transform = self.satinfo_dict['geo_transform']
        self.epsg_code = int(self.satinfo_dict['epsg_code'])
        self.geo_res_m = 0.5 * (abs(self.satinfo_dict['x_resolution_m'])+abs(self.satinfo_dict['y_resolution_m']))
        self.enable_edge_filter = enable_edge_filter
        self.geo_rc_epsg_code = geo_rc_epsg_code

        # read the tifs
        self.satmaps,self.satmaps_tensor = [],[]
        for i,filepath in enumerate(self.satinfo_dict['filepaths']):
            satmap = Image.open(filepath)
            self.satmaps.append(satmap)  # a list of PILs with shape=hwc
            sat2tensor_transform = [
                transforms.ToTensor(),
                transforms.Normalize(mean=self.satinfo_dict['means_normalized'][i],
                                     std=self.satinfo_dict['stds_normalized'][i]),
            ]
            sat2tensor_transform = transforms.Compose(sat2tensor_transform)
            if load_satmaps:
                self.satmaps_tensor.append(sat2tensor_transform(satmap).to(self.device))

        # config the attrs about tifs
        self.n_satmaps = len(self.satmaps)
        self.satmap_h = self.satmaps[0].height
        self.satmap_w = self.satmaps[0].width
        self.satmap_hw_max = np.max([self.satmap_h, self.satmap_w])

        # config the transforms
        self.imgsize2net = imgsize2net
        self.sat_transform_train, self.sat_rotater = mk_tensor_transform(imgsize2net,rand_rot=True)
        self.scale_transform = T.Compose([transforms.Resize(self.imgsize2net,antialias=False)])

        # for defining the scale to sample
        self.p_uav_geocsv = p_uav_geocsv
        self.split_train_ratio = float(split_train_ratio)
        self.split_mode = str(split_mode).strip().lower()
        df = pd.read_csv(p_uav_geocsv)
        self.enable_scale_filter = enable_scale_filter
        self.scale_filter_mode = scale_filter_mode
        if isinstance(percentile_before_edge_filter, np.bool_):
            percentile_before_edge_filter = bool(percentile_before_edge_filter)
        if isinstance(filter_scale_before_edge, np.bool_):
            filter_scale_before_edge = bool(filter_scale_before_edge)
        filter_scale_before_edge = resolve_filter_scale_before_edge(
            scale_filter_mode, filter_scale_before_edge,
            percentile_before_edge_filter=percentile_before_edge_filter)
        selection = _resolve_sample_selection(
            df, self.split_mode, self.split_train_ratio, self.geo_res_m, self.name,
            scale_ref_m=scale_ref_m, enable_scale_filter=self.enable_scale_filter,
            split_source=split_source, scale_filter_mode=self.scale_filter_mode,
            p_split_json=p_split_json, p_uav_geocsv=p_uav_geocsv, split_profile=split_profile,
            enable_edge_filter=enable_edge_filter, sat_sampling_context=self,
            filter_scale_before_edge=filter_scale_before_edge)
        self.sample_selection = selection
        split_info = selection["split_info"]
        self.split_train_ratio = float(split_info.get('train_ratio', self.split_train_ratio))
        self.has_split_column = bool(split_info["has_split_column"])
        self.active_split_column = split_info["column_name"]
        self.split_source = 'json' if split_source == 'json' else ("csv_column" if self.has_split_column else "generated")
        self.p_split_json = p_split_json
        self.valid_mask = selection["valid_mask"]
        self.selected_mask = selection["selected_mask"]
        self.scale_diagnostics = selection["diagnostics"]
        self.manual_filter_mask = selection["manual_filter_mask"]
        self.scale_ref_m = selection["scale_ref_m"]
        scale_mask = self.selected_mask
        uav_h_cover_m = np.asarray(df['h_cover_m'], dtype=float)
        print(f"[{self.name}] SatDataset selected={int(scale_mask.sum())}, "
              f"manual exclusions={int(self.manual_filter_mask.sum())}, "
              f"MAD outliers={int(self.scale_diagnostics['mad_outlier_mask'].sum())}, "
              f"scale filter={self.scale_filter_mode or ('legacy' if self.enable_scale_filter else 'none')}, "
              f"range=[{uav_h_cover_m[scale_mask].min():.6f}, {uav_h_cover_m[scale_mask].max():.6f}] m, "
              f"reference={self.scale_ref_m:.1f} m, split={self.split_source}.")

        # config the satimgsize2crop
        sampling_heights = uav_h_cover_m[selection.get("sampling_scale_mask", scale_mask)]
        self.satimgsize_correspond2uav_list = sampling_heights / self.geo_res_m
        self.satimgsize2crop_mean = self.satimgsize_correspond2uav_list.mean()
        self.satimgsize2crop_mean_int = int(np.ceil(self.satimgsize2crop_mean))
        self.satimgsize2crop_boundary = np.array(
            [self.satimgsize_correspond2uav_list.min(), self.satimgsize_correspond2uav_list.max()])
        self.satimgsize_scale_to_ref_m_boundary = self.satimgsize2crop_boundary*self.geo_res_m/self.scale_ref_m
        self.satimgsize_scale_to_refm_boundary = self.satimgsize_scale_to_ref_m_boundary # Retain compatibility with legacy callers.
        self.satimgsize_scale_to_ref_m_list = sampling_heights / self.scale_ref_m
        self.satimgsize_scale_to_ref_m_mean = self.satimgsize_scale_to_ref_m_list.mean()

        self.sat_scale_sampling_mode = str(sat_scale_sampling_mode).strip().lower()
        supported_scale_sampling_modes = {'empirical', 'uniform_linear', 'uniform_log'}
        if self.sat_scale_sampling_mode not in supported_scale_sampling_modes:
            raise ValueError(
                f"sat_scale_sampling_mode must be one of {sorted(supported_scale_sampling_modes)}, "
                f"got {sat_scale_sampling_mode!r}."
            )
        if not isinstance(sat_scale_jitter_enabled, (bool, np.bool_)):
            raise ValueError("sat_scale_jitter_enabled must be a boolean.")
        self.sat_scale_jitter_enabled = bool(sat_scale_jitter_enabled)
        self.sat_scale_jitter_half_span_ratio = float(sat_scale_jitter_half_span_ratio)
        if (not np.isfinite(self.sat_scale_jitter_half_span_ratio)
                or self.sat_scale_jitter_half_span_ratio < 0.0):
            raise ValueError("sat_scale_jitter_half_span_ratio must be finite and non-negative.")
        print(
            f"[{self.name}] sat scale sampling={self.sat_scale_sampling_mode}, "
            f"jitter={self.sat_scale_jitter_enabled}, "
            f"jitter_half_span_ratio={self.sat_scale_jitter_half_span_ratio:g}."
        )

        #  define the range when sampling the satmap:
        self.satmap_edge_pixs = self.satimgsize2crop_boundary[1] + 224 #
        self.nr2sample_min = self.satmap_edge_pixs / self.satmap_hw_max
        self.nc2sample_min = self.nr2sample_min
        self.nr2sample_max = (self.satmap_h - self.satmap_edge_pixs) / self.satmap_hw_max
        self.nc2sample_max = (self.satmap_w - self.satmap_edge_pixs) / self.satmap_hw_max
        self.nr_tiftop = 0  # the normalized row corresponding to the first row
        self.nc_tifleft = 0  # the normalized column corresponding to the first column
        self.nr2sample_range = [self.nr2sample_min, self.nr2sample_max]
        self.nc2sample_range = [self.nc2sample_min, self.nc2sample_max]
        self.nr2sample_h = self.nr2sample_max - self.nr2sample_min
        self.nc2sample_w = self.nc2sample_max - self.nc2sample_min

        self.coords_4d_bounds = {
            'nr': (self.nr2sample_min, self.nr2sample_max),
            'nc': (self.nc2sample_min, self.nc2sample_max),
            'rot': (-np.pi, np.pi),
            'scale': (self.satimgsize_scale_to_ref_m_boundary[0], self.satimgsize_scale_to_ref_m_boundary[1]),
        }
        self.coords_4d_limits = [
            self.coords_4d_bounds['nr'],
            self.coords_4d_bounds['nc'],
            self.coords_4d_bounds['rot'],
            self.coords_4d_bounds['scale'],
        ]

        # define the edge, and the normed_halfimg_radius_rc that defines positive samples
        self.halfimg_radius_nrc = self.satimgsize2crop_mean // 2. / self.satmap_hw_max
        self.halfimg_radius_meter = self.get_halfimg_radius_meter(self.satimgsize2crop_mean // 2)

        self.return_pair=return_pair

    """funcs about sampling satmap:"""
    def crop_satimg_by_nrc(self, nrc, satimgsize2crop=224, type='tensor', random_satmap=False):
        row = int((nrc[0] - self.nr_tiftop) * self.satmap_hw_max)
        col = int((nrc[1] - self.nc_tifleft) * self.satmap_hw_max)

        halfimg_width = satimgsize2crop / 2
        col_begin = col - halfimg_width
        col_end = col + halfimg_width
        row_begin = row - halfimg_width
        row_end = row + halfimg_width

        if type == 'tensor':
            if self.return_pair:
                if random_satmap and self.n_satmaps > 1:
                    satmaps_tensor = random.sample(self.satmaps_tensor, 2)
                else:
                    if self.n_satmaps > 1:
                        satmaps_tensor = self.satmaps_tensor[:2]
                    else:
                        satmaps_tensor = [self.satmaps_tensor[0], self.satmaps_tensor[0]]
                satimg0 = satmaps_tensor[0][:, int(row_begin):int(row_end), int(col_begin):int(col_end)]
                satimg1 = satmaps_tensor[1][:, int(row_begin):int(row_end), int(col_begin):int(col_end)]
                satimg = torch.stack([satimg0, satimg1])
            else:
                if random_satmap and self.n_satmaps > 1:
                    satmaps_tensor = random.choice(self.satmaps_tensor)
                else:
                    satmaps_tensor = self.satmaps_tensor[0]
                satimg = satmaps_tensor[:, int(row_begin):int(row_end),int(col_begin):int(col_end)]  # chw for sat_img_tensor
        else:
            if random_satmap and self.n_satmaps > 1:
                satmap = random.choice(self.satmaps)
            else:
                satmap = self.satmaps[0]
            satimg = satmap.crop((int(col_begin), int(row_begin), int(col_end), int(row_end)))
        return satimg

    def mk_rand_nrcs(self, n_rand, return_tensor=False, dtype=np.float32):
        """Generate random normalized row/column coordinates.

        Args:
            return_tensor: If True, generate tensors directly on self.device for efficiency."""
        if return_tensor:
            # === Pure PyTorch path ===
            # Generate random values directly on the GPU to avoid CPU-to-GPU transfers.
            rand_nrcs = torch.rand((n_rand, 2), device=self.device, dtype=torch.float32)
            nr = self.nr2sample_h * rand_nrcs[:, 0] + self.nr2sample_min
            nc = self.nc2sample_w * rand_nrcs[:, 1] + self.nc2sample_min
            rand_nrcs = torch.stack([nr, nc], dim=1)
        else:
            # === Legacy NumPy path ===
            rand_nrcs = np.random.rand(n_rand, 2).astype(dtype)
            nr = self.nr2sample_h * rand_nrcs[:, 0] + self.nr2sample_min
            nc = self.nc2sample_w * rand_nrcs[:, 1] + self.nc2sample_min
            rand_nrcs = np.stack([nr, nc], axis=1)

        return rand_nrcs

    def mk_rand_coords_4d(self, n_rand, return_tensor=False, dtype=np.float32):
        """Generate random 4D coordinates.

        When return_tensor=True, use PyTorch operations throughout."""
        # 1. Generate random normalized row/column coordinates as NumPy arrays or tensors.
        rand_nrcs = self.mk_rand_nrcs(n_rand, return_tensor=return_tensor, dtype=dtype)

        scale_min = self.satimgsize_scale_to_ref_m_boundary[0]
        scale_max = self.satimgsize_scale_to_ref_m_boundary[1]

        if return_tensor:
            # === GPU tensor path throughout ===
            rand_rots = torch.rand(n_rand, device=self.device, dtype=torch.float32)
            rand_rots = rand_rots * 2 * np.pi - np.pi
            rand_scales = torch.rand(n_rand, device=self.device, dtype=torch.float32)
            rand_scales = rand_scales * (scale_max - scale_min) + scale_min
            rand_coords_4d = torch.cat([
                rand_nrcs,  # [N, 2]
                rand_rots.unsqueeze(1),  # [N, 1]
                rand_scales.unsqueeze(1)  # [N, 1]
            ], dim=1)  # [N, 4]
        else:
            # === NumPy path throughout ===
            rand_rots = (np.random.rand(n_rand) * 2 * np.pi - np.pi).astype(dtype)
            rand_scales = (np.random.rand(n_rand) * (scale_max - scale_min) + scale_min).astype(dtype)
            rand_coords_4d = np.concatenate([
                rand_nrcs,
                rand_rots[:, np.newaxis],
                rand_scales[:, np.newaxis]
            ], axis=1)

        return rand_coords_4d

    def transfrom_georc_to_nrc(self, georc: np.ndarray, source_epsg_code = 2056, dtype=np.float32):
        from continuloc.datasets.transform_raster_rcs import georc_to_raster_rc
        rows, cols = georc_to_raster_rc(
            geoy=georc[:, 0],
            geox=georc[:, 1],
            source_epsg_code=source_epsg_code,
            target_epsg_code=self.epsg_code,
            target_geotransform=self.geo_transform,
        )
        row_normed = rows / self.satmap_hw_max + self.nr_tiftop
        col_normed = cols / self.satmap_hw_max + self.nc_tifleft
        return np.stack([row_normed, col_normed], axis=-1).astype(dtype)

    def transfrom_nrc_to_georc(self, nrcs: np.ndarray,target_espg_code=2056, dtype=np.float32):
        from continuloc.datasets.transform_raster_rcs import raster_rc_to_georc
        rcs = nrcs * self.satmap_hw_max + self.nr_tiftop
        geo_rs,geo_cs = raster_rc_to_georc(
        rows=rcs[:,0],
        cols=rcs[:,1],
        source_geotransform=self.geo_transform,
        source_epsg_code=self.epsg_code,
        target_epsg_code=target_espg_code
        )
        return np.stack([geo_rs,geo_cs], axis=-1).astype(dtype)

    def get_halfimg_radius_meter(self,pixel_offset):
        from continuloc.datasets.transform_raster_rcs import rc_offset_to_meters
        offset_x_m, offset_y_m = rc_offset_to_meters(
            offset_col=pixel_offset,
            offset_row=pixel_offset,
            geotransform=self.geo_transform,
            epsg_code=self.epsg_code,
        )
        meter_radius = 0.5*(np.abs(offset_x_m)+np.abs(offset_y_m))
        return meter_radius

    @staticmethod
    def _represent_overlap_from_step_size(crop_size_px, step_size_px):
        crop_size_px = float(crop_size_px)
        step_size_px = int(step_size_px)
        upper = max(0.0, min(1.0, 1.0 - float(step_size_px) / crop_size_px))
        lower = max(0.0, min(1.0, 1.0 - float(step_size_px + 1) / crop_size_px))
        if upper > lower:
            overlap = 0.5 * (lower + upper)
        else:
            overlap = upper
        return float(overlap)

    def _build_uniform_crop_layout(self, size2clip=224, overlap=None, step_size_px=None):
        crop_size_px = float(size2clip)
        if crop_size_px <= 0:
            raise ValueError(f"size2clip must be positive, got {size2clip}")

        if overlap is None and step_size_px is None:
            raise ValueError("Either overlap or step_size_px must be provided.")
        if overlap is not None and step_size_px is not None:
            raise ValueError("Provide either overlap or step_size_px, not both.")

        if overlap is not None:
            overlap = float(overlap)
            if not (0.0 <= overlap < 1.0):
                raise ValueError(f"overlap must be in [0, 1), got {overlap}")
            # Keep the old discretization so existing gallery shapes do not shift.
            step_size_px = int(crop_size_px * (1.0 - overlap))
        else:
            step_size_px = int(step_size_px)
            if step_size_px <= 0:
                raise ValueError(f"step_size_px must be positive, got {step_size_px}")
            overlap = self._represent_overlap_from_step_size(crop_size_px, step_size_px)

        if step_size_px <= 0:
            raise ValueError(
                f"overlap={overlap:.6f} is too dense for crop_size={crop_size_px:.3f}; "
                "it makes the pixel step become 0."
            )

        sat_rows = float(self.satmap_h)
        sat_cols = float(self.satmap_w)
        n_rowsteps = int((sat_rows - crop_size_px) / step_size_px)
        n_colsteps = int((sat_cols - crop_size_px) / step_size_px)
        row_ids = np.arange(max(n_rowsteps, 0), dtype=np.int32)
        col_ids = np.arange(max(n_colsteps, 0), dtype=np.int32)

        row_centers = (row_ids.astype(np.float32) * step_size_px + crop_size_px / 2.0) / float(self.satmap_hw_max)
        col_centers = (col_ids.astype(np.float32) * step_size_px + crop_size_px / 2.0) / float(self.satmap_hw_max)

        nr_min, nr_max = self.nr2sample_range
        nc_min, nc_max = self.nc2sample_range
        row_mask = (row_centers >= nr_min) & (row_centers <= nr_max)
        col_mask = (col_centers >= nc_min) & (col_centers <= nc_max)

        rr, cc = np.meshgrid(row_ids, col_ids, indexing='ij')
        rcs_begincoord = np.stack([rr, cc], axis=-1).astype(np.float32) * float(step_size_px)
        rcs_endcoord = rcs_begincoord + np.array([crop_size_px, crop_size_px], dtype=np.float32)
        nrcs_girdcoord_center = (rcs_begincoord + rcs_endcoord) / 2.0 / float(self.satmap_hw_max)

        rcs_begincoord = rcs_begincoord[row_mask][:, col_mask]
        rcs_endcoord = rcs_endcoord[row_mask][:, col_mask]
        nrcs_girdcoord_center = nrcs_girdcoord_center[row_mask][:, col_mask]
        rcs_girdcoord = np.concatenate([rcs_begincoord, rcs_endcoord], axis=-1)

        row_centers_valid = row_centers[row_mask]
        col_centers_valid = col_centers[col_mask]
        return {
            "overlap": float(overlap),
            "crop_size_px": crop_size_px,
            "crop_size_int": int(crop_size_px),
            "step_size_px": int(step_size_px),
            "grid_rows": int(row_mask.sum()),
            "grid_cols": int(col_mask.sum()),
            "row_centers_nrc_range": (
                float(row_centers_valid[0]),
                float(row_centers_valid[-1]),
            ) if row_centers_valid.size > 0 else (None, None),
            "col_centers_nrc_range": (
                float(col_centers_valid[0]),
                float(col_centers_valid[-1]),
            ) if col_centers_valid.size > 0 else (None, None),
            "rcs_begincoord": rcs_begincoord,
            "rcs_endcoord": rcs_endcoord,
            "rcs_girdcoord": rcs_girdcoord,
            "nrcs_girdcoord_center": nrcs_girdcoord_center,
        }

    def estimate_grid_shape_from_overlap(self, size2clip=224, overlap=0.):
        layout = self._build_uniform_crop_layout(size2clip=size2clip, overlap=overlap)
        return {
            "overlap": float(layout["overlap"]),
            "crop_size_px": float(layout["crop_size_px"]),
            "step_size_px": int(layout["step_size_px"]),
            "grid_rows": int(layout["grid_rows"]),
            "grid_cols": int(layout["grid_cols"]),
            "row_centers_nrc_range": layout["row_centers_nrc_range"],
            "col_centers_nrc_range": layout["col_centers_nrc_range"],
        }

    def estimate_overlap_from_grid_shape(self, size2clip=224, grid_rows=None, grid_cols=None, allow_approx=False):
        if grid_rows is None or grid_cols is None:
            raise ValueError("grid_rows and grid_cols must both be provided.")

        target_rows = int(grid_rows)
        target_cols = int(grid_cols)
        if target_rows <= 0 or target_cols <= 0:
            raise ValueError(f"grid_rows/grid_cols must be positive, got ({grid_rows}, {grid_cols})")

        crop_size_px = float(size2clip)
        max_step_px = max(1, int(crop_size_px))
        best_match = None

        for step_size_px in range(1, max_step_px + 1):
            layout = self._build_uniform_crop_layout(size2clip=size2clip, step_size_px=step_size_px)
            cur_rows = int(layout["grid_rows"])
            cur_cols = int(layout["grid_cols"])
            row_diff = abs(cur_rows - target_rows)
            col_diff = abs(cur_cols - target_cols)
            score = row_diff + col_diff
            candidate = (score, row_diff, col_diff, float(layout["overlap"]))
            if best_match is None or candidate < best_match:
                best_match = candidate
            if score == 0:
                return float(layout["overlap"])

        if allow_approx and best_match is not None:
            return float(best_match[-1])

        raise ValueError(
            f"Failed to estimate overlap from grid shape ({target_rows}, {target_cols}) "
            f"with size2clip={size2clip}."
        )

    def crop_sat_unifrom(self, size2clip=224, overlap=0., only_nrcs=False):
        layout = self._build_uniform_crop_layout(size2clip=size2clip, overlap=overlap)
        nrcs_girdcoord_center = layout["nrcs_girdcoord_center"]

        if layout["grid_rows"] == 0 or layout["grid_cols"] == 0:
            if only_nrcs:
                return nrcs_girdcoord_center[:0, :0]
            empty_tiles = torch.empty(
                (0, 0, 3, layout["crop_size_int"], layout["crop_size_int"]),
                device=self.satmaps_tensor[0].device
            )
            return empty_tiles, nrcs_girdcoord_center[:0, :0]

        if only_nrcs:
            return nrcs_girdcoord_center

        rcs_girdcoord = layout["rcs_girdcoord"]
        n, m, _ = rcs_girdcoord.shape
        sat_tiles = torch.empty(
            (n, m, 3, layout["crop_size_int"], layout["crop_size_int"]),
            device=self.satmaps_tensor[0].device
        )
        for i in range(n):
            for j in range(m):
                rb, cb, re, ce = rcs_girdcoord[i, j]
                sat_tiles[i, j] = self.satmaps_tensor[0][:, int(rb):int(re), int(cb):int(ce)]  # [C, H, W]

        return sat_tiles, nrcs_girdcoord_center

    def mk_sacle_levels(self, n_level=3, scale_mode="linear"):
        scale_mode = str(scale_mode).strip().lower()
        if scale_mode not in ("linear", "log"):
            raise ValueError(f"scale_mode must be 'linear' or 'log', got {scale_mode}")
        n_level = int(n_level)
        if n_level <= 0:
            raise ValueError("n_level must be > 0")

        s_min = float(self.satimgsize_scale_to_ref_m_boundary[0])
        s_max = float(self.satimgsize_scale_to_ref_m_boundary[1])
        if scale_mode == "linear":
            delta_scale = (s_max - s_min) / n_level
            lower = torch.linspace(start=s_min, end=s_max - delta_scale, steps=n_level, dtype=torch.float32)
            upper = torch.linspace(start=s_min + delta_scale, end=s_max, steps=n_level, dtype=torch.float32)
            scale_radio_to_200m_list = 0.5 * (lower + upper)
        else:
            log_min = np.log(max(s_min, 1e-6))
            log_max = np.log(max(s_max, 1e-6))
            delta_log = (log_max - log_min) / n_level
            lower = torch.linspace(start=log_min, end=log_max - delta_log, steps=n_level, dtype=torch.float32)
            upper = torch.linspace(start=log_min + delta_log, end=log_max, steps=n_level, dtype=torch.float32)
            scale_radio_to_200m_list = torch.exp(0.5 * (lower + upper))

        satimgsize_list = scale_radio_to_200m_list * self.scale_ref_m / self.geo_res_m
        return scale_radio_to_200m_list, satimgsize_list

    def _get_base_grid(self, out_h, out_w, device, dtype):
        """crop_satimg_by_4d_coords_fast depends on this func"""
        if not hasattr(self, "_base_grid_cache"):
            self._base_grid_cache = {}
        key = (out_h, out_w, device, dtype)
        if key not in self._base_grid_cache:
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, out_h, device=device, dtype=dtype),
                torch.linspace(-1, 1, out_w, device=device, dtype=dtype),
                indexing='ij'
            )
            self._base_grid_cache[key] = torch.stack([xx, yy], dim=-1)  # [H, W, 2]
        return self._base_grid_cache[key]

    def crop_satimg_by_4d_coords_fast(
            self,
            coords_4d,
            apply_rotation=True,
            chunk_size=1024,
            random_satmap=False,
            id_satmap2sample=None,
            return_satmap_id=False,
    ):
        """
        Faster crop: fuse crop+rotation into a single grid_sample, supports per-sample scale/rot.

        Args:
            coords_4d: [N,4] or [4] in [nrc, rot(rad), scale]
            apply_rotation: bool
            chunk_size: split N to control memory
        """
        # Convert input to torch tensor on the same device as satmaps
        if not torch.is_tensor(coords_4d):
            coords_4d = torch.from_numpy(np.asarray(coords_4d))

        single_input = (coords_4d.ndim == 1)
        if single_input:
            coords_4d = coords_4d.unsqueeze(0)  # [1,4]

        device = self.satmaps_tensor[0].device
        coords_4d = coords_4d.to(device=device, dtype=torch.float32)

        nrc = coords_4d[:, :2]
        rot = coords_4d[:, 2]
        scale = coords_4d[:, 3]

        # center in pixel coords
        rows = (nrc[:, 0] - self.nr_tiftop) * self.satmap_hw_max
        cols = (nrc[:, 1] - self.nc_tifleft) * self.satmap_hw_max

        # per-sample crop size in pixels
        satimgsize2crop = scale * self.scale_ref_m / self.geo_res_m
        satimgsize2crop = satimgsize2crop.clamp(
            min=self.satimgsize2crop_boundary[0],
            max=self.satimgsize2crop_boundary[1]
        )
        half_w = satimgsize2crop / 2.0

        out_h = out_w = self.imgsize2net
        base_grid = self._get_base_grid(out_h, out_w, device=device, dtype=coords_4d.dtype)  # [H,W,2]
        base_grid = base_grid.unsqueeze(0)  # [1,H,W,2]

        # choose the satmap to be sampled
        if id_satmap2sample is not None:
            selected_satmap_id = int(id_satmap2sample)
            satmap_tensor = self.satmaps_tensor[selected_satmap_id]
        elif random_satmap and self.n_satmaps > 1:
            selected_satmap_id = random.randrange(self.n_satmaps)
            satmap_tensor = self.satmaps_tensor[selected_satmap_id]
        else:
            selected_satmap_id = 0
            satmap_tensor = self.satmaps_tensor[0]

        sat_h = self.satmap_h
        sat_w = self.satmap_w

        padding_mode = 'zeros' if self.pad_mode in {"zero", "zeros", "0"} else 'border'

        outputs = []
        n_total = coords_4d.shape[0]
        for start in range(0, n_total, chunk_size):
            end = min(start + chunk_size, n_total)
            b = end - start

            half_w_b = half_w[start:end].view(b, 1, 1)
            x = base_grid[..., 0] * half_w_b
            y = base_grid[..., 1] * half_w_b

            if apply_rotation:
                rot_b = rot[start:end]
                cos_v = torch.cos(rot_b).view(b, 1, 1)
                sin_v = torch.sin(rot_b).view(b, 1, 1)
                x_rot = cos_v * x + sin_v * y
                y_rot = -sin_v * x + cos_v * y
            else:
                x_rot, y_rot = x, y

            x_rot = x_rot + cols[start:end].view(b, 1, 1)
            y_rot = y_rot + rows[start:end].view(b, 1, 1)

            # normalize to [-1,1]
            x_norm = (x_rot / (sat_w - 1)) * 2 - 1
            y_norm = (y_rot / (sat_h - 1)) * 2 - 1
            sample_grid = torch.stack([x_norm, y_norm], dim=-1)  # [B,H,W,2]

            sat_in = satmap_tensor.unsqueeze(0).expand(b, -1, -1, -1)
            satimgs = F.grid_sample(
                sat_in,
                sample_grid,
                mode='bilinear',
                padding_mode=padding_mode,
                align_corners=False
            )  # [B,C,H,W]
            outputs.append(satimgs)

        satimgs = torch.cat(outputs, dim=0)
        if single_input:
            satimgs = satimgs[0]

        if return_satmap_id:
            return satimgs, selected_satmap_id
        return satimgs


    """funcs about getting item:"""
    def _sample_satimgsize2crop(self):
        """Sample one satellite crop size using the configured scale distribution."""
        crop_min, crop_max = map(float, self.satimgsize2crop_boundary)
        if self.sat_scale_sampling_mode == 'empirical':
            crop_size = float(np.random.choice(self.satimgsize_correspond2uav_list))
        elif self.sat_scale_sampling_mode == 'uniform_linear':
            crop_size = float(np.random.uniform(crop_min, crop_max))
        else:
            if crop_min <= 0.0:
                raise ValueError("uniform_log scale sampling requires a positive minimum crop size.")
            crop_size = float(np.exp(np.random.uniform(np.log(crop_min), np.log(crop_max))))

        if self.sat_scale_jitter_enabled and self.sat_scale_jitter_half_span_ratio > 0.0:
            jitter_radius = (crop_max - crop_min) * self.sat_scale_jitter_half_span_ratio
            crop_size += float(np.random.uniform(-jitter_radius, jitter_radius))
        return float(np.clip(crop_size, crop_min, crop_max))

    def __getitem__(self,index):
        """Numeric ranges of the output 4D coordinates."""
        sat_nrc_rand = self.mk_rand_nrcs(1)[0]

        # handling size/scale
        satimgsize2crop = self._sample_satimgsize2crop()
        satimgsize_cover_ratio_to_refm = torch.tensor([satimgsize2crop*self.geo_res_m/self.scale_ref_m],dtype=torch.float32)

        # crop the satimg
        satimg_rand = self.crop_satimg_by_nrc(sat_nrc_rand, type='tensor',satimgsize2crop=satimgsize2crop)

        # resize to network input size (without rotation in sat_transform_train)
        satimg_rand = self.scale_transform(satimg_rand)  # [C, H, W]

        # handling rotation: use batch_rotate_images_per_sample for consistent rotation convention
        # Random rotation in [-180, 180] degrees; counterclockwise is positive.
        angle_deg = np.random.uniform(-180, 180)
        rad_roted = torch.tensor([np.deg2rad(angle_deg)], dtype=torch.float32)

        # Rotate with batch_rotate_images_per_sample.
        if self.return_pair:
            # satimg_rand: [2, C, H, W]; apply the same rotation to both images.
            satimg_rand = batch_rotate_images_per_sample(satimg_rand, [angle_deg, angle_deg])
        else:
            # satimg_rand: [C, H, W] -> [1, C, H, W] -> rotate -> [C, H, W].
            satimg_rand = batch_rotate_images_per_sample(satimg_rand.unsqueeze(0), [angle_deg]).squeeze(0)

        # Assemble a 4D coordinate tensor consistent with UAVDataset.
        sat_nrc_rand_tensor = torch.from_numpy(sat_nrc_rand).to(torch.float32)  # [2]
        coords_4d = torch.cat([sat_nrc_rand_tensor, rad_roted, satimgsize_cover_ratio_to_refm], dim=-1)  # [4]
        # For return_pair=True, expand coords_4d to match satimg_rand.
        if self.return_pair:
            # satimg_rand: [2, C, H, W] requires coords_4d: [2, 4].
            coords_4d = coords_4d.unsqueeze(0).expand(2, -1)  # [4] -> [1, 4] -> [2, 4]

        return satimg_rand, coords_4d

    def __len__(self):
        return   int((self.satmap_h * self.satmap_w) / (self.satimgsize2crop_mean ** 2))


    """funcs about fine loc:"""
    def sample_sats_in_rect(
            self,
            nrc_topleft,
            nrc_buttonright,
            n2sample_h=128,
            n2sample_w=128,
            satimgsize2crop=224,
            type2clip='tensor',
            satimg_id=0,
    ):
        halfimg_width = satimgsize2crop/2
        half_img_h = halfimg_width / self.satmap_hw_max
        half_img_w = half_img_h
        nrs_center = torch.linspace( nrc_topleft[0]+half_img_h, nrc_buttonright[0]-half_img_h, steps=n2sample_h)
        ncs_center = torch.linspace( nrc_topleft[1]+half_img_w, nrc_buttonright[1]-half_img_w, steps=n2sample_w)
        rows_center = (nrs_center*self.satmap_hw_max).to(torch.int32)
        cols_center = (ncs_center*self.satmap_hw_max).to(torch.int32)

        rows_begin = (rows_center - halfimg_width).to(torch.int32)
        rows_end = (rows_center + halfimg_width).to(torch.int32)
        cols_begin = (cols_center - halfimg_width).to(torch.int32)
        cols_end = (cols_center + halfimg_width).to(torch.int32)

        nrr, ncc = torch.meshgrid(nrs_center, ncs_center, indexing='ij')  # 'ij' uses row (y), then column (x) ordering.
        nrc_center_meshgrid = torch.stack([nrr, ncc]).permute(1, 2, 0)
        satimg_id = int(satimg_id)
        if satimg_id < 0 or satimg_id >= self.n_satmaps:
            raise IndexError(f"satimg_id out of range: {satimg_id}, n_satmaps={self.n_satmaps}")

        if type2clip == 'tensor':
            satmap_tensor = self.satmaps_tensor[satimg_id]
            sat_tiles = torch.empty(
                (n2sample_h, n2sample_w, 3, satimgsize2crop, satimgsize2crop),
                device=satmap_tensor.device
            )
            for i in range(rows_begin.shape[0]):
                for j in range(cols_begin.shape[0]):
                    rb, cb, re, ce = rows_begin[i], cols_begin[j], rows_end[i], cols_end[j]
                    sat_tiles[i, j] = satmap_tensor[:, rb:re, cb:ce]  # [C, H, W]
        else:
            satmap = self.satmaps[satimg_id]
            sat_tiles = np.zeros((n2sample_h, n2sample_w, 3, satimgsize2crop, satimgsize2crop)).astype(np.float32)
            for i in range(rows_begin.shape[0]):
                for j in range(cols_begin.shape[0]):
                    rb, cb, re, ce = rows_begin[i], cols_begin[j], rows_end[i], cols_end[j]
                    satimg_np = np.asarray(satmap.crop((int(cb), int(rb), int(ce), int(re))), dtype=np.float32)
                    sat_tiles[i, j] = np.transpose(satimg_np, (2, 0, 1))  # [C, H, W]

        return sat_tiles,nrc_center_meshgrid

    """funcs for debugging"""
    def denormalize_img(self,img_tensor):
        if img_tensor.device.type != 'cpu':
            img_tensor = img_tensor.cpu()
        img_np = img_tensor * torch.tensor(self.satinfo_dict['stds_normalized'][0])[:,None,None]+torch.tensor(self.satinfo_dict['means_normalized'][0])[:,None,None]
        img_np = img_np.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
        return img_np

    def crop_rect_satimg(self, nrc_topleft, nrc_rightbottom, type='tensor', satimg_id=0):
        row_begin = int(nrc_topleft[0]*self.satmap_hw_max)
        col_begin = int(nrc_topleft[1]*self.satmap_hw_max)
        row_end = int(nrc_rightbottom[0]*self.satmap_hw_max)
        col_end = int(nrc_rightbottom[1]*self.satmap_hw_max)
        satimg_id = int(satimg_id)
        if satimg_id < 0 or satimg_id >= self.n_satmaps:
            raise IndexError(f"satimg_id out of range: {satimg_id}, n_satmaps={self.n_satmaps}")

        if type == 'tensor':
            satimg = self.satmaps_tensor[satimg_id][:, int(row_begin):int(row_end), int(col_begin):int(col_end)]
        else:
            satimg = self.satmaps[satimg_id].crop((int(col_begin), int(row_begin), int(col_end), int(row_end)))

        return satimg


def _resolve_uav_image_paths(uavimgs_dir, uav_names, layout):
    """Build image paths from an explicit scene storage layout."""
    if layout == 'visloc_numbered':
        return [os.path.join(uavimgs_dir, f'{int(name[3:7]):06d}', name) for name in uav_names]
    if layout == 'flat':
        return [os.path.join(uavimgs_dir, name) for name in uav_names]
    raise ValueError(f'Unknown UAV image layout: {layout!r}; set uav_image_layout in the scene')


class UAVDataset(object):
    def __init__(self,
                 p_uavinfo_json,
                 p_uav_geocsv,
                 imgsize2net=224,
                 sat_dataset=None,
                 scale_ref_m=None,
                 stage='train',
                 use_augmentation=True,
                 name=None,
                 device='cpu',
                 pad_mode=None,
                 dataset_name = 'visloc',
                 split_train_ratio=0.9,
                 split_mode='segment',
                 split_val_ratio=0.0,
                 split_source=None,
                 enable_scale_filter=None,
                 scale_filter_mode=None,
                 query_geometry_method="pipelined",
                 query_prefilter_resolution_factor=2.0,
                 uavimgs_dir=None,
                 uav_image_layout=None,
                 p_split_json=None,
                 enable_edge_filter=None,
                 split_profile=None,
                 **kwargs,
                 ):
        # read corresponding uav imgs & mate info
        with open(p_uavinfo_json, "r") as f:
            self.uavinfo_dict = json.load(f)
        if uavimgs_dir is not None:
            self.uavinfo_dict["uavimgs_dir"] = str(uavimgs_dir)
        self.name = name if name is not None else os.path.splitext(os.path.basename(p_uavinfo_json))[0]
        self.p_uavinfo_json = p_uavinfo_json
        self.p_uav_geocsv = p_uav_geocsv
        self.split_train_ratio = float(split_train_ratio)
        self.split_val_ratio = float(split_val_ratio)
        self.split_mode = str(split_mode).strip().lower()
        self.device = torch.device(device) if isinstance(device, str) else device
        if self.device.type != 'cpu':
            raise ValueError("UAVDataset coords are kept on CPU; pass device='cpu' or leave default.")
        if not p_uav_geocsv:
            raise ValueError("UAVDataset requires p_uav_geocsv; do not read UAV geo CSV from p_uavinfo_json anymore.")
        df = pd.read_csv(p_uav_geocsv)
        self.uav_df = df
        if sat_dataset is not None:
            self.geo_res_m = sat_dataset.geo_res_m
            if enable_edge_filter is not None and enable_edge_filter != sat_dataset.enable_edge_filter:
                raise ValueError('SatDataset and UAVDataset must use the same enable_edge_filter')
            enable_edge_filter = sat_dataset.enable_edge_filter
            inherited_mode = sat_dataset.scale_filter_mode
            if scale_filter_mode is not None and scale_filter_mode != inherited_mode:
                raise ValueError("SatDataset and UAVDataset must use the same scale_filter_mode.")
            scale_filter_mode = inherited_mode
            inherited_filter = sat_dataset.enable_scale_filter
            if enable_scale_filter is not None and enable_scale_filter != inherited_filter:
                raise ValueError("SatDataset and UAVDataset must use the same enable_scale_filter.")
            enable_scale_filter = inherited_filter
            if scale_ref_m is not None and scale_ref_m != sat_dataset.scale_ref_m:
                raise ValueError("SatDataset and UAVDataset must use the same scale_ref_m.")
            scale_ref_m = sat_dataset.scale_ref_m
        self.enable_scale_filter = False if enable_scale_filter is None else enable_scale_filter
        self.scale_filter_mode = scale_filter_mode
        if split_source is None:
            split_source = ('json' if sat_dataset is not None and sat_dataset.split_source == 'json'
                            else "csv" if sat_dataset is not None and sat_dataset.has_split_column else "generated")
        if p_split_json is None and sat_dataset is not None:
            p_split_json = getattr(sat_dataset, 'p_split_json', None)
        if split_source == 'json':
            from continuloc.datasets.fixed_splits import validate_fixed_metadata
            validate_fixed_metadata(p_split_json, 'uav', p_uavinfo_json)
        if split_source == 'json' and self.split_val_ratio != 0:
            raise ValueError('Fixed train/test JSON requires split_val_ratio=0; do not resplit fixed membership')
        self.enable_edge_filter = True if enable_edge_filter is None else enable_edge_filter
        if sat_dataset is not None:
            if Path(p_uav_geocsv).resolve() != Path(sat_dataset.p_uav_geocsv).resolve():
                raise ValueError('SatDataset and UAVDataset must use the same geo CSV')
            if split_source == 'json' and Path(p_split_json).resolve() != Path(sat_dataset.p_split_json).resolve():
                raise ValueError('SatDataset and UAVDataset must use the same split JSON')
            if split_source != ('json' if sat_dataset.split_source == 'json' else
                                'csv' if sat_dataset.has_split_column else 'generated'):
                raise ValueError('SatDataset and UAVDataset must use the same split source')
            if self.split_mode != sat_dataset.split_mode:
                raise ValueError('SatDataset and UAVDataset must use the same split mode')
            if split_profile is not None and split_profile != sat_dataset.sample_selection.get('filter_profile'):
                raise ValueError('SatDataset and UAVDataset must use the same split_profile')
            selection = copy.deepcopy(sat_dataset.sample_selection)
        else:
            selection = _resolve_sample_selection(
                df, self.split_mode, self.split_train_ratio, getattr(self, 'geo_res_m', 1.0), self.name,
                scale_ref_m=scale_ref_m, enable_scale_filter=self.enable_scale_filter,
                split_source=split_source, scale_filter_mode=self.scale_filter_mode,
                p_split_json=p_split_json, p_uav_geocsv=p_uav_geocsv, split_profile=split_profile,
                enable_edge_filter=self.enable_edge_filter)
        split_info = selection["split_info"]
        self.split_train_ratio = float(split_info.get('train_ratio', self.split_train_ratio))
        self.has_split_column = bool(split_info["has_split_column"])
        self.active_split_column = split_info["column_name"]
        self.split_source = 'json' if split_source == 'json' else ("csv_column" if self.has_split_column else "generated")
        self.valid_mask = selection["valid_mask"]
        self.selected_mask = selection["selected_mask"]
        self.scale_diagnostics = selection["diagnostics"]
        self.scale_ref_m = selection["scale_ref_m"]
        scale_mask = self.selected_mask
        if sat_dataset is not None and not np.array_equal(scale_mask, sat_dataset.selected_mask):
            raise ValueError("SatDataset and UAVDataset must select the same CSV rows before edge filtering.")
        uav_h_cover_m = np.asarray(df['h_cover_m'], dtype=float)

        scale_mask = np.asarray(scale_mask, dtype=bool)
        self.uav_row_indices = np.flatnonzero(scale_mask).astype(np.int64)
        self.uav_df_filtered = self.uav_df.iloc[self.uav_row_indices].copy().reset_index(drop=True)
        if self.has_split_column:
            self.uav_split_labels = np.asarray(split_info["split_labels"], dtype=object)[scale_mask]
        else:
            self.uav_split_labels = None

        filename_column = 'filename' if 'filename' in self.uav_df.columns else 'name'
        uav_names = self.uav_df[filename_column][scale_mask]
        uavimgs_dir = self.uavinfo_dict['uavimgs_dir']
        if uav_image_layout is None:
            if 'visloc' in dataset_name.lower():
                uav_image_layout = 'visloc_numbered'
            elif ('neuloc' in dataset_name.lower()) or ('wingtra' in dataset_name.lower()):
                uav_image_layout = 'flat'
        self.uavimg_paths = _resolve_uav_image_paths(uavimgs_dir, uav_names, uav_image_layout)
        # keep lat/lon aligned with the filtered UAV list
        self.uav_latlons = np.stack([self.uav_df['latitude'], self.uav_df['longitude']], axis=1)[scale_mask]
        self.uav_rots = np.deg2rad(np.array(self.uav_df['rotdeg_fm_north_anticlock'][scale_mask]))
        self.uav_scales = np.array(uav_h_cover_m[scale_mask] / self.scale_ref_m)

        if 'geo_rc_epsg_code' in  self.uavinfo_dict.keys():
            self.epsg_code = int(self.uavinfo_dict['geo_rc_epsg_code'])
            self.uav_georcs = np.stack([self.uav_df[f'geo_row_proj{self.epsg_code}'],self.uav_df[f'geo_col_proj{self.epsg_code}']], axis=1)
            self.uav_georcs = self.uav_georcs[scale_mask]

        if sat_dataset is not None:
            self.sat_dataset = sat_dataset
            self.uav_nrcs = sat_dataset.transfrom_georc_to_nrc(self.uav_georcs,dtype=np.float32,source_epsg_code=self.epsg_code)

        self.uav_nrcs_torch = torch.from_numpy(self.uav_nrcs).to(device=self.device, dtype=torch.float32)
        self.uav_rots_torch = torch.from_numpy(self.uav_rots).to(device=self.device, dtype=torch.float32)[...,None]
        self.uav_scales_torch = torch.from_numpy(self.uav_scales).to(device=self.device, dtype=torch.float32)[...,None]
        self.uav_coords_4d_torch = torch.concatenate([self.uav_nrcs_torch, self.uav_rots_torch, self.uav_scales_torch], dim=-1)
        self.split_uav_dataset(train_ratio=self.split_train_ratio, split_mode=self.split_mode)

        self.switch_stage(stage)

        # config transform for uavimgs
        self.imgsize2net = imgsize2net
        self.use_augmentation = use_augmentation
        self.pad_mode = str(pad_mode).lower() if pad_mode is not None else None

        # Test transform without augmentation
        self.uav_transform_test = mk_pil_transform(
            imgsize2net=self.imgsize2net,
            mean=self.uavinfo_dict['mean'], std=self.uavinfo_dict['std'],
            center_crop=True)

        # Training transform selected by use_augmentation
        if self.use_augmentation:
            # Enable data augmentation.
            self.uav_transform_train = mk_pil_transform_with_params(
                mean=self.uavinfo_dict['mean'], std=self.uavinfo_dict['std'],
                imgsize2net=self.imgsize2net,
                rand_rot=True, # This parameter also changes the coordinate labels.
                rand_scale=True, scale_range=(0.95, 1.05), # scale_factor > 1 zooms in, reducing the scale coordinate.
                rand_affine=True, affine_para={'degrees': 0, 'translate': (0.0, 0.0), 'scale': (1., 1.), 'shear': 10}, # Keep coordinate labels unchanged while adding robustness.
                rand_erase=True, center_crop=True, rand_crop=False,
                pad_mode=self.pad_mode,
                geometry_method=query_geometry_method,
                prefilter_resolution_factor=query_prefilter_resolution_factor)
        else:
            # Without augmentation, use the test transform directly.
            self.uav_transform_train = self.uav_transform_test


    """funcs about handling uavings:"""
    def split_uav_dataset(self, train_ratio=0.9, split_mode='segment'):
        if not self.has_split_column and not (0 < train_ratio < 1 and
                0 <= self.split_val_ratio < 1 - train_ratio - 1e-12):
            raise ValueError("Generated splits require train > 0, val >= 0, train + val < 1")
        if self.has_split_column:
            split_labels = np.asarray(self.uav_split_labels, dtype=object)
            train_indices = np.flatnonzero(split_labels == "train").astype(np.int64)
            test_indices = np.flatnonzero(split_labels == "test").astype(np.int64)
        else:
            train_indices, test_indices = _compute_split_indices(
                len(self.uavimg_paths), train_ratio=train_ratio, split_mode=split_mode
            )
        from continuloc.datasets.validation_split import split_validation
        explicit_val = (np.flatnonzero(split_labels == "val").astype(np.int64)
                        if self.has_split_column else np.empty(0, dtype=np.int64))
        if not np.isfinite(self.split_val_ratio) or not 0 <= self.split_val_ratio < 1:
            raise ValueError("split_val_ratio must be finite and in [0, 1)")
        if len(explicit_val):
            val_indices = explicit_val
            self.validation_split_source = "csv_column"
        else:
            val_indices, test_indices = split_validation(
                train_indices, test_indices, self.split_val_ratio, split_mode)
            self.validation_split_source = "generated" if len(val_indices) else "disabled"
        self.n_train, self.n_val, self.n_test = map(len, (train_indices, val_indices, test_indices))
        self.train_ratio = float(train_ratio)
        self.split_mode = str(split_mode).strip().lower()
        eval_indices = np.sort(np.concatenate([val_indices, test_indices]))
        self.eval_split_labels = np.where(np.isin(eval_indices, val_indices), "val", "test")
        for name, indices in (("train", train_indices), ("val", val_indices),
                              ("test", test_indices), ("eval", eval_indices)):
            setattr(self, name + "_indices", indices)
            setattr(self, "uavimg_paths_" + name, [self.uavimg_paths[int(i)] for i in indices])
            setattr(self, "uav_lonlats_" + name, self.uav_latlons[indices])
            rows = self.uav_row_indices[indices]
            setattr(self, "uav_row_indices_" + name, rows)
            setattr(self, "uav_df_" + name, self.uav_df.iloc[rows].copy().reset_index(drop=True))
            setattr(self, "uav_coords_4d_torch_" + name, self.uav_coords_4d_torch[indices])

    """funcs about get item:"""
    def _getitem_train(self,index):
        #1.select uavimg
        uavimg = Image.open(self.uavimg_paths_train[index])
        uavimg_q = self.uav_transform_train(uavimg)

        # Check whether augmentation is enabled.
        if self.use_augmentation and hasattr(self.uav_transform_train, 'get_params'):
            # With augmentation, obtain transformation parameters and apply them to coordinates.
            params = self.uav_transform_train.get_params()
            coords_augmented = apply_augment_to_coords(
                self.uav_coords_4d_torch_train[index],
                rotation_deg=params['rotation_deg'],
                scale_factor=params['scale']
            )
            return uavimg_q, coords_augmented
        else:
            # Without augmentation, return the original coordinates.
            coords = self.uav_coords_4d_torch_train[index]
            return uavimg_q, coords

    def _getitem_test(self,index):
        #1.select uavimg
        uavimg = Image.open(getattr(self, "uavimg_paths_" + self.stage)[index])
        uavimg_q = self.uav_transform_test(uavimg)
        coords = getattr(self, "uav_coords_4d_torch_" + self.stage)[index]
        return uavimg_q,coords

    def switch_stage(self,stage='train'):
        if stage not in {'train', 'val', 'test', 'eval'}:
            raise ValueError(f'Unsupported stage: {stage}')
        self.stage = stage
        if stage=='train':
            self._getitem = self._getitem_train
            self.dataset_len = len(self.uavimg_paths_train)
        else:
            self._getitem = self._getitem_test
            self.dataset_len = len(getattr(self, "uavimg_paths_" + stage))

    def filter_by_sat_sampling_range(self, sat_dataset, include_scale=True, include_rot=False, eps=1e-6):
        """Filter UAV samples to the normalized satellite sampling bounds.

        Args:
            sat_dataset: SatDataset with nr2sample_range, nc2sample_range, and related fields.
            include_scale: Also constrain scale (default True).
            include_rot: Also check rotation bounds (default False).
            eps: Tolerance added to the boundaries.

        Returns:
            dict: Counts under the keys 'kept' and 'dropped'."""
        if not hasattr(self, 'uav_nrcs'):
            raise ValueError("uav_nrcs 未初始化，请在构造 UAVDataset 时传入 trans_georc2nrc_func。")
        if not hasattr(sat_dataset, 'nr2sample_range') or not hasattr(sat_dataset, 'nc2sample_range'):
            raise ValueError("sat_dataset 缺少 nr2sample_range / nc2sample_range。")

        nr_min, nr_max = sat_dataset.nr2sample_range
        nc_min, nc_max = sat_dataset.nc2sample_range

        mask = (self.uav_nrcs[:, 0] >= nr_min - eps) & (self.uav_nrcs[:, 0] <= nr_max + eps)
        mask &= (self.uav_nrcs[:, 1] >= nc_min - eps) & (self.uav_nrcs[:, 1] <= nc_max + eps)

        if include_scale and hasattr(sat_dataset, 'satimgsize_scale_to_ref_m_boundary'):
            s_min, s_max = sat_dataset.satimgsize_scale_to_ref_m_boundary
            mask &= (self.uav_scales >= s_min - eps) & (self.uav_scales <= s_max + eps)

        if include_rot:
            if hasattr(sat_dataset, 'coords_4d_bounds') and 'rot' in sat_dataset.coords_4d_bounds:
                rot_min, rot_max = sat_dataset.coords_4d_bounds['rot']
            else:
                rot_min, rot_max = (-np.pi, np.pi)
            mask &= (self.uav_rots >= rot_min - eps) & (self.uav_rots <= rot_max + eps)

        n_before = len(mask)
        n_after = int(mask.sum())
        if n_after == n_before:
            return {'kept': n_after, 'dropped': 0}

        def _mask_list(seq):
            return [item for item, keep in zip(seq, mask) if keep]

        # Apply the filter.
        self.uavimg_paths = _mask_list(self.uavimg_paths)
        self.uav_row_indices = self.uav_row_indices[mask]
        self.uav_df_filtered = self.uav_df.iloc[self.uav_row_indices].copy().reset_index(drop=True)
        if hasattr(self, 'uav_split_labels') and self.uav_split_labels is not None:
            self.uav_split_labels = self.uav_split_labels[mask]
        self.uav_latlons = self.uav_latlons[mask]
        if hasattr(self, 'uav_georcs'):
            self.uav_georcs = self.uav_georcs[mask]
        self.uav_nrcs = self.uav_nrcs[mask]
        self.uav_rots = self.uav_rots[mask]
        self.uav_scales = self.uav_scales[mask]

        return {'kept': n_after, 'dropped': n_before - n_after}

    def __getitem__(self, index):
        return self._getitem(index)


    def __len__(self):
        return  self.dataset_len

    """funcs for debugging"""
    def denormalize_img(self,img_tensor):
        if img_tensor.device.type != 'cpu':
            img_tensor = img_tensor.cpu()
        img_np = img_tensor * torch.tensor(self.uavinfo_dict['std'])[:,None,None]+torch.tensor(self.uavinfo_dict['mean'])[:,None,None]
        img_np = img_np.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)
        return img_np


def export_scene_attributes(
        p_satinfo_json,
        p_uav_geocsv,
        output_json,
        imgsize2net=224,
        name=None,
        **kwargs,
):
    sat_dataset = SatDataset(
        p_satinfo_json=p_satinfo_json,
        p_uav_geocsv=p_uav_geocsv,
        imgsize2net=imgsize2net,
        name=name,
        **kwargs,
    )
    uav_csv_dir = os.path.dirname(p_uav_geocsv)
    if os.path.basename(uav_csv_dir) == 'uavimgs_info':
        paired_satimgs_root = os.path.dirname(uav_csv_dir)
    else:
        paired_satimgs_root = uav_csv_dir
    scene_attrs = {
        'name': sat_dataset.name,
        'p_satinfo_json': p_satinfo_json,
        'p_uav_geocsv': p_uav_geocsv,
        'imgsize2net': int(imgsize2net),
        'geo_res_m': float(sat_dataset.geo_res_m),
        'scale_ref_m': float(sat_dataset.scale_ref_m),
        'satimgsize2crop_mean': float(sat_dataset.satimgsize2crop_mean),
        'satimgsize2crop_mean_int': int(sat_dataset.satimgsize2crop_mean_int),
        'paired_satimgs_dir': os.path.join(
            paired_satimgs_root,
            f"satimgs_h{int(sat_dataset.satimgsize2crop_mean_int)}",
        ),
        'halfimg_radius_nrc': float(sat_dataset.halfimg_radius_nrc),
        'halfimg_radius_meter': float(sat_dataset.halfimg_radius_meter),
        'nrc2meter_factor': float(sat_dataset.halfimg_radius_meter / sat_dataset.halfimg_radius_nrc),
    }
    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(scene_attrs, f, indent=2)
    return scene_attrs



if __name__ == '__main__':
    sat_dataset = SatDataset(
        p_satinfo_json='/home/data/zwk/data_uavimgs_wingtra/Zurich/zurich_blocks12_proj2056_res03m.json',
        p_uav_geocsv='/home/data/zwk/data_uavimgs_wingtra/Zurich/uavimgs_info/uavimgs_geo_corrected_gim_dkm.csv',
        imgsize2net=224,
        name='wingtra',
    )

    sat_dataset = SatDataset(
        p_satinfo_json='/home/data/zwk/dataset_UAV-VisLoc/04/satellite04_epsg32650_res03m_multi_tifs.json',
        p_uav_geocsv='/home/data/zwk/dataset_UAV-VisLoc/04/uavimgs_geo_corrected_epsg32650_res03m_gim_dkm_h1275.csv',
        imgsize2net=224,
    )

    uav_dataset = UAVDataset(
        p_uavinfo_json = '/home/data/zwk/dataset_UAV-VisLoc/04/uavimgs_metainfo.json',
        p_uav_geocsv='/home/data/zwk/dataset_UAV-VisLoc/04/uavimgs_geo_corrected_epsg32650_res03m_gim_dkm_h1275.csv',
        trans_georc2nrc_func = sat_dataset.transfrom_georc_to_nrc,
        sat_dataset=sat_dataset,
    )

    for i in range(5):
        try:
            data = uav_dataset[i]
        except Exception as e:
            print(f"加载样本 {i} 时出错: {e}")
            # Stop here or log the error, then inspect the corresponding file or annotation.
            break
