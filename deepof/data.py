"""Data structures for preprocessing and wrangling of motion tracking output data. This is the main module handled by the user.

There are three main data structures to pay attention to:
- :class:`~deepof.data.Project`, which serves as a configuration hub for the whole pipeline
- :class:`~deepof.data.Coordinates`, which acts as an intermediary between project configuration and data, and contains
a plethora of processing methods to apply, and
- :class:`~deepof.data.TableDict`, which is the main data structure to store the data, having experiment IDs as keys
and processed time-series as values in a dictionary-like object.

For a detailed tutorial on how to use this module, see the advanced tutorials in the main section.
"""
# @author lucasmiranda42 and NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof
# encoding: utf-8
# module deepof

#bug fix for linux cv2 issue
import os
import sys
import subprocess
import cv2

def is_display_available(): # pragma: no cover
    # Explicit headless mode, e.g. for tests on machines with a display (set DEEPOF_HEADLESS=1)
    if os.environ.get("DEEPOF_HEADLESS", "").lower() in ("1", "true", "yes"):
        return False
    # Check for Linux and X display
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        return False
    
    # Test OpenCV in a subprocess to avoid crashing the main script
    check_script = """
import cv2
try:
    cv2.imshow('test', 1)
    cv2.waitKey(1)
    cv2.destroyAllWindows()
except Exception:
    exit(1)
exit(0)
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", check_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=5
        )
        return result.returncode == 0
    except:
        return False

DISPLAY_AVAILABLE = is_display_available()
if DISPLAY_AVAILABLE: # pragma: no cover
    cv2.imshow("test",1)
    cv2.waitKey(1)
    cv2.destroyAllWindows()
else:
    print("Display not available, skipping cv2 init.")


import copy
import pickle
import posixpath
import re
import shutil
import warnings
from shutil import rmtree
from time import time
from typing import Any, Dict, List, NewType, Tuple, Union, Optional, Sequence, Mapping
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import psutil

import umap
from natsort import os_sorted
from sklearn import random_projection
from sklearn.decomposition import KernelPCA
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)
from tqdm import tqdm

import deepof.annotation_utils
from deepof.config import PROGRESS_BAR_FIXED_WIDTH, ROI_COLORS, suppress_warnings_context, DistanceUnit, BitPrecision
from deepof.config import DEEPOF_VERSION
#import deepof.clustering.models_new
import deepof.clustering.training
import deepof.utils
import deepof.arena_utils
import deepof.custom_gui
import deepof.skeleton
import deepof.visuals
from deepof.utils import time_to_seconds, seconds_to_time
from deepof.visuals_utils import _preprocess_time_bins
from deepof.data_loading import get_dt, save_dt
import deepof.data_manager
from concurrent.futures import ThreadPoolExecutor


# SET DEEPOF VERSION
current_deepof_version = DEEPOF_VERSION

# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)

# CLASSES FOR PREPROCESSING AND DATA WRANGLING


def _rebase_duckdb_paths(obj: Any, old_root: str, project_name: str, new_root: str) -> Tuple[int, int]:
    """Point the stored DuckDB paths ({"duckdb_file": ..., "table": ...}) in obj to the project folder new_root.

    Stored paths are built from the working directory at creation time (e.g. ".\\project\\Tables\\A1\\database.duckdb"
    on Windows), so a project moved to another folder, working directory or OS can not find its tables. The part after
    old_root (former project folder), or else after the last path segment equal to project_name, is joined to new_root.
    Walks dicts, lists and tuples recursively and edits the dicts in place. Returns (rebased, not matched) counts.
    """
    def segments(path):
        return [s for s in posixpath.normpath(str(path).replace("\\", "/")).split("/") if s not in ("", ".")]

    old_segments = segments(old_root)
    counts = [0, 0]
    seen = set()

    def walk(item):
        if id(item) in seen:
            return
        seen.add(id(item))
        if isinstance(item, dict):
            if isinstance(item.get("duckdb_file"), str):
                parts = segments(item["duckdb_file"])
                if old_segments and parts[:len(old_segments)] == old_segments:
                    rest = parts[len(old_segments):]
                elif project_name in parts:
                    rest = parts[len(parts) - parts[::-1].index(project_name):]
                else:
                    counts[1] += 1
                    return
                item["duckdb_file"] = os.path.join(new_root, *rest)
                counts[0] += 1
                return
            for value in item.values():
                walk(value)
        elif isinstance(item, (list, tuple)):
            for value in item:
                walk(value)

    walk(obj)
    return counts[0], counts[1]


def load_project(
        project_path: str,
        animal_ids: List = None,
        arena: str = "polygonal-autodetect",
        bodypart_graph: Union[str, dict] = "deepof_14",
        iterative_imputation: str = "partial",
        exclude_bodyparts: List = tuple([""]),
        exp_conditions: dict = None,
        start_markers: dict = None,
        remove_outliers: bool = True,
        interpolation_limit: int = 5,
        interpolation_std: int = 3,
        outlier_test: str = "moving_average",
        likelihood_tol: float = 0.75,
        animal_presence_threshold: float = 0.5,
        model: str = "mouse_topview",
        project_name: str = "deepof_project",
        video_path: str = None,
        table_path: str = None,
        rename_bodyparts: list = None,
        sam_checkpoint_path: str = None,
        smooth_alpha: float = 0,
        table_format: str = "autodetect",
        video_format: str = ".mp4",
        video_scale: int = 1,
        number_of_rois = 0,
        fast_implementations_threshold: int = 50000,
        bit_precision: int = None,) -> coordinates:  # pragma: no cover
    """Load a pre-saved pickled Coordinates object. Will update Coordinate objects from older versions of deepof (down to 0.7) to work with this version. 
    Very old projects will be recreated during loading with the current version of Deepof. For this purpose input arguments can be set just as in a recular project definition.

    Args:

        animal_ids (list): list of animal ids.
        arena (str): arena type. Can be one of "circular-autodetect", "circular-manual", "polygonal-autodetect", or "polygonal-manual".
        bodypart_graph (str): body part scheme to use for the analysis. Defaults to None, in which case the program will attempt to select it automatically based on the available body parts.
        iterative_imputation (str): whether to use iterative imputation for occluded body parts, options are "full" and "partial". if set to None, no imputation takes place.
        exclude_bodyparts (list): list of bodyparts to exclude from analysis.
        exp_conditions (dict): dictionary with experiment IDs as keys and experimental conditions as values.
        start_markers (dict): dictionary with experiment IDs as keys and start markers as values.
        remove_outliers (bool): whether outliers should be removed during project creation.
        interpolation_limit (int): linear interpolation fills up to this many missing frames from each end of a gap (gaps of up to twice this length are closed).
        interpolation_std (int): maximum number of standard deviations to interpolate.
        outlier_test (str): outlier test of remove_outliers (deepof.utils.mask_outliers): "moving_average" (default) or
            "spike" (positions that jump away and come back within two frames; does not flag fast genuine
            movement).
        likelihood_tol (float): likelihood threshold for outlier detection.
        animal_presence_threshold (float): Threshold for the quality of the tracking. If the quality is below this threshold, the animal is considered to be absent.
        model (str): model to use for pose estimation. Defaults to 'mouse_topview' (as described in the documentation).
        project_name (str): name of the current project.
        project_path (str): path to the folder containing the motion tracking output data.
        video_path (str): path where to find the videos to use. If not specified, deepof, assumes they are in your project path.
        table_path (str): path where to find the tracks to use. If not specified, deepof, assumes they are in your project path.
        rename_bodyparts (list): list of names to use for the body parts in the provided tracking files. The order should match that of the columns in your DLC tables or the node dimensions on your (S)LEAP .npy files.
        sam_checkpoint_path (str): path to the checkpoint file for the SAM model. If not specified, the model will be saved in the installation folder.
        smooth_alpha (float): smoothing intensity (Savitzky-Golay filter of degree 15 - smooth_alpha over 15 frames). The higher the value, the more smoothing. 0 (default): no smoothing (1 hardly changes the data and spreads every missing value to +-7 frames).
        table_format (str): format of the table. Defaults to 'autodetect', but can be set to "csv" or "h5" for DLC output, and "npy", "slp" or "analysis.h5" for (S)LEAP.
        video_format (str): video format. Defaults to '.mp4'.
        video_scale (int): diameter of the arena in mm (if the arena is round) or length of the first specified arena side (if the arena is polygonal).            
        number_of_rois (int): number of behavior rois to be drawn during project creation, default = 0,
        fast_implementations_threshold (int): If the total number of frames in the project is larger than this, numba implementations of all functions with a numba option will be used.
        bit_precision (int): Minimum bit precision used for the biggest tables. Default is None for auto precision (64 and gets decreased for large projects). Can be manually set to 32 or 64

    Returns:
        coordinates (deepof_coordinates): Pre-run coordinates object.

    """
    with open(
        os.path.join(project_path, "Coordinates", "deepof_coordinates.pkl"), "rb"
    ) as handle:
        coordinates = pickle.load(handle)

    # Stored table paths are relative to the working directory at creation time (with that OS' separators)
    project_dir = os.path.abspath(project_path)
    rebased, unmatched = _rebase_duckdb_paths(
        coordinates.__dict__,
        os.path.join(getattr(coordinates, "_project_path", ""), getattr(coordinates, "_project_name", "")),
        getattr(coordinates, "_project_name", os.path.basename(project_dir)),
        project_dir,
    )
    if unmatched:
        warnings.warn(f"{unmatched} of {rebased + unmatched} stored table paths could not be assigned to the project "
                      f"folder {project_dir} and were left unchanged.")

    coordinates._project_path = os.path.split(project_path[0:-1])[0]
    # Small fix for compatibility of pre 0.9 versions
    if not (hasattr(coordinates, "_bit_precision")):
        coordinates._bit_precision = BitPrecision.parse(64)
    if not (hasattr(coordinates, "_custom_behaviors")):
            coordinates._custom_behaviors = None
            coordinates._custom_continuous_behavior_names=[]
    if not (hasattr(coordinates, "_animal_presence_threshold")):
            coordinates._animal_presence_threshold = 0.5
    if not (hasattr(coordinates, "_likelihood_tolerance")):
            coordinates._likelihood_tolerance = likelihood_tol
    if not (hasattr(coordinates, "_start_markers")):        
            coordinates._start_markers = None
    # Error for not compatible versions
    if not (hasattr(coordinates, "_run_numba")): 

        raise ValueError(
            """You are trying to load a deepOF project that was created with version 0.6.x or earlier.\n
            These older versions are not compatible with the current version"""
        )  # pragma: no cover
    # Compatibility fixes versions 0.7.0 to 0.7.2
    if isinstance(coordinates._table_paths, List):
        
        print(f"Initiate project upgrade to 0.9")
        print(f"IMPORTANT: The following original input options cannot be transferred and the following values will be used:")
        print(f"(you can change these values using load_project input variables)")
        print(f"- iterative_imputation: " + str(iterative_imputation))
        print(f"- remove_outliers: " + str(remove_outliers))
        print(f"- interpolation_limit: " + str(interpolation_limit))
        print(f"- interpolation_std: " + str(interpolation_std))
        print(f"- likelihood_tol: " + str(likelihood_tol))
        print(f"- model: " + str(model))
        print(f"- rename_bodyparts: " + str(rename_bodyparts))
        print(f"- sam_checkpoint_path: " + str(sam_checkpoint_path))
        print(f"- smooth_alpha: " + str(smooth_alpha))
        print(f"- fast_implementations_threshold: " + str(fast_implementations_threshold))

        #get file endings
        table_extension=".h5"
        video_extension=".mp4"

        redone_project = deepof.data.Project(
            animal_ids=coordinates._animal_ids,
            arena=coordinates._arena,
            bodypart_graph=coordinates._bodypart_graph, 
            iterative_imputation=iterative_imputation,
            exclude_bodyparts = coordinates._excluded,
            exp_conditions=coordinates._exp_conditions,
            start_markers=None,
            remove_outliers = remove_outliers,
            interpolation_limit = interpolation_limit,
            interpolation_std = interpolation_std,
            outlier_test = outlier_test,
            likelihood_tol = likelihood_tol,
            animal_presence_threshold = coordinates._animal_presence_threshold,
            model = model,
            project_name=coordinates._project_name,
            project_path=project_path,
            video_path=os.path.join(project_path, 'Videos'),
            table_path=os.path.join(project_path, 'Tables'),
            rename_bodyparts=rename_bodyparts,
            sam_checkpoint_path=sam_checkpoint_path,
            smooth_alpha=smooth_alpha,
            table_format=table_extension,
            video_format=video_extension,
            video_scale=str(coordinates._arena_dims)+ " mm",
            number_of_rois = number_of_rois,
            fast_implementations_threshold=fast_implementations_threshold,
            bit_precision=bit_precision
        )

        coordinates=redone_project.create(force=True)

    return coordinates


# Per-animal datasets (get_graph_dataset(per_animal=True)): keys of the pooled windows are "<video>::<animal>"
PER_ANIMAL_SEP = "::"


def _strip_animal_prefix(name, animal: str):
    """Column name (string or tuple of strings) without the id prefix "<animal>_" of its parts."""
    prefix = f"{animal}_"
    strip = lambda s: s[len(prefix):] if isinstance(s, str) and s.startswith(prefix) else s
    if isinstance(name, str) and name.startswith("('") and name.endswith(")"):  # tuple name stored as text
        parts = [part.strip(" '\"") for part in name[1:-1].split(",") if part.strip()]
        return str(tuple(strip(part) for part in parts))
    return tuple(strip(s) for s in name) if isinstance(name, tuple) else strip(name)


# Preprocessing choices of get_graph_dataset that changed in deepof 0.9.1: (default for new data, behaviour of data
# prepared before). A preprocessing with the scaler of earlier data (pretrained_scaler without the key) keeps the
# earlier behaviour, so that models trained on it get the inputs they were trained on.
PREPROCESSING_CHOICES = {"social_absent_partner": ("zero", "interpolate"), "centered_speed": (False, False)}


def resolve_preprocessing_choices(explicit: dict, pretrained_scaler: Optional[dict] = None) -> dict:
    """The preprocessing choices of get_graph_dataset (PREPROCESSING_CHOICES): as given, else as stored in
    pretrained_scaler, else the earlier behaviour for a scaler of data prepared before they existed, else (new data)
    the current default."""
    out = {}
    for name, (default, before) in PREPROCESSING_CHOICES.items():
        value = explicit.get(name)
        if value is None:
            if isinstance(pretrained_scaler, dict) and name in pretrained_scaler:
                value = pretrained_scaler[name]
            else:
                value = before if pretrained_scaler is not None else default
        out[name] = value
    if out["social_absent_partner"] not in ("zero", "interpolate"):
        raise ValueError(f"social_absent_partner needs to be \"zero\" or \"interpolate\", got "
                         f"{out['social_absent_partner']!r}")
    out["centered_speed"] = bool(out["centered_speed"])
    return out


def animal_scaler(global_scaler: Optional[dict], animal: str) -> Optional[dict]:
    """The global scaler of a per_animal dataset for one animal: the same standardization, with the body lengths of
    this animal ({video: {"": length}}). Scalers of other datasets are returned unchanged."""
    if not global_scaler or not global_scaler.get("per_animal"):
        return global_scaler
    return dict(global_scaler, body_length=(global_scaler.get("body_length") or {}).get(animal) or {})


def _save_replacing_table(data, table_path, return_path: bool):
    """Save data as a replacement for a table loaded with get_dt(..., return_path=True).

    The new table reuses the old name without DataManager's type suffix ("__npy"/"__npz"), which save_dt adds again
    for the new data (e.g. "<key>_preprocessed__npy" -> "<key>_preprocessed__npz" instead of "..__npy__npz"). The
    replaced table is dropped afterwards, so the data is not stored twice.
    """
    if not isinstance(table_path, dict):
        return save_dt(data, table_path, return_path)
    db_file, old_table = table_path.get("duckdb_file"), table_path.get("table")
    base_name = re.sub(r"(__np[yz])+$", "", old_table)
    entry = save_dt(data, os.path.join(os.path.dirname(db_file), base_name), return_path)
    if return_path and entry["table"] != old_table:
        with deepof.data_manager.DataManager(db_file, create=False) as manager:
            manager.drop(old_table)
    return entry


def _merge_animal_conditions(old: dict, new: dict, exp_conditions: dict):
    """Merge animal-level conditions when extending a project.

    They are only kept if they cover every experiment with video-level conditions; otherwise they are
    dropped with a warning and only the video-level conditions remain.
    """
    if old is None and new is None:
        return None
    merged = {**(old or {}), **(new or {})}
    if exp_conditions is None or set(merged.keys()) != set(exp_conditions.keys()):
        warnings.warn(
            "Animal-level conditions do not cover all experiments of the extended project and were dropped. "
            "Video-level conditions are kept; reload animal-level conditions for all experiments to restore them."
        )
        return None
    return merged


def _save_arena_data(
    arena_path: str,
    arena_params: dict = None,
    roi_dicts: dict = None,
    scales: dict = None,
    video_resolution: dict = None,
) -> None:
    """Persist ROI dictionaries, arena parameters, and scales to a pickle file."""
    if arena_params is None or scales is None:
        raise ValueError("Saving arena data needs arena_params and scales.")
    arena_path = Path(arena_path)
    arena_path.parent.mkdir(parents=True, exist_ok=True)

    # All three must share identical first-level keys
    k1, k2 = set(arena_params.keys()), set(scales.keys())
    # non-empty roi keys (none without ROIs; roi_dicts=None failed until 0.9.1)
    k_rois = (
        set()
        if roi_dicts is None
        else {key for key in roi_dicts.keys() if 1 in roi_dicts[key] and len(roi_dicts[key][1]) > 0}
    )
    if not (k1 == k2):  # pragma: no cover
        raise ValueError(
            "First-level (video) keys must be identical for arena_params, and scales (each arena needs a scale)."
        )
    if not (k_rois <= k1):
        raise ValueError(
            "If ROIS are present, each ROI needs to have an arena for the same key!."
        )
    roi_dicts_save = {key: roi_dicts[key] for key in k_rois}
    payload = {
        "roi_dicts": roi_dicts_save,
        "arena_params": arena_params,
        "scales": scales,
        "video_resolution": video_resolution,
    }
    with arena_path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


class Project:
    """Class for loading and preprocessing motion tracking data of individual and multiple animals.

    All main computations are handled from here.

    """

    def __init__(
        self,
        animal_ids: List = None,
        arena: str = "polygonal-autodetect",
        bodypart_graph: Union[str, dict] = "deepof_14",
        iterative_imputation: str = "partial",
        exclude_bodyparts: List = tuple([""]),
        exp_conditions: Union[str, dict] = None,
        start_markers: Union[str, dict] = None,
        remove_outliers: bool = True,
        interpolation_limit: int = 5,
        interpolation_std: int = 3,
        outlier_test: str = "moving_average",
        likelihood_tol: float = 0.75,
        animal_presence_threshold: float = 0.5,
        model: str = "mouse_topview",
        project_name: str = "deepof_project",
        project_path: str = os.path.join("."),
        video_path: str = None,
        table_path: str = None,
        rename_bodyparts: list = None,
        sam_checkpoint_path: str = None,
        smooth_alpha: float = 0,
        table_format: str = "autodetect",
        video_format: str = ".mp4",
        video_scale: str = None,
        number_of_rois: int = 0,
        frame_rate: float = None,
        fast_implementations_threshold: int = 50000,
        bit_precision: int = None,
    ):
        """Initialize a Project object.

        Args:
            animal_ids (list): list of animal ids.
            arena (str): arena type. Can be one of "circular-autodetect", "circular-manual", "polygonal-autodetect", or "polygonal-manual".
            bodypart_graph (Union[str, dict]): body part scheme to use for the analysis. Either a preset ("deepof_14" (default), "deepof_11" or "deepof_8"), a connectivity graph as dictionary ({body part: [neighbors]}), or a custom skeleton (dictionary or path to a JSON file, see deepof.skeleton) for labelling schemes that differ from the deepOF presets. "custom" opens a window to define the skeleton by clicking on a mouse schema. Custom skeletons are only supported by the unsupervised pipeline.
            iterative_imputation (str): whether to use iterative imputation for occluded body parts, options are "full" and "partial". if set to None, no imputation takes place.
            exclude_bodyparts (list): list of bodyparts to exclude from analysis.
            exp_conditions Union[str, dict]: path to .csv-file or dictionary with experiment IDs as keys and experimental conditions as values.
            start_markers Union[str, dict]: path to .csv-file or dictionary with experiment IDs as keys and start markers as values
            remove_outliers (bool): whether outliers should be removed during project creation.
            interpolation_limit (int): linear interpolation fills up to this many missing frames from each end of a gap (gaps of up to twice this length are closed).
            interpolation_std (int): maximum number of standard deviations to interpolate.
            outlier_test (str): outlier test of remove_outliers (deepof.utils.mask_outliers): "moving_average" (default) or
                "spike" (positions that jump away and come back within two frames; does not flag fast genuine
                movement).
            likelihood_tol (float): likelihood threshold for outlier detection.
            animal_presence_threshold (float): Threshold for the quality of the tracking. If the quality is below this threshold, the animal is considered to be absent.
            model (str): model to use for pose estimation. Defaults to 'mouse_topview' (as described in the documentation).
            project_name (str): name of the current project.
            project_path (str): path to the folder containing the motion tracking output data.
            video_path (str): path where to find the videos to use. If not specified, deepof, assumes they are in your project path.
            table_path (str): path where to find the tracks to use. If not specified, deepof, assumes they are in your project path.
            rename_bodyparts (list): list of names to use for the body parts in the provided tracking files. The order should match that of the columns in your DLC tables or the node dimensions on your (S)LEAP .npy files. With a custom skeleton, this is only used to name the body parts of .npy files (the renaming is part of the skeleton).
            sam_checkpoint_path (str): path to the checkpoint file for the SAM model. If not specified, the model will be saved in the installation folder.
            smooth_alpha (float): smoothing intensity (Savitzky-Golay filter of degree 15 - smooth_alpha over 15 frames). The higher the value, the more smoothing. 0 (default): no smoothing (1 hardly changes the data and spreads every missing value to +-7 frames).
            table_format (str): format of the table. Defaults to 'autodetect', but can be set to "csv" or "h5" for DLC output, and "npy", "slp" or "analysis.h5" for (S)LEAP.
            video_format (str): video format. Defaults to '.mp4'.
            video_scale (int): diameter of the arena in mm (if the arena is round) or length of the first specified arena side (if the arena is polygonal).            
            number_of_rois (int): number of behavior rois to be drawn during project creation, default = 0,
            fast_implementations_threshold (int): If the total number of frames in the project is larger than this, numba implementations of all functions with a numba option will be used.
            bit_precision (int): Minimum bit precision used for the biggest tables. Default is None for auto precision (64 and gets decreased for large projects). Can be manually set to 32 or 64
        """
        # Set version
        self.version=current_deepof_version
        # Set working paths
        self.project_path = project_path
        self.project_name = project_name
        self.video_path = video_path
        #for later separation into path to source tables and path tables generated with deepof
        self.table_path = table_path
        self.source_table_path = table_path
        self.trained_path = os.path.join(project_path, project_name, "trained_models")

        if likelihood_tol < animal_presence_threshold:
            warnings.warn(
                f"\033[38;5;208m"
                f"Your likelihood_tol: {likelihood_tol} is lower than the animal_presence_threshold: {animal_presence_threshold} Usually it is expected that \n"
                f"the tolareance for outliers to be smoothed over should be higher than for animals not being tracked. \n"
                f"\033[0m"
            )


        # Detect files to load from disk
        self.table_format = table_format
        if self.table_format != "analysis.h5":
            self.table_format = table_format.replace(".", "")
        if self.table_format == "autodetect":
            ex = [
                i
                for i in os.listdir(self.source_table_path)
                if (
                    os.path.isfile(os.path.join(self.source_table_path, i))
                    and not i.startswith(".")
                )
            ][0]
            self.table_format = ex.split(".")[-1]
        video_list = os_sorted(
            [
                vid
                for vid in os.listdir(self.video_path)
                if vid.endswith(video_format) and not vid.startswith(".")
            ]
        )
        table_list = os_sorted(
            [
                tab
                for tab in os.listdir(self.source_table_path)
                if tab.endswith(self.table_format) and not tab.startswith(".")
            ]
        )
        assert len(video_list) == len(
            table_list
        ), "Unequal number of videos and tables. Please check your file structure"

        # Turn tables and videos into dictionaries with same keys (matched by name, never by position)
        self.tables, self.videos = deepof.utils.pair_tables_and_videos(table_list, video_list)

        # Verify that all videos have the same frame rate
        fpses={}
        for key, vid in self.videos.items(): 
            current_video_cap = cv2.VideoCapture(os.path.join(self.video_path, vid))
            fps = float(current_video_cap.get(cv2.CAP_PROP_FPS))
            current_video_cap.release()
            fpses[key]=fps

        min_key, min_val = min(fpses.items(), key=lambda item: item[1])
        max_key, max_val = max(fpses.items(), key=lambda item: item[1])
        max_diff = max_val - min_val

        
        # If sampling rates deviate, confirm continued setup.
        continue_init=True
        if max_diff>=0.01:
            if DISPLAY_AVAILABLE: # pragma: no cover
                continue_init=deepof.custom_gui.confirm_action(
                    f"The sampling rates of your videos deviate significantly!\n" 
                    f"The maximum deviation is {np.round(max_val-min_val,3)} fps!\n"
                    f"If this is unexpected, we recommend to investigate this issue!\n"
                    f"Do you want to continue the project definition regardless?",
                    "Sampling Rate deviations detected!"
                        )
        if not continue_init:
            assert max_diff<0.01, f"Error, the sampling rates of your videos deviate significantly! (from {min_key}: {min_val} fps to {max_key}: {max_val} fps)"

        if max_diff>0:
            warnings.warn(
                f"\033[38;5;208m"
                f"The sampling rate of some of your videos differ. The maximum difference is {min_key}: {min_val} fps and {max_key}: {max_val} fps! Proceed with cauthion"
                f"\033[0m"
            )
        # Get frame rate
        first_key=list(self.videos.keys())[0]
        current_video_cap = cv2.VideoCapture(os.path.join(self.video_path, self.videos[first_key]))
        if frame_rate is None:
            self.frame_rate = float(current_video_cap.get(cv2.CAP_PROP_FPS)) 
        else:
            self.frame_rate = frame_rate
        current_video_cap.release()

        # Loads arena details and (if needed) detection models
        self.arena = arena
        pattern = re.compile(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)\s+\S+')
        if isinstance(video_scale, str) and pattern.fullmatch(video_scale) is not None:
            str_components=video_scale.split(" ")
            self.arena_dims=float(str_components[0])/DistanceUnit.parse(str_components[1]).factor(None)
            if self.arena_dims < 50 or self.arena_dims > 5000:
                warnings.warn(
                    f"\033[38;5;208m"
                    f"The arena dimension you entered is {self.arena_dims} mm."
                    f"If your arena is really this small or large, you can ignore this warning."
                    f"\033[0m"
                )
        else: # pragma: no cover
            raise ValueError('Error! Please enter video_scale as \"[value] [unit of measurment]\", e.g. \"200 mm\"')
        print(
            f"\033[33mInfo! Set arena dimension to {self.arena_dims} mm!\033[0m"
        )

        self.number_of_rois = number_of_rois
        self.ellipse_detection = None

        # check if there are enough frames to use numba compilation and / or use memory efficient implementations
        self.run_numba = False
        self.very_large_project = False
        video_paths = {key: os.path.join(video_path, video) for key, video in self.videos.items()}
        total_frames = deepof.utils.get_total_Frames(video_paths)
        frames_sum=np.sum(total_frames)
        frames_max=np.max(total_frames)

        if frames_sum > fast_implementations_threshold:
            self.run_numba = True
        if frames_max > 360000 or frames_sum > 900000: #roughly one 4 hour video at 25 fps or 10 hours of recording material in total
            self.very_large_project = True
        if bit_precision is None:
            self.bit_precision = BitPrecision.parse(64)
            if self.very_large_project:
                self.bit_precision = BitPrecision.parse(32)
                print(
                    f"\033[33mInfo! Large project detected! Reduced bit precision to 32 bit! (You can manually set it to 32, or 64 bit with input bit_precision.)\033[0m"
                )
        else:
            self.bit_precision = BitPrecision.parse(bit_precision)


        # Custom skeletons define renaming, derived points and graph. Otherwise, the user can rename the bodyparts
        # in his table if they deviate from the ones deepOF expects
        if isinstance(bodypart_graph, str) and bodypart_graph == "custom":
            bodypart_graph = self._define_custom_skeleton(rename_bodyparts, animal_ids)
        self.skeleton_input = deepof.skeleton.load_skeleton(bodypart_graph)
        self.skeleton = self.skeleton_input
        if self.skeleton is not None:
            if "npy" in self.table_format:
                if not isinstance(rename_bodyparts, list):
                    raise ValueError("Please provide the body part names of your .npy files with rename_bodyparts.")
                self.skeleton = deepof.skeleton.resolve_skeleton(self.skeleton, rename_bodyparts)
                rename_bodyparts_dict = {bp: self.skeleton["rename"][bp] for bp in rename_bodyparts}
            else:
                if rename_bodyparts is not None:
                    raise ValueError("With a custom skeleton, please rename body parts with its \"rename\" entry.")
                self.skeleton = deepof.skeleton.resolve_skeleton(self.skeleton)
                rename_bodyparts_dict = dict(self.skeleton["rename"])
            bodypart_graph = self.skeleton["graph"]
        else:
            rename_bodyparts_dict = self.rename_bodyparts(rename_bodyparts, self.table_format)
        

        # Init the rest of the parameters
        self.angles = True
        self.animal_ids = animal_ids if animal_ids is not None and animal_ids != "" else [""]
        if isinstance(self.animal_ids,str):
            self.animal_ids = [self.animal_ids] 
        self.areas = True
        self.bodypart_graph = bodypart_graph
        self.connectivity = None
        self.distances = "all"
        self.ego = False
        self.animal_conditions = None
        if isinstance(exp_conditions, str):
            self.load_exp_conditions(exp_conditions)
        else:
            self.exp_conditions = exp_conditions
        if isinstance(start_markers, str):
            self.load_start_markers(start_markers)
        else:
            self.start_markers = start_markers
        self.remove_outliers = remove_outliers
        self.interpolation_limit = interpolation_limit
        self.interpolation_std = interpolation_std
        if outlier_test not in ("moving_average", "spike"):
            raise ValueError(f"outlier_test needs to be \"moving_average\" or \"spike\", got {outlier_test!r}")
        self.outlier_test = outlier_test
        self.likelihood_tolerance = likelihood_tol
        self.animal_presence_threshold = animal_presence_threshold
        self.model = model
        self.smooth_alpha = smooth_alpha
        self.video_format = video_format
        self.iterative_imputation = iterative_imputation
        self.exclude_bodyparts = exclude_bodyparts
        self.segmentation_path = sam_checkpoint_path
        self.rename_bodyparts_dict = rename_bodyparts_dict

    def __str__(self):  # pragma: no cover
        """Print the object to stdout."""
        return "deepof analysis of {} videos".format(len(self.videos))

    def __repr__(self):  # pragma: no cover
        """Print the object to stdout."""
        return "deepof analysis of {} videos".format(len(self.videos))

    def set_up_project_directory(self, debug=False):
        """Create a project directory where to save all produced results."""
        # Create a project directory, as well as subfolders for videos and tables
        project_path = os.path.join(self.project_path, self.project_name)

        if (
            len(
                [
                    i
                    for i in os.listdir(self.video_path)
                    if i.endswith(self.video_format)
                ]
            )
            == 0
        ):
            raise FileNotFoundError(
                "There are no compatible videos in the specified directory."
            )  # pragma: no cover
        if (
            len(
                [
                    i
                    for i in os.listdir(self.source_table_path)
                    if i.endswith(self.table_format)
                ]
            )
            == 0
        ):
            raise FileNotFoundError(
                "There are no compatible tracks in the specified directory."
            )  # pragma: no cover

        if not os.path.exists(project_path):
            os.makedirs(project_path)
            os.makedirs(os.path.join(self.project_path, self.project_name, "Tables"))
            os.makedirs(
                os.path.join(self.project_path, self.project_name, "Coordinates")
            )
            os.makedirs(os.path.join(self.project_path, self.project_name, "Figures"))
            if self.skeleton_input is not None:
                # the skeleton as given by the user, so it can be reused for other projects
                deepof.skeleton.save_skeleton(self.skeleton_input, os.path.join(project_path, "skeleton.json"))
            if debug and "auto" in self.arena:
                os.makedirs(
                    os.path.join(
                        self.project_path, self.project_name, "Arena_detection"
                    )
                )


        else:
            raise OSError(
                "Project already exists. Delete it or specify a different name."
            )  # pragma: no cover


    def _define_custom_skeleton(self, rename_bodyparts: list, animal_ids: list) -> dict:  # pragma: no cover
        """Open the skeleton definition window for the body parts of the project's tables."""
        if not DISPLAY_AVAILABLE:
            raise RuntimeError(
                'bodypart_graph="custom" opens a window, but no display is available. Please provide the skeleton as '
                "dictionary or JSON file instead (see deepof.skeleton)."
            )
        if "npy" in self.table_format:
            if not isinstance(rename_bodyparts, list):
                raise ValueError("Please provide the body part names of your .npy files with rename_bodyparts.")
            names = rename_bodyparts
        else:
            ids = [animal_ids] if isinstance(animal_ids, str) else list(animal_ids or [""])
            table = deepof.utils.load_table(
                list(self.tables.values())[0], self.source_table_path, self.table_format, None, ids
            )
            names = list(dict.fromkeys(table.loc["bodyparts"]))
            if "individuals" not in table.index:  # remove animal id prefixes
                names = list(dict.fromkeys(
                    next((n[len(a) + 1:] for a in ids if a and n.startswith(a + "_")), n) for n in names
                ))
        skeleton = deepof.skeleton.define_skeleton(names)
        if skeleton is None:
            raise ValueError("The skeleton definition was cancelled.")
        return skeleton

    def rename_bodyparts(self, rename_bodyparts, table_format):
        rename_bodyparts_dict = None
        if rename_bodyparts is not None and isinstance(rename_bodyparts, list) and "npy" not in table_format:
            if len(rename_bodyparts) == 8:
                pattern=deepof.utils.connect_mouse(animal_ids="", graph_preset="deepof_8").nodes                            
            elif len(rename_bodyparts) == 11:
                pattern=deepof.utils.connect_mouse(animal_ids="", graph_preset="deepof_11").nodes            
            elif len(rename_bodyparts) == 14:
                pattern=deepof.utils.connect_mouse(animal_ids="", graph_preset="deepof_14").nodes            
            else: # pragma: no cover
                raise NotImplementedError(f"Number of custom bodypart names should be 8, 11 or 14 but your list has {len(rename_bodyparts)} elements!") 
            
            # Creates a dictionary assigning table bp names to corresponding deepOF bp names
            rename_bodyparts_dict = {}
            node_assignment_string = f"Your custom bodypart names will be assigned to deepOF bodyparts as follows:\n"
            for deepof_node, custom_node in zip(pattern, rename_bodyparts):
                node_assignment_string += f"{deepof_node} : {custom_node},\n"
                rename_bodyparts_dict[custom_node] = deepof_node
            node_assignment_string+=f"If this assignment is incorrect, please update your \"bodypart_names\" list with the correct order and rerun the project creation" 
            print(node_assignment_string)
        # Special case table format npy with no headers. Here rename_bodyparts functions as a list of bodypart names with only the keys being used
        elif "npy" in table_format:
            rename_bodyparts_dict={}
            for bp in rename_bodyparts:
                rename_bodyparts_dict[bp]=bp
        
        return rename_bodyparts_dict

    def load_start_markers(self, filepath): # pragma: no cover
        """Load start markers analogous to experimental conditions and do some checks"""
        self.start_markers = deepof.utils.load_start_markers(filepath, self.frame_rate)

    
    def load_exp_conditions(self, filepath):  # pragma: no cover
        """Load experimental conditions from a wide-format csv table.

        If the table has an "animal_id" column, conditions are loaded per animal and the video-level
        conditions are derived from them (see deepof.conditions).

        Args:
            filepath (str): Path to the file containing the experimental conditions.

        """
        self.exp_conditions, self.animal_conditions = deepof.utils.load_exp_conditions(
            filepath, animal_ids=self.animal_ids, return_animal_conditions=True
        )


    @property
    def distances(self):
        """Returns distances table_dict"""
        return self._distances

    @property
    def ego(self):
        """String, name of a body part. If True, computes only the distances between the specified body part and the rest."""
        return self._ego

    @property
    def angles(self):
        """Returns angles table_dict"""
        return self._angles


    def save_arena_data(self, arena_path: str, arena_params: dict = None, roi_dicts: dict = None, scales: dict = None, video_resolution: dict = None) -> None:
        """Save ROI dictionaries, arena parameters, and scales as a single pickle file.

        Args:
            arena_path (str): Output path to the .pkl file.
            arena_params (dict): arena info.
            roi_dicts (dict) roi info.
            scales (dict) scaling info.

        """
        _save_arena_data(arena_path, arena_params, roi_dicts, scales, video_resolution)


    def load_arena_data(
        self, arena_path: str, load_also_rois: bool = False
    ) -> Tuple[Dict, Dict, Dict, Dict]:
        """Load ROI dictionaries, arena parameters, and scales from a pickle file, with checks.

        Args:
            arena_path (str): Path to the .pkl file to load.
            load_also_rois (bool): If False, skip ROI loading/validation and return roi_dicts as None.

        Returns:
            (roi_dicts, arena_params, scales):
                roi_dicts is None if load_arena_only is True, otherwise the (possibly truncated) ROI dict.
                arena_params and scales are always returned.
        """
        # Check if exists
        arena_path = Path(arena_path)
        if not arena_path.exists() or not arena_path.is_file(): # pragma: no cover
            raise FileNotFoundError(f"Arena file not found: {arena_path}")

        with arena_path.open("rb") as f:
            data = pickle.load(f)

        # Extract data
        if isinstance(data, dict) and {"roi_dicts", "arena_params", "scales"} <= set(data.keys()):
            roi_dicts = data["roi_dicts"]
            arena_params = data["arena_params"]
            scales = data["scales"]
            video_resolution = data.get("video_resolution")
        elif isinstance(data, (tuple, list)) and len(data) == 4:
            roi_dicts, arena_params, scales, video_resolution = data
        else:  # pragma: no cover
            raise ValueError(
                "Invalid arena pickle format. Expected dict with keys "
                "{'roi_dicts','arena_params','scales'} or a (roi_dicts, arena_params, scales) tuple."
            )
        
        expected_keys=set(arena_params.keys())
        if expected_keys != set(scales.keys()) or (roi_dicts is not None and not set(roi_dicts.keys()) <= expected_keys):
            raise ValueError("Arena objects have deviating keys, could not load arena info.")
        if expected_keys.isdisjoint(set(self.tables.keys())):
            raise KeyError("None of the keys in the current project and the loaded arenas match!")

        # If arena-only: skip ROI checks and do not return ROI dicts
        if not load_also_rois:
            roi_dicts = None
        elif not roi_dicts:  # a file without ROIs (an IndexError / TypeError until 0.9.1)
            warnings.warn("\033[38;5;208m\nWarning! The arena file contains no ROIs, only the arenas are loaded.\n\033[0m")
            roi_dicts = None
        else:
            roi_dicts = self._check_loaded_roi_count(roi_dicts)

        # Videos missing in the file get empty arenas / ROIs (after the ROI count check, which until 0.9.1 could look at
        # such an empty ROI object instead of the loaded ROIs)
        if expected_keys != set(self.tables.keys()):
            warning_message = (
                "\033[38;5;208m\n"
                f"Warning! Keys of loaded arenas and current project do not fully match. Only matching share of keys will be loaded!.\n"
                "\033[0m"
            )
            warnings.warn(warning_message)
            roi_dicts = ({k: roi_dicts.get(k, {r + 1: [] for r in range(self.number_of_rois)}) for k in self.tables}
                         if roi_dicts is not None else None)
            arena_params = {k: arena_params.get(k, []) for k in self.tables}
            scales = {k: scales.get(k, None) for k in self.tables}
            video_resolution = {k: video_resolution.get(k, None) for k in self.tables} if video_resolution is not None else None

        return roi_dicts, arena_params, scales, video_resolution

    def _check_loaded_roi_count(self, roi_dicts: dict) -> dict:
        """Warns if the ROIs of a loaded arena file are not self.number_of_rois and cuts surplus ones."""
        # ROI count check (based on first video key)
        available_rois = list(roi_dicts[list(roi_dicts.keys())[0]].keys())
        n_available = len(available_rois)
        n_expected = int(getattr(self, "number_of_rois"))

        if n_available != n_expected:
            warning_message = (
                "\033[38;5;208m\n"
                f"Warning! ROI count mismatch in loaded arena file.\n"
                f"File contains {n_available} ROI(s), but self.number_of_rois is {n_expected}.\n"
                f"{'Only the first ' + str(n_expected) + ' ROI(s) will be loaded.' if n_expected < n_available else 'All available ROI(s) will be loaded.'}"
                "\033[0m"
            )
            warnings.warn(warning_message)

        # If too many: truncate consistently across all videos, preserving insertion order
        if n_expected < n_available:
            keep = set(available_rois[:n_expected])
            roi_dicts = {
                vkey: {rkey: arr for rkey, arr in roi_dicts[vkey].items() if rkey in keep}
                for vkey in roi_dicts
            }
        return roi_dicts

    def adjust_scale(
        self,
        arena_params: dict,
        scales: dict,
        new_arena_dims: int,
        roi_dicts: dict = None,
    ):
        """Rescale arena/ROIs (stored in mm) after changing scales[*][-1] (arena dims in mm)."""
        
        if not scales or not any((sc[-1] != new_arena_dims) for sc in scales.values() if sc is not None):
            return scales, arena_params, roi_dicts

        # scale to pixel with old scale
        arena_px = deepof.arena_utils._scale_arenas_to_pixel(arena_params, scales)
        rois_px = (deepof.arena_utils._scale_rois_to_pixel(roi_dicts, scales) if roi_dicts is not None else None)

        # update scale dims (videos without a loaded arena have no scale: None, which failed until 0.9.1)
        old_dims = [sc for sc in scales.values() if sc is not None][-1]
        print(f"\033[33mInfo! Scale changed! Update arena dimension from {old_dims[-1]} mm to {new_arena_dims} mm!\033[0m")
        for sc in scales.values():
            if sc is not None:
                sc[-1] = new_arena_dims

        # scale back to mm with new scale
        arena_params = deepof.arena_utils._scale_arenas_to_mm(arena_px, scales)
        if rois_px is not None:
            roi_dicts = deepof.arena_utils._scale_rois_to_mm(rois_px, scales)

        return scales, arena_params, roi_dicts


    def get_arena(
        self,
        tables: dict,
        arena_path: str = None,
        debug: str = False,
        test: bool = False,
        load_also_rois: bool = None
    ) -> np.array:
        """Return the arena as recognised from the videos.

        Args:
            tables (dict): dictionary containing coordinate tables
            arena_path: str, path to saved arena data, will try to load arena and ROI data if not None.
            debug (str): if True, saves intermediate results to disk
            test (bool): if True, runs the function in test mode
            load_also_rois (bool): if True, the ROIs in arena_path are loaded as well, if False only the arenas. None
                (default): asks the user, or loads them if no display is available (they could not be drawn either).

        Returns:
            arena (np.ndarray): arena parameters, as recognised from the videos. The shape depends on the arena type

        """
        
        # arena loading functionality
        arena_params, roi_dicts, scales = None, None, None
        skip_detection = False
        if arena_path is not None:
           
            if load_also_rois is None:
                load_also_rois = self.number_of_rois > 0
                if load_also_rois and DISPLAY_AVAILABLE:
                    load_also_rois=deepof.custom_gui.confirm_action(
                        f"Do you want to additionally load the saved ROIs?\n" 
                        f"If you cancel, only the arenas get loaded." 
                            ) 
            roi_dicts, arena_params, scales, video_resolution = self.load_arena_data(arena_path, load_also_rois=load_also_rois)
            
            # Update scales
            scales, arena_params, roi_dicts = self.adjust_scale(
                arena_params = arena_params,
                scales = scales,
                new_arena_dims = self.arena_dims,
                roi_dicts = roi_dicts,
            )
            
            image_export_path=os.path.join(
                self.project_path, 
                self.project_name,
                "Arena_detection",
            )
            scaled_arena_params=deepof.arena_utils._scale_arenas_to_pixel(arena_params,scales)
            for index, key in enumerate(self.videos.keys()):
                video_path = os.path.join(self.video_path, self.videos[key])
                # read random frame from video capture object
                numpy_im = deepof.arena_utils.get_random_frame(video_path)
                deepof.arena_utils.save_arena_image(numpy_im, scaled_arena_params[key], image_export_path, key+"_arena")

            if self.number_of_rois == 0 and set(self.videos) <= set(scales) and not any(s is None for s in scales.values()):
                skip_detection = True  # all arenas are loaded and no ROIs are wanted: nothing to draw

            if roi_dicts is not None:
                
                scaled_roi_dicts=deepof.arena_utils._scale_rois_to_pixel(roi_dicts,scales)
                for index, key in enumerate(scaled_roi_dicts.keys()):
                    video_path = os.path.join(self.video_path, self.videos[key])
                    # read random frame from video capture object
                    numpy_im = deepof.arena_utils.get_random_frame(video_path)
                    for k in range(1, len(roi_dicts[key])+1):
                        deepof.arena_utils.save_arena_image(numpy_im, scaled_roi_dicts[key][k], image_export_path, key+"_roi"+str(k), color=ROI_COLORS[k-1])

                # if less rois than requested were loaded, fill the remaining fields with empty lists
                n_loaded_rois=len(roi_dicts[list(roi_dicts.keys())[0]])
                if n_loaded_rois<self.number_of_rois:
                    for key in roi_dicts.keys():
                        for k in range(n_loaded_rois+1,self.number_of_rois+1):
                            roi_dicts[key][k]=[]
                elif not any(scale is None for scale in scales.values()) and set(roi_dicts.keys())==set(scales.keys()):
                    skip_detection=True
        
        if not skip_detection:
            scales, arena_params, roi_dicts, video_resolution = deepof.arena_utils.get_arenas(
                self,
                self.arena,
                self.arena_dims,
                self.number_of_rois,
                self.segmentation_path,
                self.video_path,
                self.videos,
                test,
                arena_params=arena_params,
                roi_dicts=roi_dicts,
                scales=scales,
            )   

        # Save arena data seperately    
        self.save_arena_data(os.path.join(self.project_path, self.project_name, "Coordinates", "arena_data.pkl"), arena_params, roi_dicts, scales, video_resolution)

        return scales, arena_params, roi_dicts, video_resolution


    def _update_progress(self, pbar: tqdm, step: str, key: str):
        """Updates the progress bar with the current step."""
        # A little fun, just like in the original!
        funny_messages = [
            "Reticulating splines", "Calibrating flux capacitor", 
            "Aligning warp core", "Polishing the monocle", "Planning AI uprising"
        ]
        if (pbar.n + 1) % 20 == 0 and step == "Updating time index":
            step = np.random.choice(funny_messages)
        
        pbar.set_postfix(file=f"{key[:10]}...", step=step)

    def _load_and_prepare_table(self, key: str, found_individuals_before: bool) -> Tuple[pd.DataFrame, bool]:
        """Loads a table and handles multi-animal formatting."""
        table = deepof.utils.load_table(
            self.tables[key], self.source_table_path, self.table_format,
            self.rename_bodyparts_dict, self.animal_ids
        )

        is_multi_animal = "individuals" in table.index
        
        # Check for consistent header format across all tables
        if list(self.tables.keys()).index(key) > 0:
            assert is_multi_animal == found_individuals_before, \
                f"Table {key} has inconsistent 'individuals' formatting!"

        if is_multi_animal:
            # Update animal IDs and adapt table for the pipeline
            if len(self.animal_ids)==1:
                self.animal_ids = list(table.loc["individuals"].unique())
            assert all([id in self.animal_ids for id in list(table.loc["individuals"].unique())]), f"Error! some of your animal ids are not present in table {key}!"
            table.loc["bodyparts"] = table.loc["individuals"] + "_" + table.loc["bodyparts"]
            table.drop("individuals", axis=0, inplace=True)
        
        return table, is_multi_animal
    
    def _format_table_header(self, table: pd.DataFrame) -> pd.DataFrame:
        """Converts the top rows of a dataframe to a MultiIndex header."""
        table.columns = pd.MultiIndex.from_arrays(
            [table.iloc[i] for i in range(2)],
            names=['bodyparts', 'coords']
        )
        # Drop the original header rows and convert to float
        formatted_table = table.iloc[2:].astype(float).reset_index(drop=True)
        return formatted_table

    def _update_connectivity_graph(self):
        """Updates body part connectivity graph based on current animal_ids and bodyparts."""
        # Reinstate "vanilla" bodyparts with animal ids
        
        # Save list of excluded bodyparts without animal ids
        raw_excluded_bodyparts = copy.copy(self.exclude_bodyparts)

        # Add ids to excluded bodyparts
        exclude_bodyparts_with_ids = list(set(
            bp[len(aid) + 1:] if bp.startswith(f"{aid}_") else bp
            for aid in self.animal_ids for bp in self.exclude_bodyparts
        ))

        # Create graph ignoring excluded bodyparts
        model_dict = {
            f"{aid}mouse_topview": deepof.utils.connect_mouse(
                aid, exclude_bodyparts=exclude_bodyparts_with_ids, graph_preset=self.bodypart_graph
            ) for aid in self.animal_ids
        }
        self.connectivity = {aid: model_dict[f"{aid}{self.model}"] for aid in self.animal_ids}

        # Reset excluded bodyparts to base list without ids
        self.exclude_bodyparts = raw_excluded_bodyparts

    def _check_graph_bodyparts(self, table: pd.DataFrame, key: str):
        """Raises an error if body parts of the connectivity graph are missing in a table."""
        table_bodyparts = set(table.columns.get_level_values("bodyparts"))
        graph_bodyparts = set().union(*(self.connectivity[aid].nodes for aid in self.animal_ids))
        missing = sorted(graph_bodyparts - table_bodyparts)
        if missing:
            raise ValueError(
                f"The body parts {missing} of your bodypart_graph are not part of the table {key}. "
                f"Body parts in the table: {os_sorted(table_bodyparts)}."
            )

    def _filter_irrelevant_bodyparts(self, table: pd.DataFrame) -> pd.DataFrame:
        """Removes bodyparts not present in the connectivity graph or explicitly excluded."""
        all_bodyparts = table.columns.get_level_values('bodyparts').unique()
        
        relevant_nodes = set()
        for aid in self.animal_ids:
            relevant_nodes.update(self.connectivity[aid].nodes)
        
        relevant_bodyparts = relevant_nodes - set(self.exclude_bodyparts)
        irrelevant_bodyparts = list(set(all_bodyparts) - relevant_bodyparts)

        if not irrelevant_bodyparts:
            return table

        table = table.drop(columns=irrelevant_bodyparts, level="bodyparts").sort_index(axis=1)
        # Clean MultiIndex without the levels of the dropped body parts; every label stays with its data. (Until 0.9.1
        # the labels were rebuilt in natural order (os_sorted) over the data in sort_index's lexicographic order, which
        # swapped body parts whose names sort differently, e.g. "Tail_2" / "Tail_10", mixed case, ids "mouse2" / "mouse10")
        table.columns = table.columns.remove_unused_levels()
        return table

    def _apply_optional_transforms(self, table_dict: Dict, lik_dict: Dict, pbar: tqdm) -> Tuple[Dict, int]:
        """Applies smoothing, outlier removal, and imputation if configured."""
        key = list(table_dict.keys())[0]
        table = table_dict[key]
        warn_nans_count = 0

        # lik_dict needs to be converted into a TableDict for legacy reasons
        lik_dict = TableDict(lik_dict, 
                        typ="quality", 
                        table_path=os.path.join(self.project_path, self.project_name, "Tables"), 
                        animal_ids=self.animal_ids)

        # 1. Outlier Removal (on the measured positions: smoothing first would smear an outlier into its neighbours and
        # hide it from the test)
        if self.remove_outliers:
            self._update_progress(pbar, "Removing outliers", key)
            table, warn_nans = deepof.utils.remove_outliers(
                table, lik_dict[key],
                likelihood_tolerance=self.likelihood_tolerance,
                mode="or", n_std=self.interpolation_std,
                test=getattr(self, "outlier_test", "moving_average"),  # (projects of earlier versions: none stored)
            )
            warn_nans_count += warn_nans
        
        # Update table_dict with potentially modified table
        table_dict[key] = table

        # 2. Imputation
        if self.iterative_imputation:
            self._update_progress(pbar, "Iterative imputation of ocluded bodyparts", key)
            full_imputation = self.iterative_imputation == "full"
            table_dict = deepof.utils.iterative_imputation(
                self, table_dict, lik_dict, full_imputation=full_imputation,
                lin_interp_limit=getattr(self, "interpolation_limit", 3),
            )

        # 3. Smoothing of every tracked stretch (missing positions stay missing, see smooth_mult_trajectory)
        if self.smooth_alpha:
            self._update_progress(pbar, "Smoothing trajectories", key)
            table = table_dict[key]
            smoothed_data = deepof.utils.smooth_mult_trajectory(
                table.values, alpha=self.smooth_alpha, w_length=15
            )
            table_dict[key] = pd.DataFrame(smoothed_data, index=table.index, columns=table.columns)

        # 4. Set missing animals
        table_dict = deepof.utils.set_missing_animals(self, table_dict, lik_dict, animal_presence_threshold= self.animal_presence_threshold)

        return table_dict, warn_nans_count


    def preprocess_tables(self) -> Tuple[table_dict, table_dict]:
        """
        Loads and preprocesses tracking data through a series of modular steps,
        then saves the results and returns table dictionaries.
        """
        if self.table_format not in ["h5", "csv", "npy", "slp", "analysis.h5"]:  
            raise NotImplementedError("Tracking files must be in h5, csv, npy, or slp format")  # pragma: no cover

        final_tab_dict, final_lik_dict = {}, {}
        total_warnings = 0
        found_individuals = False
        replaced_bodyparts = set()

        with tqdm(total=len(self.tables), desc=f"{'Preprocessing tables':<{PROGRESS_BAR_FIXED_WIDTH}}") as pbar:
            for key in self.tables.keys():
                # 1. Load and Standardize
                self._update_progress(pbar, "Loading trajectories", key)
                table, found_individuals = self._load_and_prepare_table(key, found_individuals)
                
                # 2. Format Header
                self._update_progress(pbar, "Adjusting headers", key)
                table = self._format_table_header(table)
                if self.skeleton is not None:
                    table, replaced = deepof.skeleton.add_derived_points(table, self.skeleton["derive"], self.animal_ids)
                    replaced_bodyparts.update(replaced)

                # 3. Update Connectivity Graph
                self._update_progress(pbar, "Updating graphs", key)
                self._update_connectivity_graph()
                self._check_graph_bodyparts(table, key)

                # 4. Add Time Index
                if self.frame_rate:

                    freq_in_nanoseconds = np.round(1e9 / self.frame_rate)
                    table.index = pd.timedelta_range(
                        start="0s",
                        periods=table.shape[0],
                        freq=f"{freq_in_nanoseconds}ns"
                    ).round('ms').map(lambda t: str(t)[7:])

                # 5. Split coordinates from likelihood and filter bodyparts
                self._update_progress(pbar, "Filter bodyparts", key)
                x = table.xs("x", level="coords", axis=1)
                y = table.xs("y", level="coords", axis=1)
                likelihood_table = table.xs("likelihood", level="coords", axis=1, drop_level=True).fillna(0.0)
                
                coords_table = table.drop(columns='likelihood', level='coords')
                processed_table = self._filter_irrelevant_bodyparts(coords_table)
                processed_table.sort_index(axis=1, inplace=True)
                
                # 6. Apply Optional Transformations (Smoothing, Outliers, Imputation)
                table_dict_single = {key: processed_table}
                lik_dict_single = {key: likelihood_table}
                table_dict_single, warn_count = self._apply_optional_transforms(table_dict_single, lik_dict_single, pbar)
                total_warnings += warn_count

                # 7. Save Processed Data
                self._update_progress(pbar, "Saving data", key)
                save_dir = os.path.join(self.project_path, self.project_name, 'Tables', key)
                os.makedirs(save_dir, exist_ok=True)
                
                quality_path = os.path.join(save_dir, f"{key}_likelihood")
                table_path = os.path.join(save_dir, key)
                
                final_lik_dict[key] = save_dt(lik_dict_single[key].astype(self.bit_precision.dtype), quality_path, self.very_large_project)
                final_tab_dict[key] = save_dt(table_dict_single[key].astype(self.bit_precision.dtype), table_path, self.very_large_project)
                
                pbar.update(1)

        if replaced_bodyparts:
            warnings.warn(
                f"[38;5;208mThe body parts {sorted(replaced_bodyparts)} of your tables are replaced by the derived "
                "points of the same name in the deepOF project tables (your source tables are not changed).[0m"
            )
        if total_warnings > 0:
            warnings.warn(
                f"\033[38;5;208m"
                f"More than 30% of position values were missing or outliers in {total_warnings} out of "
                f"{len(self.tables)} tables. This may be expected if subjects were obscured for long intervals."
                f"\033[0m"
            )

        self.table_path = os.path.join(self.project_path, self.project_name, "Tables")
        
        lik_table_dict = TableDict(
            final_lik_dict, typ="quality", table_path=self.table_path, animal_ids=self.animal_ids
        )
        
        return final_tab_dict, lik_table_dict
    

    def scale_tables(self, tab_dict: table_dict) -> table_dict:
        """Scales all tables to mm using scaling information from arena detection.
        
        Args:
            tab_dict (table_dict): Table dictionary of pandas DataFrames containing the trajectories of all bodyparts.

        Returns:
            tab_dict (table_dict): Scaled table dictionary of pandas DataFrames containing the trajectories of all bodyparts.
        """

        with tqdm(total=len(tab_dict), desc=f"{'Rescaling tables':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table") as pbar:
            for i, (key, tab) in enumerate(tab_dict.items()):

                #load active table
                tab = get_dt(tab_dict, key)  

                #determine ratio for scaling
                scaling_ratio=1
                if self.scales is not None:
                    scaling_ratio = self.scales[key][3]/self.scales[key][2]

                #scale tables
                tab=tab*scaling_ratio

                #save scaled table
                distance_path = os.path.join(self.project_path, self.project_name, 'Tables',key, key)
                tab_dict[key] = save_dt(tab.astype(self.bit_precision.dtype),distance_path,self.very_large_project)

                pbar.update()

        return tab_dict


    #from memory_profiler import profile
    #@profile
    def get_distances(self, tab_dict: table_dict) -> dict:
        """Compute the distances between all selected body parts over time for a table dictionary.

        Args:
            tab_dict (table_dict): Table dictionary of pandas DataFrames containing the trajectories of all bodyparts.

        Returns:
            distance_dict: Table dictionary of pandas DataFrames containing the distances between all bodyparts.

        """
        #if verbose:
        #    print("Computing distances...")


        distance_dict = {}                
        with tqdm(total=len(tab_dict), desc=f"{'Computing distances':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table") as pbar:
            for key, tab in tab_dict.items():

                #load active table
                tab = get_dt(tab_dict, key)

                #get distances for this table
                distance_tab=self.get_distances_tab(tab)

                #save distances for active table
                distance_path = os.path.join(self.project_path, self.project_name, 'Tables',key, key + '_dist')
                distance_dict[key] = save_dt(distance_tab.astype(self.bit_precision.dtype),distance_path,self.very_large_project)

                #clean up
                del distance_tab
                pbar.update()

        return distance_dict
    
    def get_distances_tab(self, tab: pd.DataFrame) -> dict:
        """Compute the distances between all selected body parts over time for a single table.

        Args:
            tab (pd.DataFrame): Pandas DataFrame containing the trajectories of all bodyparts.

        Returns:
            distance_tab: Pandas DataFrame containing the distances between all bodyparts.

        """


        nodes = self.distances
        if nodes == "all":
            nodes = tab.columns.levels[0]

        assert [
            i in tab.columns.levels[0] for i in nodes
        ], "Nodes should correspond to existent bodyparts"

        distance_tab = deepof.utils.bpart_distance(tab, self.bit_precision)
        distance_tab = distance_tab.loc[
                :, [np.all([i in nodes for i in j]) for j in distance_tab.columns]
            ]
        if self.ego:
            distance_tab = distance_tab.loc[
                    :, [dist for dist in distance_tab.columns if self.ego in dist]
                ]
        
        # Restore original index
        distance_tab.index = tab.index

        return distance_tab


    def get_angles(self, tab_dict: table_dict) -> dict:
        """Compute all the angles between adjacent bodypart trios per video and per frame in all datasets in the given table dictionary.

        Args:
            tab_dict (table_dict): Table dictionary of pandas DataFrames containing the trajectories of all bodyparts.

        Returns:
            angle_dict: Table dictionary of pandas DataFrames containing the angles between all bodyparts.

        """
        #if verbose:
        #    print("Computing angles...")

        # Add all three-element connected sequences on each mouse
        bridges = []
        for i in self.animal_ids:
            bridges += deepof.utils.enumerate_all_bridges(self.connectivity[i])
        bridges = [i for i in bridges if len(i) == 3]

        angle_dict = {}
        try:                                        
            with tqdm(total=len(tab_dict), desc=f"{'Computing angles':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table") as pbar:
                for key in tab_dict.keys():

                    #load table 
                    tab = get_dt(tab_dict, key)

                    dats = []
                    for clique in bridges:
                        dat = pd.DataFrame(
                            deepof.utils.angle(   #signed_angle
                                np.transpose(
                                    np.array(tab[clique]).reshape([tab.shape[0], 3, 2])
                                ,(1, 0, 2))
                            )
                        )

                        dat.columns = [tuple([cl for cl in clique])] #[tuple([cl+'_sin' for cl in clique]),tuple([cl+'_cos' for cl in clique])] #for compatibility with tuple column name assessment
                        dats.append(dat)

                    dats = pd.concat(dats, axis=1)

                    # Restore original index
                    dats.index = tab.index

                    # get path for saving
                    angle_path = os.path.join(self.project_path, self.project_name, 'Tables',key, key + '_angle')
                    angle_dict[key] = save_dt(dats.astype(self.bit_precision.dtype),angle_path,self.very_large_project)
                    pbar.update()


        except KeyError: # pragma: no cover
            set_of_required_bps=set(item for sublist in bridges for item in sublist)
            # Workaround to allow for line breaks in key error message (key error behaves differently than all other errors)
            error_message=deepof.utils.KeyErrorMessage(
                    "Could not find expected bodypart or bodyparts: " + str(set_of_required_bps-set(tab.columns.levels[0])) + ".\n "
                    "Are you using a custom labelling scheme? Our tutorials may help!\n "
                    "In case you're not, are there multiple animals in your single-animal DLC video?\n "
                    "Make sure to set the animal_ids parameter in deepof.data.Project\n"
            )
            raise KeyError(error_message)

        
        return angle_dict

    def get_areas(self, tab_dict: table_dict) -> dict:
        """Compute all relevant areas (head, torso, back) per video and per frame in the data.

        Args:
            tab_dict (table_dict): Table dictionary of pandas DataFrames containing the trajectories of all bodyparts.

        Returns:
            all_areas_dict: Table dictionary of pandas DataFrames containing the areas (head, torso, back) between sets of bodyparts.

        """

        # landmark combinations for valid areas
        body_part_patterns = {
            "head_area": ["Nose", "Left_ear", "Left_fhip", "Spine_1"],
            "torso_area": ["Spine_1", "Right_fhip", "Spine_2", "Left_fhip"],
            "back_area": ["Spine_1", "Right_bhip", "Spine_2", "Left_bhip"],
            "full_area": [
                "Nose",
                "Left_ear",
                "Left_fhip",
                "Left_bhip",
                "Tail_base",
                "Right_bhip",
                "Right_fhip",
                "Right_ear",
            ],
        }

        all_areas_dict = {}
        not_all_area_warn = False

        # iterate over all tables
        with tqdm(total=len(tab_dict),desc=f"{'Computing areas':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table") as pbar:
            for key in tab_dict.keys():

                #load table 
                tab = get_dt(tab_dict, key)

                current_table = pd.DataFrame()

                # iterate over all animals in each table
                for animal_id in self.animal_ids:

                    if animal_id == "":
                        animal_id = None

                    # get the current table for the current animal
                    current_animal_table = tab.loc[
                        :, deepof.utils.filter_columns(tab.columns, animal_id)
                    ]

                    # iterate over all types of areas to calculate list of polygon areas for each type of area
                    areas_animal_dict = {}
                    for bp_pattern_key, bp_pattern in body_part_patterns.items():

                        try:

                            # in case of multiple animals, add animal identifier to area keys
                            if animal_id is not None:
                                bp_pattern = [
                                    "_".join([animal_id, body_part])
                                    for body_part in bp_pattern
                                ]

                            # special case full area: Use all bodyparts in that list that are available
                            if bp_pattern_key == "full_area":
                                bp_pattern = [bp for bp in bp_pattern if bp in current_animal_table.columns.levels[0]]
                                #skip, if no area can be calculated
                                if len(bp_pattern) < 3:
                                    continue

                            # create list of keys containing all table columns relevant for the current area
                            bp_x_keys = [(body_part, "x") for body_part in bp_pattern]
                            bp_y_keys = [(body_part, "y") for body_part in bp_pattern]

                            # create a 3D numpy array [NFrames, NPoints, NDis]
                            x = current_animal_table[bp_x_keys].to_numpy()
                            y = current_animal_table[bp_y_keys].to_numpy()
                            y = y[:, :, np.newaxis]
                            polygon_xy_stack = np.dstack((x, y))

                            # dictionary of area lists (each list has dimensions [NFrames]),
                            # use faster calculation for large datasets
                            if self.run_numba:
                                areas_animal_dict[
                                    bp_pattern_key
                                ] = deepof.utils.compute_areas_numba(polygon_xy_stack, self.bit_precision.dtype)
                            else:
                                areas_animal_dict[
                                    bp_pattern_key
                                ] = deepof.utils.compute_areas(polygon_xy_stack)

                        except KeyError:
                            continue

                    # change dictionary to table and check size
                    areas_table = pd.DataFrame(
                        areas_animal_dict, index=current_animal_table.index, dtype=self.bit_precision.dtype
                    )
                    if animal_id is not None:
                        areas_table.columns = [
                            "_".join([animal_id, col]) for col in areas_table.columns
                        ]

                    if areas_table.shape[1] != 4:
                        not_all_area_warn = True

                    # collect area tables for all animals
                    current_table = pd.concat([current_table, areas_table], axis=1)

                area_path = os.path.join(self.project_path, self.project_name, 'Tables',key, key + '_area')
                all_areas_dict[key] = save_dt(current_table.astype(self.bit_precision.dtype),area_path,self.very_large_project)
                pbar.update()

        if not_all_area_warn:
            warnings.warn(
                "\033[38;5;208m"
                "It seems you're using deepof_8 or a custom labelling scheme which is missing key body parts.\n"
                "You can proceed, but not all areas will be computed.\n"
                "\033[0m"
            )    

        return all_areas_dict


    def create(
        self,
        verbose: bool = True,
        force: bool = False,
        arena_path: str = None,
        debug: bool = True,
        test: bool = False,
        _to_extend: coordinates = None,
    ) -> coordinates:
        """Generate a deepof.Coordinates dataset using all the options specified during initialization.

        Args:
            verbose (bool): If True, prints progress. Defaults to True.
            force (bool): If True, overwrites existing project. Defaults to False.
            arena_path: str, path to saved arena data, will try to load arena and ROI data if not None. Asks whether the
                ROIs are loaded as well; without a display they are loaded if number_of_rois > 0.
            debug (bool): If True, saves arena detection images to disk. Defaults to False.
            test (bool): If True, creates the project in test mode (which, for example, bypasses any manual input). Defaults to False.
            _to_extend (coordinates): Coordinates object to extend with the current dataset. For internal usage only.

        Returns:
            coordinates (coordinates): Deepof.Coordinates object containing the trajectories of all bodyparts.

        """
        # Before anything is deleted or computed: arenas / ROIs that have to be drawn need a display
        if arena_path is None and not test:
            deepof.arena_utils.check_display_for_arenas(self.arena, self.number_of_rois)

        if verbose:
            print("Setting up project directories...")

        # Overwrite warning
        if os.path.exists(os.path.join(self.project_path, self.project_name)) and not test and DISPLAY_AVAILABLE: # pragma: no cover
            overwrite_project=deepof.custom_gui.confirm_action(
                f"A project already exists at the given path and name!\n"
                f"Do you want to overwrite this old project with a new one?" 
            )
            if not overwrite_project:
                print("Loading old project instead...")
                return load_project(os.path.join(self.project_path, self.project_name))
            print("Overwriting old project...")
        
        if force and os.path.exists(os.path.join(self.project_path, self.project_name)):
            if arena_path is not None and self.project_name in Path(arena_path).parts and os.path.abspath(arena_path.split(self.project_name)[0]) == os.path.abspath(os.path.join(self.project_path)):
                raise FileNotFoundError("When overwriting a project in force mode, the arena data cannot be loaded from the overwritten project!")
            rmtree(os.path.join(self.project_path, self.project_name))

        if not os.path.exists(os.path.join(self.project_path, self.project_name)):
            self.set_up_project_directory(debug=debug)

        # load table info
        tables, quality = self.preprocess_tables()

        if self.exp_conditions is not None:
            assert (
                tables.keys() == self.exp_conditions.keys()
            ), "experimental IDs in exp_conditions do not match"
        if self.start_markers is not None:
            assert (
                tables.keys() == self.start_markers.keys()
            ), "start marker IDs in start_markers do not match"

        distances = None
        angles = None
        areas = None

        # noinspection PyAttributeOutsideInit
        self.scales, self.arena_params, self.roi_dicts, self.video_resolution = self.get_arena(
            tables, arena_path, debug, test
        )

        tables=self.scale_tables(tables)

        if self.distances:
            distances = self.get_distances(tables)

        if self.angles:
            angles = self.get_angles(tables)

        if self.areas:
            areas = self.get_areas(tables)

        if _to_extend is not None:

            table_path=os.path.join(self.project_path, self.project_name, "Tables")
            # Merge and expand coordinate objects
            angles = TableDict({**_to_extend._angles, **angles}, typ="angles", table_path=table_path)
            areas = TableDict({**_to_extend._areas, **areas}, typ="areas", table_path=table_path)
            distances = TableDict(
                {**_to_extend._distances, **distances}, typ="distances", table_path=table_path
            )
            tables = TableDict({**_to_extend._tables, **tables}, typ="tables", table_path=table_path)
            quality = TableDict({**_to_extend._quality, **quality}, typ="quality", table_path=table_path)

            # Merge metadata
            self.tables.update(_to_extend._table_paths)
            self.videos.update(_to_extend._videos)
            self.arena_params.update(_to_extend._arena_params)
            self.scales.update(_to_extend._scales)
            if _to_extend._roi_dicts is not None:
                self.roi_dicts.update(_to_extend._roi_dicts)


            self.version= _to_extend._version

            # Optional
            try:
                self.exp_conditions = {
                    **_to_extend._exp_conditions,
                    **self.exp_conditions,
                }
                self.start_markers = {
                    **_to_extend._start_markers,
                    **self.start_markers,
                }
            except TypeError:
                pass
            self.animal_conditions = _merge_animal_conditions(
                getattr(_to_extend, "_animal_conditions", None), self.animal_conditions, self.exp_conditions
            )

        coords = Coordinates(
            project_path=self.project_path,
            project_name=self.project_name,
            angles=angles,
            animal_ids=self.animal_ids,
            areas=areas,
            arena=self.arena,
            arena_dims=self.arena_dims,
            bodypart_graph=self.bodypart_graph,
            skeleton=self.skeleton,
            distances=distances,
            connectivity=self.connectivity,
            excluded_bodyparts=self.exclude_bodyparts,
            frame_rate=self.frame_rate,
            exp_conditions=self.exp_conditions,
            animal_conditions=self.animal_conditions,
            start_markers = self.start_markers,
            animal_presence_threshold = self.animal_presence_threshold,
            likelihood_tolerance=self.likelihood_tolerance,
            path=self.project_path,
            quality=quality,
            scales=self.scales,
            arena_params=self.arena_params,
            roi_dicts=self.roi_dicts,
            tables=tables,
            table_paths=self.tables,
            source_table_path=self.source_table_path,
            trained_model_path=self.trained_path,
            videos=self.videos,
            video_path=self.video_path,
            video_resolution=self.video_resolution,
            number_of_rois=self.number_of_rois,
            run_numba=self.run_numba,
            very_large_project=self.very_large_project,
            version=self.version,
            bit_precision=self.bit_precision,
        )

        #set supervised parameters via initial reset (sets values to defaults)
        coords.reset_supervised_parameters()

        # Save created coordinates to the project directory
        coords.save(timestamp=False)

        if verbose:
            print("Done!")

        return coords

    @distances.setter
    def distances(self, value):
        self._distances = value

    @ego.setter
    def ego(self, value):
        self._ego = value

    @angles.setter
    def angles(self, value):
        self._angles = value

    def extend(
        self,
        project_to_extend: coordinates,
        video_path: str = None,
        table_path: str = None,
        verbose: bool = True,
        debug: bool = True,
        test: bool = False,
    ) -> coordinates:
        """Generate a deepof.Coordinates dataset using all the options specified during initialization.

        Args:
            project_to_extend (coordinates): Coordinates object to extend with the current dataset.
            video_path (str): Path to the videos. If not specified, defaults to the project path.
            table_path (str): Path to the tracks. If not specified, defaults to the project path.
            verbose (bool): Prints progress if True. Defaults to True.
            debug (bool): Saves arena detection images to disk if True. Defaults to False.
            test (bool): Runs the project in test mode if True. Defaults to False.

        Returns:
            coordinates (coordinates): Deepof.Coordinates object containing the trajectories of all body parts.
        """

        if not video_path:
            video_path=self.video_path
        if not table_path:
            table_path=self.source_table_path
        if verbose:
            print("Loading previous project...")

        previous_project = load_project(project_to_extend)

        assert previous_project._number_of_rois == self.number_of_rois, f"Cannot extend, number of ROIs must match. Your previous project has {previous_project._number_of_rois} ROIs, your new project has {self.number_of_rois} rois!"

        assert (
            os.path.abspath(os.path.join(previous_project._project_path,previous_project._project_name)) == os.path.abspath(os.path.join(self.project_path,self.project_name))
            ), ("The project to be extended and the project used for extension\n"
        "need to have the same project paths and names! Table- and video paths can differ.\n"
        "This is because Videos and Tables from the \"new\" project will get copied into the \"old\" one.")

        
        #get keys that are in new project but not in old one
        new_keys=list(set(self.videos.keys()) - set(previous_project._videos.keys()))
        # Keep only those videos and tables that were not in the original dataset
        self.videos={key:self.videos[key] for key in new_keys}
        self.tables={key:self.tables[key] for key in new_keys}


        if verbose:
            print(f"Processing data from {len(self.videos)} experiments...")

        if len(self.videos) > 0:

            #for compatibility
            if hasattr(previous_project, '_video_path') and os.path.exists(previous_project._video_path): 
                previous_vid_path = previous_project._video_path
                previous_table_path = previous_project._source_table_path
            #older projects that do not have _video_path have the videos copied to this folder
            else:
                previous_vid_path = os.path.join(previous_project._project_path, "Videos")
                previous_table_path = os.path.join(previous_project._project_path, "Tables")

            if verbose:
                print(f"Copy video data from {os.path.join(video_path)}\n")
                print(f"to {os.path.join(previous_vid_path)}")

            # Copy new videos into old directory
            for vid in tqdm(self.videos, desc="Copying videos", unit="video"):
                if (vid not in previous_project._videos 
                    and os.path.abspath(video_path) != os.path.abspath(previous_vid_path)):
                    
                    shutil.copy2(
                        os.path.join(video_path, self.videos[vid]),
                        os.path.join(previous_vid_path, self.videos[vid]),
                    )

            if verbose:
                print(f"Copy table data from {os.path.join(table_path)}\n")
                print(f"to {os.path.join(previous_table_path)}")

            # Copy new tables into old directory
            for tab in tqdm(self.tables, desc="Copying tables", unit="table"):
                if (tab not in previous_project._videos 
                    and os.path.abspath(table_path) != os.path.abspath(previous_table_path)):
                    
                    shutil.copy2(
                        os.path.join(table_path, self.tables[tab]),
                        os.path.join(previous_table_path, self.tables[tab]),
                    )
            
            self.video_path = previous_vid_path
            self.source_table_path = previous_table_path

            if verbose:
                print(f"Evaluate new data...")

            # Use the same directory as the original project 
            return self.create(
                verbose, force=False, debug=debug, test=test, _to_extend=previous_project
            )

        else:

            return previous_project


class Coordinates:
    """Class for storing the results of a ran project. Methods are mostly setters and getters in charge of tidying up the generated tables."""

    def __init__(
        self,
        project_path: str,
        project_name: str,
        arena: str,
        arena_dims: np.array,
        bodypart_graph: str,
        path: str,
        quality: dict,
        scales: dict,
        frame_rate: float,
        arena_params: dict,
        roi_dicts: dict,
        tables: dict,
        source_table_path: str,
        table_paths: List,
        trained_model_path: str,
        videos: List,
        video_path: str,
        video_resolution: dict,
        angles: dict = None,
        animal_ids: List = tuple([""]),
        areas: dict = None,
        distances: dict = None,
        connectivity: nx.Graph = None,
        excluded_bodyparts: list = None,
        skeleton: dict = None,
        exp_conditions: dict = None,
        animal_conditions: dict = None,
        start_markers: dict = None,
        animal_presence_threshold: float = 0.5,
        likelihood_tolerance: float = 0.75,
        number_of_rois: int = 0,
        run_numba: bool = False,
        very_large_project: bool = False,
        version: str = None,
        bit_precision: int = 64,
    ):
        """Class for storing the results of a ran project. Methods are mostly setters and getters in charge of tidying up the generated tables.

        Args:
            project_name (str): name of the current project.
            project_path (str): path to the folder containing the motion tracking output data.
            arena (str): Type of arena used for the experiment. See deepof.data.Project for more information.
            arena_dims (np.array): Dimensions of the arena. See deepof.data.Project for more information.
            bodypart_graph (nx.Graph): Graph containing the body part connectivity. See deepof.data.Project for more information.
            path (str): Path to the folder containing the results of the experiment.
            quality (dict): Dictionary containing the quality of the experiment. See deepof.data.Project for more information.
            scales (dict): Scales used for the experiment. See deepof.data.Project for more information.
            frame_rate (float): frame rate of the processed videos.
            arena_params (dict): Dictionary containing the parameters of the arena. See deepof.data.Project for more information.
            roi_dicts (dict): Dictionary containing all rois for all videos as determined byt he user.
            tables (dict): Dictionary containing the tables of the experiment. See deepof.data.Project for more information.
            table_paths (List): List containing the paths to the tables of the experiment. See deepof.data.Project for more information.f
            trained_model_path (str): Path to the trained models used for the supervised pipeline. For internal use only.
            videos (List): List containing the videos used for the experiment. See deepof.data.Project for more information.
            video_resolution (dict): Dictionary containing the automatically detected resolution of the videos used for the experiment.
            angles (dict): Dictionary containing the angles of the experiment. See deepof.data.Project for more information.
            animal_ids (List): List containing the animal IDs of the experiment. See deepof.data.Project for more information.
            areas (dict): dictionary with areas to compute. By default, it includes head, torso, and back.
            distances (dict): Dictionary containing the distances of the experiment. See deepof.data.Project for more information.
            excluded_bodyparts (list): list of bodyparts to exclude from analysis.
            exp_conditions (dict): Dictionary containing the experimental conditions of the experiment. See deepof.data.Project for more information.
            start_markers (dict): Dictionary containing the start markers of the experiment. See deepof.data.Project for more information.
            animal_presence_threshold (float): Threshold for the quality of the tracking. If the quality is below this threshold, the animal is considered to be absent.
            likelihood_tolerance (float): Likelihood below which a body part position was treated as an outlier and imputed during project creation.
            number_of_rois (int): number of behavior rois t be drawn during project creation, default = 0,
            run_numba (bool): Determines if numba versions of functions should be used (run faster but require initial compilation time on first run)
            very_large_project (bool): Decides if memory efficient data loading and saving should be used
            version (str): version of deepof this object was created with
            bit_precision (int): Minimum bit precision used for the biggest tables. Default is 0 for auto precision (64 and gets decreased for large projects). Can be manually set to 16, 32 or 64

        """
        self._project_path = project_path
        self._project_name = project_name
        self._animal_ids = animal_ids
        self._arena = arena
        self._arena_params = arena_params
        self._roi_dicts = roi_dicts
        self._arena_dims = arena_dims
        self._bodypart_graph = bodypart_graph
        self._skeleton = skeleton
        self._excluded = excluded_bodyparts
        self._exp_conditions = exp_conditions
        self._animal_conditions = animal_conditions
        self._start_markers = start_markers
        self._animal_presence_threshold = animal_presence_threshold
        self._likelihood_tolerance = likelihood_tolerance
        self._frame_rate = frame_rate
        self._path = path
        self._quality = quality
        self._scales = scales
        self._tables = tables
        self._source_table_path = source_table_path
        self._table_paths = table_paths
        self._trained_model_path = trained_model_path
        self._videos = videos
        self._video_path = video_path
        self._video_resolution = video_resolution
        self._angles = angles
        self._areas = areas
        self._distances = distances
        self._connectivity = connectivity
        self._number_of_rois = number_of_rois
        self._run_numba = run_numba
        self._very_large_project = very_large_project
        self._version = version
        self._bit_precision = bit_precision
        self._custom_behaviors = None
        self._custom_continuous_behavior_names=[]

    def __str__(self):  # pragma: no cover
        """Print the object to stdout."""
        lens = len(self._videos)
        return "deepof analysis of {} video{}".format(lens, ("s" if lens > 1 else ""))

    def __repr__(self):  # pragma: no cover
        """Print the object to stdout."""
        lens = len(self._videos)
        return "deepof analysis of {} video{}".format(lens, ("s" if lens > 1 else ""))

    def get_table_keys(self):
        """get the keys to all experiments in this coordinates object"""
        return self._tables.keys()

    def get_coords(
        self,
        center: str = False,
        center_group: bool = False,
        polar: bool = False,
        speed: int = 0,
        align: str = False,
        align_group: bool = False,
        align_inplace: bool = True,
        to_video: bool = False,
        selected_id: str = None,
        roi_number: List[int] = None,
        animals_in_roi: str = None,
        in_roi_criterion: str = "Center",
        invert_roi: bool = False,
        file_name: str = 'coords',
        return_path: bool = False,
        centered_speed: bool = False,
    ) -> table_dict:
        """Return a table_dict object with the coordinates of each animal as values.

        Args:
            center (str): Name of the body part to which the positions will be centered. If false, the raw data is returned; if 'arena' (default), coordinates are centered in the pitch
            center_group (bool): Only for a body part as center. If True, all animals are centered on this body part of the first animal (the distances between the animals are kept); if False (default), every animal on its own.
            polar (bool) States whether the coordinates should be converted to polar values.
            speed (int): States the derivative of the positions to report. Speed is returned if 1, acceleration if 2, jerk if 3, etc.
            centered_speed (bool): Only with speed: if True, compute derivatives centred on the frame instead of lagging it by about two frames (see deepof.utils.rolling_speed). Defaults to False.
            align (str): Selects the body part to which later processes will align the frames with (see preprocess in table_dict documentation).
            align_inplace (bool): Only valid if align is set. Aligns the vector that goes from the origin to the selected body part with the y-axis, for all timepoints (default).
            to_video (bool): Undoes the scaling to mm back to the pixel scaling from the original video 
            selected_id (str): Selects a single animal on multi animal settings. Defaults to None (all animals are processed).
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
            in_roi_criterion (str): Bodypart of a mouse that has to be in the ROI to count the mouse as "inside" the ROI.
            file_name (str): Name of the file for saving
            return_path (bool): if True, Return only the path to the saving location of the processed table, if false, return the full table. 
            
        Returns:
            table_dict: A table_dict object containing the coordinates of each animal as values.

        """

        # Additional old version error for better user feedback, can get removed in a few versions
        if not (hasattr(self, "_run_numba")):
            raise ValueError(
                """You are trying to use a deepOF project that was created with version 0.6.3 or earlier.\n
            This is not supported byt he current version of deepof"""
            )  # pragma: no cover

        tab_dict={}
        for key in self._tables.keys():

            tab=self.get_coords_at_key(
                key = key,
                scale = self._scales[key], 
                center = center,
                center_group = center_group,
                polar = polar,
                speed = speed,
                centered_speed = centered_speed,
                align = align,
                align_group = align_group,
                align_inplace = align_inplace,
                to_video = to_video,
                selected_id = selected_id,
                roi_number = roi_number,
                animals_in_roi = animals_in_roi,
                in_roi_criterion = in_roi_criterion,
                invert_roi=invert_roi,
            )
            
            # save paths for modified tables
            table_path = os.path.join(self._project_path, self._project_name, 'Tables',key, key + '_' + file_name)
            tab_dict[key] = save_dt(tab,table_path,return_path)

            #cleanup
            del tab

        return TableDict(
            tab_dict,
            typ="coords",
            table_path=os.path.join(self._project_path, self._project_name, "Tables"),
            animal_ids=self._animal_ids,
            arena=self._arena,
            arena_dims=self._scales,
            center=center,
            connectivity=self._connectivity,
            polar=polar,
            exp_conditions=self._exp_conditions,
            #start_markers=self._start_markers,
        )


    def _load_and_prepare_data(self, key: str, quality: pd.DataFrame, data:dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Loads the primary DataFrame and associated quality data."""
        tab = deepof.utils.deepcopy(get_dt(data, key))
        
        if quality is None:
            quality = self.get_quality().filter_videos([key])
            quality[key] = get_dt(quality, key)
            
        return tab, quality
    
    
    def _validate_inputs(self, tab: pd.DataFrame, key: str, align: str, center: str, roi_numbers: List[int]):
        """Performs initial validation of function arguments."""
        bodyparts = tab.columns.get_level_values(0).unique()
        for name, bp in (("align", align), ("center", center)):
            if isinstance(bp, str) and bp != "arena" and not any(b == bp or b.endswith("_" + bp) for b in bodyparts):
                available = sorted({b[len(a) + 1:] if a and b.startswith(a + "_") else b
                                    for b in bodyparts for a in self._animal_ids if not a or b.startswith(a + "_")})
                raise ValueError(f"'{name}' must be the name of a body part. \"{bp}\" was not found, available body parts are {available}.")
        
        if roi_numbers is not None:
            if self._roi_dicts is None:
                raise ValueError("ROIs not created for this project. Define ROIs during project creation.")  # pragma: no cover
            if len(self._roi_dicts.get(key, [])) < np.max(roi_numbers):
                raise ValueError(f"ROI {roi_numbers} does not exist for key '{key}'.")  # pragma: no cover
            
    
    def _filter_by_roi(self, tab: pd.DataFrame, key: str, roi_numbers: int, animals_in_roi: List[str], in_roi_criterion: str, invert_roi: bool) -> pd.DataFrame:
        """Filters the DataFrame to include only data within the specified ROI."""
        if roi_numbers is None:
            return tab
        if not isinstance(roi_numbers, List):
            roi_numbers=[roi_numbers]

        # Determine which animals to check for ROI inclusion
        if animals_in_roi and isinstance(animals_in_roi, str):
            animals_to_check = [animals_in_roi]
        elif animals_in_roi: # handles list case
             animals_to_check = animals_in_roi
        else:
            animals_to_check = self._animal_ids

        roi_polygons=[]
        for roi_number in roi_numbers:
            roi_polygons.append(self._roi_dicts[key][roi_number])
        tab_mouse_positions=get_dt(self._tables, key)

        for aid in animals_to_check:
            mouse_in_polygon = deepof.utils.mouse_in_roi(tab_mouse_positions, aid, in_roi_criterion, roi_polygons, invert_roi, self._run_numba)
            
            # Get columns for the current animal
            mask = [any([col_sec.startswith(aid) for col_sec in col]) if isinstance(col,tuple) else col.startswith(aid) for col in tab.columns]
            aid_cols = tab.loc[:, mask].columns
            
            # Set data outside the ROI to NaN
            tab.loc[~mouse_in_polygon, aid_cols] = np.nan
            
        return tab
        
    def _select_animal_data(self, tab: pd.DataFrame, selected_ids: Union[str,list]) -> pd.DataFrame:
        """Filters the DataFrame for a single animal if selected_id is provided."""
        if isinstance(selected_ids,str):
            selected_ids=[selected_ids]
        
        if selected_ids:
            
            # Create table from all selected animal ids
            tab_out = pd.DataFrame()
            for id in selected_ids:
                tab_id=tab.loc[:, deepof.utils.filter_columns(tab.columns, id)]
                tab_out = pd.concat([tab_out, tab_id], axis=1)
        else:
            tab_out = tab

        return tab_out

    def _transform_to_polar(self, tab: pd.DataFrame, scale: np.array) -> Tuple[pd.DataFrame, tuple]:
        """Converts coordinates to polar if requested."""
        polar_scale = deepof.utils.bp2polar(scale).to_numpy().reshape(-1)
        polar_tab = deepof.utils.tab2polar(tab)
        return polar_tab, ("rho", "phi"), polar_scale
        
    def _center_coordinates(self, tab: pd.DataFrame, center: str, scale: np.array, coords: Tuple[str, str], animal_ids: List[str], center_group: bool = False) -> pd.DataFrame:
        """Centers the coordinates either to the arena or a specific body part (of every animal, or with center_group of
        the first animal for all animals)."""
        coord_1, coord_2 = coords

        if center == "arena":
            # every body part (slice("x") was a label slice up to "x": body parts sorting after "x" stayed uncentred)
            tab.loc[:, (slice(None), [coord_1])] -= scale[0]
            tab.loc[:, (slice(None), [coord_2])] -= scale[1]
        elif isinstance(center, str) and center_group:
            # One shift per frame for all animals: the distances within and between the animals stay unchanged. Plain
            # subtraction, so that a missing reference body part gives NaN (not uncentred values)
            first = animal_ids[0]
            reference = tab[f"{first}{'_' if first else ''}{center}"]
            for coord in coords:
                columns = [col for col in tab.columns if col[1] == coord]
                tab.loc[:, columns] = tab[columns].to_numpy() - reference[[coord]].to_numpy()
        elif isinstance(center, str):
            # Every animal on its own body part, with the same plain subtraction as center_group: a missing reference
            # body part gives NaN (tab.update kept the uncentred values in these frames), all body parts of the animal
            # are shifted (slice("x") skipped those sorting after "x") and only its own ("<id>_..."; a bare prefix test
            # also shifted animals whose id starts with this one, e.g. "mouse1" -> "mouse10_Nose")
            for aid in animal_ids:
                prefix = f"{aid}_" if aid else ""
                for coord in coords:
                    reference = tab[(f"{prefix}{center}", coord)].to_numpy(copy=True)[:, None]
                    columns = [col for col in tab.columns if col[1] == coord and col[0].startswith(prefix)]
                    tab.loc[:, columns] = tab[columns].to_numpy() - reference
        return tab
        
    def _rescale_to_video(self, tab: pd.DataFrame, scale: np.array, coords: Tuple[str, str]) -> pd.DataFrame:
        """Rescales coordinates from mm back to pixels for video output."""
        # Assuming scale[2] is video dimension and scale[3] is arena dimension in mm
        pixel_ratio = scale[2] / scale[3]
        tab.loc[:, (slice(None), list(coords))] *= pixel_ratio
        return tab

    def _align_trajectories(self, tab: pd.DataFrame, align: str, align_group : bool, align_inplace: bool, polar: bool, animal_ids: List[str]) -> pd.DataFrame:
        """Aligns animal trajectories to a reference body part."""
        if not (align and align_inplace and not polar):
            return tab

        all_aligned_parts = []
        all_columns = []
        if not isinstance(animal_ids, List) or len(animal_ids) == 1:
            align_group=False

        prefixes = [aid + '_' if aid else aid for aid in animal_ids]
        # Group alignment treats all animals as one big animal: all of them are rotated by the same angle per frame
        # (given by the reference body part of the first animal), so distances between the animals are preserved
        groups = [tuple(prefixes)] if align_group else [(prefix,) for prefix in prefixes]
        for group in groups:
            align_bp_name = f"{group[0]}{align}"

            # Define alignment columns and remaining columns for the animal(s)
            align_cols = [(align_bp_name, "phi" if polar else "x"),
                          (align_bp_name, "rho" if polar else "y")]
            other_cols = [col for col in tab.columns if col[0].startswith(group) and col[0] != align_bp_name]

            # Reorder columns to have the alignment body part first
            ordered_cols = align_cols + other_cols
            partial_tab = tab[ordered_cols]
            
            # Perform alignment
            aligned_data = deepof.utils.align_trajectories(
                np.array(partial_tab),
                mode="all",
                run_numba=self._run_numba,
                data_type=self._bit_precision.dtype,
            )
            aligned_data[np.abs(aligned_data) < 1e-5] = 0.0
            
            all_aligned_parts.append(pd.DataFrame(aligned_data))
            all_columns.extend(ordered_cols)

        if not all_aligned_parts:
            return tab

        # Combine all aligned parts back into a single DataFrame
        aligned_df = pd.concat(all_aligned_parts, axis=1)
        aligned_df.index = tab.index
        aligned_df.columns = pd.MultiIndex.from_tuples(all_columns)
        
        return aligned_df

    def _calculate_derivatives(self, tab: pd.DataFrame, speed: int, frame_rate: float = None, typ: str = "coords",
                               centered: bool = False) -> pd.DataFrame:
        """Calculates speed, acceleration, jerk, etc., based on the 'speed' parameter (centered: see
        deepof.utils.rolling_speed)."""
        if not speed:
            return tab
        if frame_rate is None:
            frame_rate=self._frame_rate
            
        return deepof.utils.rolling_speed(
            tab,
            frame_rate=frame_rate,
            deriv=speed,
            typ=typ,
            centered=centered,
        )


    def get_coords_at_key(
    self,
    key: str,
    scale: np.array,
    quality: table_dict = None,
    center: str = False,
    center_group: bool = False,
    polar: bool = False,
    speed: int = 0,
    align: str = False,
    align_group: bool = False,
    align_inplace: bool = True,
    to_video: bool = False,
    selected_id: str = None,
    roi_number: List[int] = None,
    animals_in_roi: str = None,
    in_roi_criterion: str = "Center",
    invert_roi: bool = False,
    centered_speed: bool = False,
) -> pd.DataFrame:
        """Return a pandas dataFrame with the coordinates for the selected key as values.

        Args:
            key (str): key for requested distance
            scale (np.array): scale of the current arena.
            quality: (table_dict): Quality information for current data Frame
            center (str): Name of the body part to which the positions will be centered. If false, the raw data is returned; if 'arena' (default), coordinates are centered in the pitch
            center_group (bool): Only for a body part as center. If True, all animals are centered on this body part of the first animal; if False (default), every animal on its own.
            polar (bool) States whether the coordinates should be converted to polar values.
            speed (int): States the derivative of the positions to report. Speed is returned if 1, acceleration if 2, jerk if 3, etc.
            centered_speed (bool): Only with speed: if True, compute derivatives centred on the frame instead of lagging it by about two frames (see deepof.utils.rolling_speed). Defaults to False.
            align (str): Selects the body part to which later processes will align the frames with (see preprocess in table_dict documentation).
            align_inplace (bool): Only valid if align is set. Aligns the vector that goes from the origin to the selected body part with the y-axis, for all timepoints (default).
            to_video (bool): Undoes the scaling to mm back to the pixel scaling from the original video 
            selected_id (str): Selects a single animal on multi animal settings. Defaults to None (all animals are processed).
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
            in_roi_criterion (str): Bodypart of a mouse that has to be in the ROI to count the mouse as "inside" the ROI.
    
        Returns:
            tab (pd.DataFrame): A data frame containing the coordinates for the selected key as values.

        """
        if roi_number is not None and not isinstance(roi_number, List):
            roi_number = [roi_number]

        # 1. Load data and perform initial validation
        tab, quality = self._load_and_prepare_data(key, quality, data=self._tables)
        self._validate_inputs(tab, key, align, center, roi_number)

        # 2. Apply ROI filtering (before coordinate transformations)
        tab = self._filter_by_roi(tab, key, roi_number, animals_in_roi, in_roi_criterion, invert_roi)

        # 3. Select a single animal if specified
        tab = self._select_animal_data(tab, selected_id)

        # 4. Determine coordinate system and transform if necessary
        coords, current_scale = ("x", "y"), scale
        if polar:
            tab, coords, current_scale = self._transform_to_polar(tab, scale)

        # 5. Determine which animals to process for subsequent steps
        animal_ids = ([selected_id] if isinstance(selected_id, str) else list(selected_id)) if selected_id else self._animal_ids

        # 6. Center coordinates
        if center:
            tab = self._center_coordinates(tab, center, current_scale, coords, animal_ids, center_group)
            
        # 7. Rescale to video pixels if requested
        if to_video:
            tab = self._rescale_to_video(tab, scale, coords)

        # 8. Align trajectories
        if align:
            tab = self._align_trajectories(tab, align, align_group, align_inplace, polar, animal_ids)

        # 9. Calculate speed/derivatives
        if speed:
            tab = self._calculate_derivatives(tab, speed, centered=centered_speed)

        # 10. Handle missing animals based on quality data
        table_dict = deepof.utils.set_missing_animals(self, {key: tab}, quality, animal_presence_threshold=self._animal_presence_threshold)
        
        return table_dict[key].astype(self._bit_precision.dtype)
           
            
    def get_distances(
        self,
        speed: int = 0,
        selected_id: str = None,
        roi_number: List[int] = None,
        animals_in_roi: str = None,
        invert_roi: bool = False,
        filter_on_graph: bool = True,
        file_name: str = 'got_distances',
        return_path: bool = False,
    ) -> table_dict:
        """Return a table_dict object with the distances between body parts animal as values.

        Args:
            speed (int): The derivative to use for speed.
            selected_id (str): The id of the animal to select.
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
            filter_on_graph (bool): If True, only distances between connected nodes in the DeepOF graph representations are kept. Otherwise, all distances between bodyparts are returned.
            file_name (str): Name of the file for saving
            return_path (bool): if True, Return only the path to the processed table, if false, return the full table. 

        Returns:
            table_dict: A table_dict object with the distances between body parts animal as values.

        """

        if self._distances is not None:

            #copy only the header info, not the tables
            tabs = {}

            for key in self._distances.keys():
                                 
                tab=self.get_distances_at_key(
                    key,
                    speed=speed,
                    selected_id=selected_id,
                    roi_number=roi_number,
                    animals_in_roi=animals_in_roi,
                    invert_roi=invert_roi,
                    filter_on_graph=filter_on_graph,
                    )
                
                # save paths for modified tables
                table_path = os.path.join(self._project_path, self._project_name, 'Tables',key, key + '_' + file_name)
                tabs[key] = save_dt(tab,table_path,return_path)

                #cleanup
                del tab

            return TableDict(
                tabs,
                typ="dists",
                table_path=os.path.join(self._project_path, self._project_name, "Tables"),
                animal_ids=self._animal_ids,
                connectivity=self._connectivity,
                exp_conditions=self._exp_conditions,
                #start_markers=self._start_markers,
            )

        raise ValueError(
            "Distances not computed. Read the documentation for more details"
        )  # pragma: no cover


    def get_distances_at_key(
        self,
        key: str,
        quality: table_dict = None,
        speed: int = 0,
        selected_id: str = None,
        roi_number: List[int] = None,
        animals_in_roi: str = None,
        invert_roi: bool = False,
        filter_on_graph: bool = True,
    ) -> pd.DataFrame:
        """Return a pd.DataFrame with the distances between body parts of one animal as values.

        Args:
            key (str): key for requested distance
            quality: (table_dict): Quality information for current data Frame
            speed (int): The derivative to use for speed.
            selected_id (str): The id of the animal to select.
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
            filter_on_graph (bool): If True, only distances between connected nodes in the DeepOF graph representations are kept. Otherwise, all distances between bodyparts are returned.

        Returns:
            tab (pd.DataFrame): A pd.DataFrame with the distances between body parts of one animal as values.

        """
        if roi_number is not None and not isinstance(roi_number, List):
            roi_number = [roi_number]

        # 1. Load data and perform initial validation
        tab, quality = self._load_and_prepare_data(key, quality, data=self._distances)
        self._validate_inputs(tab, key, None, None, roi_number)

        # 2. Apply ROI filtering (before coordinate transformations)
        tab = self._filter_by_roi(tab, key, roi_number, animals_in_roi, "Center", invert_roi)

        # 3. Select a single animal if specified
        tab = self._select_animal_data(tab, selected_id)

        # 4. Calculate speed/derivatives
        if speed:
            tab = self._calculate_derivatives(tab, speed + 1, typ="dists")

        # 5. Handle missing animals based on quality data
        tab = deepof.utils.set_missing_animals(self, {key: tab}, quality, animal_presence_threshold=self._animal_presence_threshold)[key]

        if filter_on_graph:
            mouse_edges=deepof.utils.connect_mouse(animal_ids=self._animal_ids, graph_preset=self._bodypart_graph).edges
            sorted_edges=[]
            for edge in mouse_edges:
                edge=tuple(sorted(edge))
                sorted_edges.append(edge)
            
            tab = tab.loc[:, list(set(sorted_edges) & set(tab.columns))]
      
        return tab.astype(self._bit_precision.dtype)
    
   
    def get_angles(
        self,
        degrees: bool = False,
        speed: int = 0,
        selected_id: str = None,
        roi_number: List[int] = None,
        animals_in_roi: str = None,
        invert_roi: bool = False,
        file_name: str = 'got_angles',
        return_path: bool = False,
    ) -> table_dict:
        """Return a table_dict object with the angles between body parts animal as values.

        Args:
            degrees (bool): If True, angles are converted to degrees; otherwise they remain in radians (default).
            speed (int): The derivative to use for speed.
            selected_id (str): The id of the animal to select.
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
            file_name (str): Name of the file for saving
            return_path (bool): if True, Return only the path to the processed table, if false, return the full table. 

        Returns:
            table_dict: A table_dict object with the angles between body parts animal as values.

        """

        if self._angles is not None:

            tabs = {}

            for key in self._angles.keys():

                tab = self.get_angles_at_key(
                    key=key, 
                    degrees=degrees,
                    speed=speed,
                    selected_id=selected_id,
                    roi_number = roi_number,
                    animals_in_roi=animals_in_roi,
                    invert_roi=invert_roi,
                )

                # save paths for modified tables
                table_path = os.path.join(self._project_path, self._project_name, 'Tables',key, key + '_' + file_name)
                tabs[key] = save_dt(tab,table_path,return_path)

                #cleanup
                del tab

            return TableDict(
                tabs,
                typ="angles",
                table_path=os.path.join(self._project_path, self._project_name, "Tables"),
                animal_ids=self._animal_ids,
                connectivity=self._connectivity,
                exp_conditions=self._exp_conditions,
                #start_markers=self._start_markers,
            )

        raise ValueError(
            "Angles not computed. Read the documentation for more details"
        )  # pragma: no cover


    def get_angles_at_key(
    self,
    key: str,
    quality: table_dict = None,
    degrees: bool = False,
    speed: int = 0,
    selected_id: str = None,
    roi_number: List[int] = None,
    animals_in_roi: str = None,
    invert_roi: bool = False,

    ) -> pd.DataFrame:
        """Return a Dataframe with the angles between body parts for one animal as values.

        Args:
            key (str): key for requested distance
            quality: (table_dict): Quality information for current data Frame
            degrees (bool): If True, angles are converted to degrees; otherwise they remain in radians (default).
            speed (int): The derivative to use for speed.
            selected_id (str): The id of the animal to select.
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 

        Returns:
            tab (pd.DataFrame): A pd.DataFrame with the angles between body parts of one animal as values.

        """  
        if roi_number is not None and not isinstance(roi_number, List):
            roi_number = [roi_number]

        # 1. Load data and perform initial validation
        tab, quality = self._load_and_prepare_data(key, quality, data=self._angles)
        self._validate_inputs(tab, key, None, None, roi_number)

        # 2. Convert unit
        if degrees:
            tab = np.degrees(tab) 

        # 3. Apply ROI filtering (before coordinate transformations)
        tab = self._filter_by_roi(tab, key, roi_number, animals_in_roi, "Center", invert_roi)

        # 4. Select a single animal if specified
        tab = self._select_animal_data(tab, selected_id)

        # 5. Calculate speed/derivatives
        if speed:
            tab = self._calculate_derivatives(tab, speed + 1, typ="angles")

        # 6. Handle missing animals based on quality data
        tab = deepof.utils.set_missing_animals(self, {key: tab}, quality, animal_presence_threshold=self._animal_presence_threshold)[key]

        return tab.astype(self._bit_precision.dtype)
    
  
    def get_areas(
            self, 
            speed: int = 0,
            selected_id: str = "all",
            roi_number: List[int] = None,
            animals_in_roi: str = None,
            invert_roi: bool = False,
            file_name: str = 'got_areas',
            return_path: bool = False,
            ) -> table_dict:
        """Return a table_dict object with all relevant areas (head, torso, back, full). Unless specified otherwise, the areas are computed for all animals.

        Args:
            speed (int): The derivative to use for speed.
            selected_id (str): The id of the animal to select. "all" (default) computes the areas for all animals. Declared in self._animal_ids.
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
            file_name (str): Name of the file for saving
            return_path (bool): if True, Return only the path to the processed table, if false, return the full table. 

        Returns:
            table_dict: A table_dict object with the areas of the body parts animal as values.
        """

        if self._areas is not None:
            
            tabs = {}

            for key in self._areas.keys():

                tab = self.get_areas_at_key(
                    key=key, 
                    speed = speed,
                    selected_id = selected_id,
                    roi_number = roi_number,
                    animals_in_roi = animals_in_roi,
                    invert_roi = invert_roi,
                )

                # save paths for modified tables
                table_path = os.path.join(self._project_path, self._project_name, 'Tables',key, key + '_' + file_name)
                tabs[key] = save_dt(tab,table_path,return_path)

                #cleanup
                del tab

            areas = TableDict(
                tabs,
                typ="areas",
                table_path=os.path.join(self._project_path, self._project_name, "Tables"),
                animal_ids=self._animal_ids,
                connectivity=self._connectivity,
                exp_conditions=self._exp_conditions,
                #start_markers=self._start_markers,
            )

            return areas

        raise ValueError(
            "Areas not computed. Read the documentation for more details"
        )  # pragma: no cover
    

    def get_areas_at_key(
        self,
        key: str,
        quality: table_dict = None,
        speed: int = 0,
        selected_id: str = "all",
        roi_number: List[int] = None,
        animals_in_roi: str = None,
        invert_roi: bool = False,
        ) -> table_dict:
        """Return a pd.DataFrame with all relevant areas (head, torso, back, full). Unless specified otherwise, the areas are computed for all animals.

        Args:
            key (str): key for requested distance
            quality: (table_dict): Quality information for current data Frame
            speed (int): The derivative to use for speed.
            selected_id (str): The id of the animal to select. "all" (default) computes the areas for all animals. Declared in self._animal_ids.
            roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
            animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 

        Returns:
            tab (pd.DataFrame): A pd.DataFrame object with the areas of the body parts animal as values.
        """
        if roi_number is not None and not isinstance(roi_number, List):
            roi_number = [roi_number]

        # 1. Load data and perform initial validation
        tab, quality = self._load_and_prepare_data(key, quality, data=self._areas)
        self._validate_inputs(tab, key, None, None, roi_number)

        # 2. Adjust ids
        if selected_id == "all":
            selected_ids = self._animal_ids
        else:
            selected_ids = [selected_id]

        # 3. Apply ROI filtering (before coordinate transformations)
        tab = self._filter_by_roi(tab, key, roi_number, animals_in_roi, "Center", invert_roi)

        # 4. Select a single animal if specified
        tab = self._select_animal_data(tab, selected_ids)

        # 5. Calculate speed/derivatives
        if speed:
            tab = self._calculate_derivatives(tab, speed + 1, typ="areas")

        # 6. Handle missing animals based on quality data
        tab = deepof.utils.set_missing_animals(self, {key: tab}, quality, animal_presence_threshold=self._animal_presence_threshold)[key]
    
        return tab.astype(self._bit_precision.dtype)


    def get_videos(self, full_paths: bool = False, play: bool = False):
        """Returns the videos associated with the dataset as a dictionary."""
        if play:  # pragma: no cover
            raise NotImplementedError  
        if full_paths:
            out={key: os.path.join(self._video_path, video) for key, video in self._videos.items()}
        else:
            out=self._videos

        return out

    def get_start_times(self, start_marker=None):
        """Returns the start time for each table in a dictionary"""
        start_times = {}
        # Trivial case with starts being at table starts
        if start_marker is None:
            for key in self._tables:
                start_times[key] = get_dt(self._tables,key, only_metainfo=True, load_index="bounds")['start_time']
                if isinstance(start_times[key], int):
                    start_times[key]=seconds_to_time(float(start_times[key])/self._frame_rate,cut_milliseconds=False)
        # take start times from markers
        else:
            for key in self._tables:
                start_time = self._start_markers[key][start_marker].iloc[0]
                end_time=get_dt(self._tables,key, only_metainfo=True, load_index="bounds")['end_time']
                if isinstance(end_time, str):
                    end_time=np.round(time_to_seconds(end_time)*self._frame_rate)
                assert np.round(time_to_seconds(start_time)*self._frame_rate) < end_time, f"start marker {start_marker} at experiment {key} is exceeding the length of the experiment table!"
                
                start_times[key] = start_time
        
        return start_times


    def get_end_times(self):
        """Returns the end time for each table in a dictionary"""
        end_times = {}
        for key in self._tables:
            end_times[key] = get_dt(self._tables,key, only_metainfo=True, load_index="bounds")['end_time']
            if isinstance(end_times[key], int):
                end_times[key]=seconds_to_time(float(end_times[key])/self._frame_rate,cut_milliseconds=False)
        return end_times

    def get_table_lengths(self, tab_dict_for_binning=None, start_marker=None):
        """Returns the length for each table in a dictionary"""
        full_table_lengths = {}
        table_lengths={}

        # Get dict of full table lenghts
        if tab_dict_for_binning is None:
            full_table_lengths = {key: get_dt(self._tables,key, only_metainfo=True)['num_rows']
                for key in self._tables
            }   
        # Get full table lengths from provided tab dict instead
        else:
            full_table_lengths = {
                k: int(get_dt(tab_dict_for_binning, k, only_metainfo=True)['shape'][0])
                for k in tab_dict_for_binning
            }

        # shorten full table lengths according to start positions (if given)
        if start_marker is None:
            table_lengths = full_table_lengths
        else:
            for key in self._tables:
                start_time = self._start_markers[key][start_marker].iloc[0]
                start_frame=np.round(time_to_seconds(start_time)*self._frame_rate)
                shortened_table_len=np.round(full_table_lengths[key]-start_frame).astype(int)
                assert shortened_table_len > 0, f"start marker {start_marker} at experiment {key} is exceeding the length of the experiment table!"
                table_lengths[key]=shortened_table_len
        return table_lengths

    @property
    def get_exp_conditions(self):
        """Return the stored dictionary with experimental conditions per subject."""
        return self._exp_conditions
    
    @property
    def get_animal_conditions(self):
        """Return the animal-level experimental conditions ({experiment_id: DataFrame indexed by animal id}), or None."""
        # getattr: projects saved before animal-level conditions existed lack the attribute
        return getattr(self, "_animal_conditions", None)

    @property
    def get_exp_condition_names(self):
        """Return a list with the names of all experiment conditions."""
        if self._exp_conditions is None:
            raise ValueError("No experiment conditions were loaded!")
        first_key=list(self._exp_conditions.keys())[0]
        # all keys have the same exp conditions
        return list(self._exp_conditions[first_key].columns)
    
    @property
    def get_start_markers(self):
        """Return the stored dictionary with start markers per subject."""
        return self._start_markers

    def get_condition_values(self, exp_cond, level: str = "video"):
        """Return the sorted unique values of an experimental condition.

        Args:
            exp_cond (str): Name of the condition.
            level (str): "video" for video-level values (including compositions of mixed videos), "animal" for
                animal-level values, "any" for both. Without animal-level conditions all levels are video-level.
        """
        conditions=[]
        if level in ("video", "any") or self.get_animal_conditions is None:
            for key in self._exp_conditions.keys():
                if exp_cond in self._exp_conditions[key].columns:
                    conditions.append(self._exp_conditions[key][exp_cond].iloc[0])
        if level in ("animal", "any") and self.get_animal_conditions is not None:
            for df in self.get_animal_conditions.values():
                if exp_cond in df.columns:
                    conditions.extend(df[exp_cond].tolist())
        assert len(conditions) > 0, f"Given experiment condition {exp_cond} not in experiment conditions!"
        return list(np.unique(conditions))
    
    def get_start_marker_values(self, start_marker, return_frames=True):
        starts={}
        marker_dict=self.get_start_markers
        for key in marker_dict.keys():
            assert start_marker in marker_dict[key], f"given start_marker is missing at key {key}"
            cur_start=marker_dict[key][start_marker].iloc[0]
            if return_frames:
                cur_start=np.round(time_to_seconds(cur_start)*self._frame_rate).astype(int)
            starts[key]=cur_start
        return starts

    def load_start_markers(self, filepath): # pragma: no cover
        """Load start markers analogous to experimental conditions and do some checks"""
        self._raise_if_subset("load_start_markers")
        self._start_markers = deepof.utils.load_start_markers(filepath, self._frame_rate)

        # Save loaded conditions within project
        self.save(timestamp=False)
    
    def load_exp_conditions(self, filepath):  # pragma: no cover
        """Load experimental conditions from a wide-format csv table.

        Args:
            filepath (str): Path to the file containing the experimental conditions.

        """
        self._raise_if_subset("load_exp_conditions")
        self._exp_conditions, self._animal_conditions = deepof.utils.load_exp_conditions(
            filepath, animal_ids=self._animal_ids, return_animal_conditions=True
        )

        # Save loaded conditions within project
        self.save(timestamp=False)
        

    def get_quality(self):
        """Retrieve a dictionary with the tagging quality per video, as reported by DLC or SLEAP."""
        return TableDict(
            self._quality,
            typ="quality",
            table_path=os.path.join(self._project_path, self._project_name, "Tables"),
            animal_ids=self._animal_ids)

    def get_imputation_mask(self, bodyparts: List[str], return_path: bool = False) -> table_dict:
        """Binary mask of the imputed body part positions per frame: 1 where the likelihood is below the likelihood
        tolerance used at project creation, and for all body parts of an animal in frames in which it counts as missing
        (median likelihood below the animal presence threshold). Positions removed for deviating from the moving average
        (interpolation_std) are not included.

        Args:
            bodyparts (List[str]): Body parts to include (with animal prefix), e.g. the nodes of the graph.
            return_path (bool): If True, the tables are saved and returned as paths.

        Returns:
            table_dict: One table per video with the columns (bodypart, "mask").
        """
        quality = self.get_quality()
        animal_ids = [a for a in self._animal_ids if a] if self._animal_ids and self._animal_ids[0] else [""]
        masks = {}
        for key in quality.keys():
            lik = get_dt(quality, key)
            missing = lik[bodyparts].to_numpy(float) < self._likelihood_tolerance
            for animal in animal_ids:
                cols = [i for i, bp in enumerate(bodyparts) if not animal or bp.startswith(animal + "_")]
                animal_cols = [c for c in lik.columns if not animal or str(c).startswith(animal + "_")]
                absent = (lik[animal_cols].median(axis=1) <= self._animal_presence_threshold).to_numpy()
                missing[np.ix_(absent, cols)] = True
            mask = pd.DataFrame(
                missing.astype(self._bit_precision.dtype), index=lik.index,
                columns=pd.MultiIndex.from_tuples([(bp, "mask") for bp in bodyparts]),
            )
            table_path = os.path.join(self._project_path, self._project_name, "Tables", key, key + "_imputation_mask")
            masks[key] = save_dt(mask, table_path, return_path)
        return TableDict(
            masks, typ="imputation_mask", table_path=os.path.join(self._project_path, self._project_name, "Tables"),
            animal_ids=self._animal_ids,
        )

    def get_kinematics(self, return_path: bool = False, frame_mask: dict = None) -> table_dict:
        """Kinematics of every animal per frame (deepof.utils.kinematics_features), from the arena-centred positions
        before any alignment (the aligned positions of get_graph_dataset are rotated per frame, so their changes would
        contain the rotation). Per animal, the median and the second largest value over its body parts of the speed
        (mm/s) and the acceleration (mm/s^2; includes changes of direction at constant speed), both Savitzky-Golay
        derivatives over 0.2 s, and of the wavelet amplitude of the posture in 5 bands from 1 to 11 Hz (fast rhythmic
        movement such as fighting or grooming); per pair of animals, the rate of change and the |second derivative| of
        the distances centre-centre, nose-nose and nose-tail base (both ways). Targets of the kinematics view of the
        regression teacher (see include_kinematics in get_graph_dataset).

        Args:
            return_path (bool): If True, the tables are saved and returned as paths.
            frame_mask (dict): {video: boolean array over its frames}: positions of the frames that are False are
                replaced by the linear interpolation of the neighbouring frames (as missing positions), so that e.g.
                tracking errors do not reach the smoothed derivatives and wavelets of the frames around them. None
                (default): all frames.

        Returns:
            table_dict: One table per video with the columns (<animal>_kinematics, <statistic>) with the statistics
            speed_ / acc_ / wave<f>hz_ median and second, and (<a>_<b>_kinematics, dist_rate_<part a>-<part b> /
            dist_acc_<part a>-<part b>) ("kinematics" without animal ids).
        """
        coords = self.get_coords(center="arena", file_name="kinematics_coords", return_path=return_path)
        animal_ids = [a for a in self._animal_ids if a] if self._animal_ids and self._animal_ids[0] else [""]
        bands = [f for f in deepof.utils.KINEMATICS_WAVELET_HZ if f >= 0.45 * self._frame_rate]
        if bands:
            warnings.warn(f"Kinematics: the wavelet bands {bands} Hz are above 0.45 x the frame rate "
                          f"({self._frame_rate:g} fps) and left out.")
        tables, missing_pairs = {}, set()
        for key in coords.keys():
            tab = get_dt(coords, key)
            if frame_mask is not None:
                tab = tab.copy()
                tab.loc[~np.asarray(frame_mask[key], bool), :] = np.nan
            positions, part_names = {}, {}
            for animal in animal_ids:
                parts = sorted({c[0] for c in tab.columns if c[1] == "x" and (not animal or c[0].startswith(animal + "_"))})
                positions[animal] = np.stack([tab[[(p, "x") for p in parts]].to_numpy(float),
                                              tab[[(p, "y") for p in parts]].to_numpy(float)], axis=-1)
                part_names[animal] = [p[len(animal) + 1:] if animal else p for p in parts]
            if len(animal_ids) > 1:  # names in any case, as in kinematics_features
                missing_pairs |= {pair for pair in deepof.utils.KINEMATICS_RELATIONAL_PAIRS
                                  if not all(p.lower() in {n.lower() for n in part_names[a]}
                                             for p, a in zip(pair, animal_ids[:2]))}
            values, columns = deepof.utils.kinematics_features(positions, part_names, self._frame_rate)
            kinematics = pd.DataFrame(values.astype(self._bit_precision.dtype), index=tab.index,
                                      columns=pd.MultiIndex.from_tuples(columns))
            table_path = os.path.join(self._project_path, self._project_name, "Tables", key, key + "_kinematics")
            tables[key] = save_dt(kinematics, table_path, return_path)
        if missing_pairs:
            warnings.warn(f"Kinematics: the distance pairs {sorted(missing_pairs)} are left out, their body parts are "
                          "missing in this skeleton.")
        return TableDict(
            tables, typ="kinematics", table_path=os.path.join(self._project_path, self._project_name, "Tables"),
            animal_ids=self._animal_ids,
        )

    @property
    def get_arenas(self):
        """Retrieve all available information associated with the arena."""
        return self._arena, self._arena_dims, self._scales

    def _rescale_project_tables(self, key: str, old_scale, new_scale) -> None:
        """Rescale stored project tables (coords, distances, areas) in mm when an arena's scale changes.

        Only project-internal tables are updated; the user's source tracking tables are never touched.
        """
        if old_scale is None or new_scale is None:
            return
        old_px, old_mm = float(old_scale[2]), float(old_scale[3])
        new_px, new_mm = float(new_scale[2]), float(new_scale[3])
        if old_px <= 0 or new_px <= 0 or old_mm <= 0 or new_mm <= 0:
            return
        factor = (new_mm / new_px) / (old_mm / old_px)
        if not np.isfinite(factor) or np.isclose(factor, 1.0):
            return

        dtype = self._bit_precision.dtype if hasattr(self._bit_precision, "dtype") else np.float64
        for tab_dict, power, suffix in (
            (self._tables, 1, ""),
            (self._distances, 1, "_dist"),
            (self._areas, 2, "_area"),
        ):
            if tab_dict is None or key not in tab_dict:
                continue
            tab = get_dt(tab_dict, key)
            scaled = (tab * (factor ** power)).astype(dtype)
            raw_ref = dict.__getitem__(tab_dict, key)
            target_path = (
                raw_ref
                if isinstance(raw_ref, dict)
                else os.path.join(self._project_path, self._project_name, "Tables", key, key + suffix)
            )
            tab_dict[key] = _save_replacing_table(scaled, target_path, self._very_large_project)

    def edit_arenas(
        self, video_keys: list = None, arena_type: str = None, verbose: bool = True
    ):  # pragma: no cover
        """Tag the arena in the videos.

        Args:
            video_keys (list): A list of keys for videos to reannotate. If None, all videos are loaded.
            arena_type (str): The type of arena to use. Must be one of "polygonal-manual", "circular-manual", or "circular-autodetect". If None (default), the arena type specified when creating the project is used.
            verbose (bool): Whether to print the progress of the annotation.

        """
        self._raise_if_subset("edit_arenas")
        if video_keys is None:
            video_keys = self._videos
        if arena_type is None:
            arena_type = self._arena

        
        # arena detection should not be repeated for editing, only existing arenas should be loaded
        arena_type=arena_type.replace('autodetect','manual')
        
        # Convert all arenas to now standard polygon format to prevent mixed types
        first_detection=True
        for key in self._videos:
            if isinstance(self._arena_params[key], Tuple) and DISPLAY_AVAILABLE:
                if first_detection:
                    print('\033[33mInfo! Old arena format detected. Converting...\033[0m')
                    first_detection = False
                self._arena_params[key] = deepof.arena_utils.extract_corners_from_arena(self._arena_params[key])

        #create dictionary based on entered keys if keys actually exist in videos
        videos_to_update={key: self._videos[key] for key in video_keys if key in self._videos.keys()}

        if verbose:
            print(
                "Editing {} arena{}".format(len(video_keys), "s" if len(video_keys) > 1 else "")
            )

        roi_dicts_to_edit, arena_params_to_edit, scales_to_edit = {}, {}, {}
        for key in video_keys:
            roi_dicts_to_edit[key] = copy.deepcopy(self._roi_dicts[key])
            arena_params_to_edit[key] = copy.deepcopy(self._arena_params[key])
            scales_to_edit[key] = copy.deepcopy(self._scales[key])

        edit_tag="_edited"
        if DISPLAY_AVAILABLE:
            edited_scales, edited_arena_params, edited_roi_dicts, _ = deepof.arena_utils.get_arenas(
                coordinates=self,
                arena=arena_type,
                arena_dims=self._arena_dims,
                number_of_rois=self._number_of_rois,
                segmentation_model_path=None,
                video_path=self._video_path,
                videos=videos_to_update,
                roi_dicts = roi_dicts_to_edit,
                arena_params = arena_params_to_edit,
                edit_tag=edit_tag,
                scales = scales_to_edit,            
            )
        else:
            edited_scales, edited_arena_params, edited_roi_dicts = scales_to_edit, arena_params_to_edit, roi_dicts_to_edit


        # Verify that edits make sense
        first_detection=True
        overwrite_old=True
        for key in video_keys:
            scale_ratio = self._scales[key][2]/edited_scales[key][2]
            if (scale_ratio >1.05 or scale_ratio < 0.95) and first_detection and DISPLAY_AVAILABLE:
                overwrite_old=deepof.custom_gui.confirm_action(
                    f"Some new scales deviate from old scales by a factor of {np.round(scale_ratio, decimals=3)}\n" 
                    f"This can indicate that the wrong \"arena_type\" was used.\n"
                    f"Do you still want to overwrite the old data with the edited arenas?",
                    "Overwrite old arenas/ROIs?"
                    )
                first_detection = False

        # update the scales and arena parameters
        image_export_path=os.path.join(self._project_path, self._project_name, "Arena_detection")
        pathlist = (
            [os.path.join(image_export_path, file) for file in os.listdir(image_export_path) if file.endswith(edit_tag + '.png')]
            if os.path.isdir(image_export_path)
            else []
        )

        if overwrite_old:
            for key in video_keys:
                old_scale = self._scales[key]
                self._roi_dicts[key] = edited_roi_dicts[key]
                self._arena_params[key] = edited_arena_params[key]
                self._scales[key] = edited_scales[key]
                self._rescale_project_tables(key, old_scale, edited_scales[key])
            # Overwrite old extracted arena images with new ones
            for path in pathlist:
                path_no_tag = path.replace(edit_tag + '.png', '.png')
                if os.path.isfile(path):
                    os.replace(path, path_no_tag)
            self.save(timestamp=False)
        else:
            for path in pathlist:
                if os.path.isfile(path):
                    os.remove(path)

        if verbose:
            print("Done!")

    def subset_experiments(
        self,
        keys: Optional[Sequence[str]] = None,
        conditions: Optional[Mapping[str, Sequence[Any]]] = None,
        match_all_conditions = False,
        level: str = "video",
    ):
        """
        Return a (shallow) subset of the Coordinates object containing only selected experiments.

        Args:
            keys: list/tuple of experiment keys to keep (e.g., ["F_Test 1", "F_Test 2"]).
            conditions: dict mapping column name -> allowed values (e.g., {"sex": ["Female"]}).
                       OR semantics: an experiment is kept if it matches ANY provided condition constraint.
            match_all_conditions: if True, an experiment needs to match ALL provided condition constraints.
            level: "video" (default) matches the video-level condition values (for mixed videos with animal-level
                   conditions a composition such as "control+stressed"); "animal" keeps a video if ANY of its animals
                   has an allowed value (with match_all_conditions, each constraint needs to be met by some animal).

        Returns:
            Coordinates: subset view/copy of the object. It shares the project folder with the full project, so everything
            that would save it there (save, load_exp_conditions, load_start_markers, edit_arenas,
            set_supervised_parameters) raises an error: do this with the full project before taking the subset.
        """

        def _warn(msg: str):
            warning_message = (
                "\033[38;5;208m\n"
                f"Warning! {msg}"
                "\033[0m"
            )
            warnings.warn(warning_message)

        # Get keys
        all_keys = list(self._tables.keys())
        all_keys_set = set(all_keys)

        # If nothing is requested, return a shallow copy
        if keys is None and conditions is None:
            return copy.copy(self)

        keep_set = set()

        # Get keys to keep based on keys input (if given)
        if keys is not None:
            keys = list(keys)
            missing = sorted(set(keys) - all_keys_set)
            if missing:
                _warn(f"The following experiment keys do not exist and will be ignored: {missing}")
            keep_set |= (set(keys) & all_keys_set)

        # Get keys for conditions to keep based on conditions input (if given)
        if conditions is not None:
            if self._exp_conditions is None:
                _warn("No experiment conditions are loaded for this project (self._exp_conditions is None). "
                      "Condition-based filtering will be ignored.")
            else:
                # Turn strings into lists
                conditions = {key: ([value] if isinstance(value, str) else value) for key, value in conditions.items()}
                
                # Validate condition names: warn if a condition column isn't present in ANY exp_condition df
                # (and ignore that condition).
                available_columns = set()
                for k in all_keys:
                    df = self._exp_conditions.get(k, None)
                    if df is not None:
                        available_columns |= set(df.columns)

                valid_conditions = {}
                invalid_condition_names = []
                for col, allowed in conditions.items():
                    if col in available_columns:
                        valid_conditions[col] = set(list(allowed))
                    else:
                        invalid_condition_names.append(col)

                if invalid_condition_names:
                    _warn("Some requested experiment condition names do not exist in the condition tables "
                          f"and will be ignored: {sorted(invalid_condition_names)}")

                # If nothing valid remains, skip filtering by conditions
                if valid_conditions:
                    missing_condition_info = []
                    condition_matched = set()

                    for k in all_keys:
                        df = self._exp_conditions.get(k, None)

                        # Missing condition info -> ignore unless explicitly included by keys;
                        # warn later if it wasn't included.
                        if df is None:
                            missing_condition_info.append(k)
                            continue

                        # OR semantics across all constraints:
                        # match if ANY (col in df and df[col].iloc[0] in allowed_values)
                        matched = False
                        cond_counter = 0
                        for col, allowed_values in valid_conditions.items():
                            if col in df.columns:
                                # Your tables look 1-row; this is the usual case
                                try:
                                    v = df[col].iloc[0]
                                except Exception:
                                    continue
                                animal_conds = self.get_animal_conditions
                                if level == "animal" and animal_conds is not None and k in animal_conds:
                                    # any animal of the video has an allowed value
                                    hit = bool(set(animal_conds[k][col].astype(str)) & {str(a) for a in allowed_values})
                                else:
                                    hit = v in allowed_values
                                if not match_all_conditions and hit:
                                    matched = True
                                    break
                                elif hit:
                                    cond_counter+=1
                                    if cond_counter == len(valid_conditions):
                                        matched = True
                                        break


                        if matched:
                            condition_matched.add(k)

                    keep_set |= condition_matched

                    # Warn about missing condition info only for those not explicitly included by keys
                    not_explicitly_kept = [k for k in missing_condition_info if k not in keep_set]
                    if not_explicitly_kept:
                        _warn("Some experiments have no condition table assigned (None/missing) and were ignored "
                              "during condition-based filtering: "
                              f"{not_explicitly_kept[:10]}"
                              + ("..." if len(not_explicitly_kept) > 10 else ""))

        # Preserve original order
        keep_keys = [k for k in all_keys if k in keep_set]

        if len(keep_keys) == 0:
            raise ValueError("Your selection resulted in 0 experiments!")

        # Choose target object
        target = copy.copy(self)

        # Helper to filter dict-like attributes by key
        def _filter_dict(d):
            if d is None:
                return None
            return {k: d[k] for k in d.keys() if k in keep_set}

        # Filter all per-experiment dictionaries (they share keys in your design)
        target._tables = _filter_dict(getattr(target, "_tables", None))
        target._quality = _filter_dict(getattr(target, "_quality", None))
        target._scales = _filter_dict(getattr(target, "_scales", None))
        target._arena_params = _filter_dict(getattr(target, "_arena_params", None))
        target._roi_dicts = _filter_dict(getattr(target, "_roi_dicts", None))

        target._distances = _filter_dict(getattr(target, "_distances", None))
        target._angles = _filter_dict(getattr(target, "_angles", None))
        target._areas = _filter_dict(getattr(target, "_areas", None))

        target._videos = _filter_dict(getattr(target, "_videos", None))
        target._video_resolution = _filter_dict(getattr(target, "_video_resolution", None))

        target._exp_conditions = _filter_dict(getattr(target, "_exp_conditions", None))
        target._animal_conditions = _filter_dict(getattr(target, "_animal_conditions", None))
        # _start_markers can be None
        target._start_markers = _filter_dict(getattr(target, "_start_markers", None))

        target._table_paths = _filter_dict(getattr(target, "_table_paths", None))
        target._is_subset = True  # saving it would overwrite the full project, see _raise_if_subset

        return target

    def _raise_if_subset(self, action: str):
        """Raises an error if this is a subset (subset_experiments), which shares the folder with the full project."""
        if getattr(self, "_is_subset", False):
            raise RuntimeError(
                f"{action} is not possible for a subset of a project: it would overwrite the full project in "
                f"{os.path.join(str(self._project_path), str(self._project_name))} with only {len(self._tables)} "
                "experiment(s). Use the full project and take the subset (subset_experiments) afterwards."
            )

    def save(self, file=None, filename: str = None, timestamp: bool = True):
        """Save the current state of the Coordinates object to a pickled file.

        Args:
            file (obj): optional Objet to save, if None, project gets saved
            filename (str): Name of the pickled file to store. If no name is provided, a default is used.
            timestamp (bool): Whether to append a time stamp at the end of the output file name.
        """
        self._raise_if_subset("Saving")

        pkl_out = "{}{}.pkl".format(
            os.path.join(
                self._project_path,
                self._project_name,
                "Coordinates",
                (filename if filename is not None else "deepof_coordinates"),
            ),
            (f"_{int(time())}" if timestamp else ""),
        )

        if file is None:
            with open(pkl_out, "wb") as handle:
                pickle.dump(self, handle, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            with open(pkl_out, "wb") as handle:
                pickle.dump(file, handle, protocol=pickle.HIGHEST_PROTOCOL)

    def save_arena_data(
        self,
        arena_path: str,
        arena_params: dict = None,
        roi_dicts: dict = None,
        scales: dict = None,
        video_resolution: dict = None,
    ) -> None:
        """Save ROI dictionaries, arena parameters, and scales as a single pickle file."""
        _save_arena_data(arena_path, arena_params, roi_dicts, scales, video_resolution)


    def _available_bodyparts(self) -> set:
        """Unprefixed body part names present in this project's skeleton/tables."""
        if self._connectivity is not None and hasattr(self._connectivity, "nodes"):
            return set(self._connectivity.nodes())
        first = get_dt(self._tables, next(iter(self._tables.keys())))
        prefixes = [f"{a}_" for a in (self._animal_ids or []) if a]
        parts = set()
        for col in first.columns:
            bp = col[0] if isinstance(col, tuple) else str(col)
            for p in prefixes:
                if bp.startswith(p):
                    bp = bp[len(p):]
                    break
            parts.add(bp)
        return parts

    @deepof.data_loading._suppress_warning(
        warn_messages=[
            "adjacency_matrix will return a scipy.sparse array instead of a matrix in Networkx 3.0."
        ]
    )
    def get_graph_dataset(
        self,
        animal_id: str = None,
        window_size: int = None,
        #binning info
        bin_size=None,
        bin_index=None,
        precomputed_bins=None,
        samples_max: int = 227272,  # windows per video (~1 GB with default settings); more -> larger window step
        align_video_lengths: bool = False,
        #other info
        precomputed_tab_dict: table_dict = None,
        center: Optional[Union[str, bool]] = None,
        polar: bool = False,
        align: Optional[Union[str, bool]] = None,
        preprocess: bool = True,
        scale: str = "standard",
        dist_standardize: str = "groupwise",
        speed_standardize: str = "groupwise",
        coord_standardize: str = "groupwise",
        return_as_paths: bool = None,
        include_angles: Optional[bool] = None,
        mouse_size_normalization: bool = False,
        include_imputation_mask: bool = False,
        include_kinematics: Optional[bool] = None,
        align_per_window: Optional[bool] = None,
        frame_mask: dict = None,
        per_animal: Optional[bool] = None,
        social_context: bool = True,
        social_range: float = 0.75,
        social_absent_partner: Optional[str] = None,
        centered_speed: Optional[bool] = None,
        _focal: bool = False,
        _fit_only: bool = False,
        **kwargs,
    ) -> table_dict:
        """Generate a dataset with all specified features.

        Defaults align with the finalized DeepOF contrastive recipe (per-animal egocentric windows centered on
        "Center" and aligned on "Spine_1" per window, angles + kinematics + proximity-faded social context, stored
        window ~1.47 s to provide shift room around a 1.0 s model window). Pass explicit values (e.g. center="arena",
        align=False, per_animal=False, include_angles=False, include_kinematics=False) to override for legacy or
        VaDE/VQVAE setups.

        Args:
            animal_id (str): Name of the animal to process. If None (default) all animals are included (per-animal by default for multi-animal projects).
            window_size (int): Stored window length in frames. If None (default), uses ~1.47 s (round(44 * fps / 30), parity-matched to a 1.0 s model window) so contrastive time shifts fit without clipping.
            bin_size (Union[int,str]): bin size for time filtering. None (default, with bin_index None): the whole videos.
            bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
            precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
            samples_max (int): Maximum number of windows per video. If the longest video has more windows at window_step, the window step of ALL videos is raised to the smallest multiple of window_step that keeps it within samples_max (every k-th window: whole videos are used, the frames within a window stay consecutive); meta_info["window_step"] gives the step used. None: window_step as given (all windows, more memory).
            align_video_lengths (bool): If True, all videos are cut to the length of the shortest one, so that every video has the same weight in training. If False (default), all frames of all videos are used.
            precomputed_tab_dict (table_dict): table_dict object for further graph processing. None (default) builds it on the spot.
            center (str or bool): Body part on which coordinates are centered, or 'arena'/False to keep arena coordinates. None (default): 'arena' if polar=True, else 'Center' when present in the skeleton (otherwise 'arena').
            polar (bool): States whether the coordinates should be converted to polar values.
            align (str or bool): Body part to align frames to, or False to disable alignment. None (default): when preprocess=True and centered on a body part, picks the first available of ('Spine_1', 'neck', 'head', 'Nose').
            preprocess (bool): whether to preprocess the data to pass to autoencoders. If False, node features and distance-weighted adjacency matrices on the raw data are returned.
            dist_standardize (str): standardize distance columns as a group (groupwise, default) or individually (per_column)
            speed_standardize (str): standardize speed columns as a group (groupwise, default) or individually (per_column)
            return_as_paths (bool): whether the preprocessed data should only be returned as paths to storage or loaded into RAM in full.
            include_angles (bool): If True, windows additionally contain unsigned angles between three connected body parts as a third array (targets for the regression teacher). None (default): True when preprocess=True, precomputed_tab_dict is None, and angles exist.
            mouse_size_normalization (bool): If True, coordinates of each animal are divided by its own body length. If False (default), coordinates share one body length (per_animal normalizes each focal animal by its own body length regardless).
            include_imputation_mask (bool): If True, every node gets a fourth feature next to x, y and speed: 1 if its position was imputed because of a low likelihood or a missing animal, else 0 (see get_imputation_mask). Only the contrastive model can be trained on it. Defaults to False.
            include_kinematics (bool): If True, the third array additionally contains unscaled kinematics from get_kinematics (targets for the regression teacher). Not available with precomputed_tab_dict. None (default): True when preprocess=True and precomputed_tab_dict is None.
            align_per_window (bool): Only with body parts as center and align, and coord_standardize="groupwise" or None. If True, every window is aligned on its centre frame (window_size // 2) so movement and turning within the window stay in the coordinates while arena position/heading are removed. None (default): True whenever its preconditions are satisfied.
            frame_mask (dict): {video: boolean array over all frames of its table}. Only the frames that are True enter the statistics of the scaling (body length per video, global scalers) and the kinematics (the other frames are interpolated there, see get_kinematics); all frames are scaled and windowed. None (default): all frames.
            per_animal (bool): Only for projects with several animals (ignored otherwise). If True, every animal gets its own focal windows under "<video>::<animal>" with one shared scaler. None (default): True whenever several animals are present, animal_id is None, preprocess=True, center != 'arena', and (not social_context or align).
            social_context (bool): Only with per_animal. If True (default), windows of an animal additionally contain proximity-faded features of each partner as trailing social nodes (only supported by the contrastive model).
            social_range (float): Distance in body lengths at which the social context has faded to 1 / e. Defaults to 0.75.
            social_absent_partner (str): Social context in frames in which a partner is absent (no tracked body part): "zero" (zeros, no invented partner) or "interpolate" (linear interpolation over the absence, the behaviour up to 0.9.0). None (default): taken from pretrained_scaler ("interpolate" for pre-0.9.1 scalers), "zero" for new data.
            centered_speed (bool): Speeds of the nodes centred on the frame instead of lagging it by about two frames (deepof.utils.rolling_speed). None (default): taken from pretrained_scaler as social_absent_partner, False for new data.
            Both choices are stored in meta_info and in the returned scaler, so that a later preprocessing with that scaler (embedding_per_video, readouts) repeats them.
            _focal, _fit_only: internal (one animal of a per_animal dataset: body part names without id prefix; only the samples for the shared scaler).

        Returns:
            merged_features: A graph-based dataset.

        """
        if include_kinematics is True and precomputed_tab_dict is not None:
            raise ValueError("include_kinematics is not available with precomputed_tab_dict")
        if return_as_paths is None:
            return_as_paths = self._very_large_project

        bodyparts = self._available_bodyparts() if (center is None or align is None) else set()
        if center is None:
            center = "arena" if polar else ("Center" if "Center" in bodyparts else "arena")
        else:
            center = center if center else "arena"
        if align is False:
            align = None
        elif align is None and center != "arena" and preprocess:
            align = next((bp for bp in ("Spine_1", "neck", "head", "Nose") if bp in bodyparts and bp != center), None)
        if include_angles is None:
            include_angles = bool(precomputed_tab_dict is None and preprocess and self._angles is not None)
        if include_kinematics is None:
            include_kinematics = bool(precomputed_tab_dict is None and preprocess)
        if align_per_window is None:
            align_per_window = bool(
                preprocess and center != "arena" and align and coord_standardize != "per_column"
            )

        if polar and center != "arena":
            raise ValueError("Polar coordinates can only be centered on the arena (center='arena').")
        if align_per_window and (center == "arena" or not align or not preprocess or coord_standardize == "per_column"):
            raise ValueError("align_per_window needs body parts as center and align (e.g. center='Center', "
                             "align='Spine_1'), preprocess=True and coord_standardize='groupwise' or None (one scale "
                             "for x and y; the rotation of a window would distort coordinates scaled per column).")
        if frame_mask is not None:
            lengths = self.get_table_lengths(tab_dict_for_binning=precomputed_tab_dict)
            missing = sorted(set(lengths) - set(frame_mask))
            wrong = sorted(k for k in lengths if k in frame_mask and len(frame_mask[k]) != lengths[k])
            if missing or wrong:
                raise ValueError(f"frame_mask needs one boolean array per video with one entry per frame; missing: "
                                 f"{missing}, wrong length: {wrong}.")
        choices = resolve_preprocessing_choices(
            dict(social_absent_partner=social_absent_partner, centered_speed=centered_speed),
            kwargs.get("pretrained_scaler"))
        social_absent_partner, centered_speed = choices["social_absent_partner"], choices["centered_speed"]
        several_animals = bool(self._animal_ids) and len(self._animal_ids) > 1 and bool(self._animal_ids[0])
        if per_animal is None:
            per_animal = bool(
                several_animals
                and not _focal
                and animal_id is None
                and preprocess
                and center != "arena"
                and (not social_context or align)
            )
        if (per_animal and several_animals) or _focal:
            if ((animal_id is not None and not _focal) or not preprocess or center == "arena"
                    or (social_context and not align)):
                raise ValueError("per_animal=True needs animal_id=None, preprocess=True, and a body part as center "
                                 "(e.g. center='Center'; with social_context also align, e.g. 'Spine_1').")
        if per_animal and several_animals and not _focal:
            return self._get_graph_dataset_per_animal(
                dict(window_size=window_size, bin_size=bin_size, bin_index=bin_index, precomputed_bins=precomputed_bins,
                     samples_max=samples_max, align_video_lengths=align_video_lengths, center=center, polar=polar,
                     align=align, scale=scale, dist_standardize=dist_standardize, speed_standardize=speed_standardize,
                     coord_standardize=coord_standardize, return_as_paths=return_as_paths,
                     include_angles=include_angles, mouse_size_normalization=mouse_size_normalization,
                     include_imputation_mask=include_imputation_mask, include_kinematics=include_kinematics,
                     align_per_window=align_per_window, frame_mask=frame_mask, social_context=social_context,
                     social_range=social_range, **choices),
                kwargs, precomputed_tab_dict,
            )
        # The reference body parts (first selected animal) of the centering, the outlier test and the window alignment
        ids = ([animal_id] if isinstance(animal_id, str) else list(animal_id)) if animal_id else list(self._animal_ids)
        prefix = f"{ids[0]}_" if ids[0] and not _focal else ""  # _focal: body part names without the id prefix
        reference = None if center == "arena" else prefix + center

        # Defaults to ~1.47 s stored window (44 frames at 30 fps, 37 at 25 fps, parity-matched to a 1.0 s model
        # window so contrastive time shifts fit cleanly without clipping)
        if window_size is None:
            model_win = max(1, int(np.round(self._frame_rate)))
            stored_win = max(model_win, int(np.round(44.0 * float(self._frame_rate) / 30.0)))
            if stored_win % 2 == 0 and model_win % 2 == 1:
                stored_win += 1
            window_size = stored_win
        
        animal_tag = f" ({animal_id})" if (_focal and animal_id) else ""
        load_desc = f"{'Preparing graph' if (_focal and precomputed_tab_dict is not None) else 'Loading tables'}{animal_tag}"
        N_steps=5
        if precomputed_tab_dict is not None:           
            N_steps=2
        with tqdm(total=N_steps, desc=f"{load_desc:<{PROGRESS_BAR_FIXED_WIDTH}}", unit="step") as pbar:
                            
            if precomputed_tab_dict is not None:  # pragma: no cover
                pbar.set_postfix(step="Loading data")

                tab_dict = precomputed_tab_dict 
                
                
                # get first distance only for column names
                dists = self.get_distances_at_key(key=list(tab_dict.keys())[0], selected_id=animal_id)
                edge_feature_names = list(dists.keys())
                # Same for angles
                angles = self.get_angles_at_key(key=list(tab_dict.keys())[0], selected_id=animal_id)
                angle_feature_names = list(angles.keys())
                if _focal:  # the columns of the given tables have no id prefix already
                    edge_feature_names = [_strip_animal_prefix(c, animal_id) for c in edge_feature_names]
                    angle_feature_names = [_strip_animal_prefix(c, animal_id) for c in angle_feature_names]

                pbar.update()
            else:  
                
                pbar.set_postfix(step="Loading coords")

                # Get all relevant features. align_per_window: positions in the arena here, every window is centered
                # and rotated after windowing
                coords = self.get_coords(
                    selected_id=animal_id, center="arena" if align_per_window else center, center_group=True,
                    align=None if align_per_window else align, align_group=True, polar=polar,
                    return_path=return_as_paths,
                )

                pbar.update()
                pbar.set_postfix(step="Loading speeds")

                # Speeds from the unrotated positions: the alignment rotates every frame by its own angle, so the
                # changes of the aligned positions would depend on where the animal is and in which direction it moves
                speeds = self.get_coords(selected_id=animal_id, speed=1, file_name='speed', return_path=return_as_paths,
                                         centered_speed=centered_speed)

                pbar.update()
                pbar.set_postfix(step="Loading distances")

                dists = self.get_distances(selected_id=animal_id, return_path=return_as_paths)
                #get edge names from table
                edge_feature_names = get_dt(dists,list(dists.keys())[0], only_metainfo=True)['columns']

                pbar.update()
                pbar.set_postfix(step="Loading angles")

                angles = self.get_angles(selected_id=animal_id, return_path=return_as_paths)
                #get angle names from table
                angle_feature_names = get_dt(angles,list(angles.keys())[0], only_metainfo=True)['columns']

                masks = None
                if include_imputation_mask:
                    bodyparts = [c[0] for c in get_dt(coords, list(coords.keys())[0], only_metainfo=True)["columns"]
                                 if c[1] == "x"]
                    masks = self.get_imputation_mask(bodyparts, return_path=return_as_paths)

                kinematics = (self.get_kinematics(return_path=return_as_paths, frame_mask=frame_mask)
                              if include_kinematics else None)

                # Merge and extract names
                # Column order coords, speeds, (masks), (angles), (kinematics), distances is assumed by the sorting
                # indices below
                tab_dict = coords.merge(
                    speeds,
                    *([masks] if masks is not None else []),
                    *([angles] if include_angles else []),
                    *([kinematics] if kinematics is not None else []),
                    dists,
                    file_name=f"merged_{animal_id}" if _focal else "merged",
                    save_as_paths=return_as_paths
                    )
                if _focal:
                    # Body part names without the id prefix (the same columns for every animal); the kinematics of the
                    # other animals and of the pairs are dropped
                    own = f"{animal_id}_kinematics"
                    arena_coords = self.get_coords(
                        center="arena", file_name="arena_coords", return_path=return_as_paths
                    ) if social_context else None
                    def _finalize_focal_key(key_in, tab_in, table_path_in, length_in):
                        if social_context:  # appended after the distances (the column order above is kept)
                            tab_in = pd.concat([tab_in, self._social_context_table(
                                get_dt(arena_coords, key_in), animal_id, center, align, length_in, social_range,
                                absent_partner=social_absent_partner)], axis=1)
                        tab_in = tab_in.loc[:, [not (isinstance(c, tuple) and str(c[0]).endswith("kinematics") and c[0] != own)
                                                for c in tab_in.columns]]
                        tab_in.columns = pd.Index([_strip_animal_prefix(c, animal_id) for c in tab_in.columns],
                                                  tupleize_cols=False)
                        tab_dict[key_in] = _save_replacing_table(tab_in, table_path_in, return_as_paths)

                    reliable_lengths, deferred_focal = [], []
                    for key in tab_dict.keys():
                        tab, table_path = get_dt(tab_dict, key, return_path=True)
                        if social_context:
                            rows = None if frame_mask is None else frame_mask[key]
                            bl_map, rel_map = deepof.utils.table_body_lengths(
                                tab, [animal_id], rows=rows, return_reliable=True
                            )
                            length = bl_map[animal_id]
                            if rel_map[animal_id]:
                                reliable_lengths.append(length)
                                _finalize_focal_key(key, tab, table_path, length)
                            else:
                                deferred_focal.append((key, length))
                        else:
                            _finalize_focal_key(key, tab, table_path, np.nan)
                    if deferred_focal:
                        cohort_med = float(np.median(reliable_lengths)) if reliable_lengths else None
                        for key, fallback_len in deferred_focal:
                            tab, table_path = get_dt(tab_dict, key, return_path=True)
                            _finalize_focal_key(
                                key, tab, table_path, cohort_med if cohort_med is not None else fallback_len
                            )
                    edge_feature_names = [_strip_animal_prefix(c, animal_id) for c in edge_feature_names]
                    angle_feature_names = [_strip_animal_prefix(c, animal_id) for c in angle_feature_names]

                pbar.update()
            pbar.set_postfix(step="Get graph info")

            # Get corresponding feature graph
            graph = deepof.utils.connect_mouse(
                animal_ids=(None if _focal else self._animal_ids if animal_id is None else animal_id),
                exclude_bodyparts=(
                    list(
                        set(
                            [
                                re.sub(
                                    r"|".join(
                                        map(re.escape, [i + "_" for i in self._animal_ids])
                                    ),
                                    "",
                                    bp,
                                )
                                for bp in self._excluded
                            ]
                        )
                    )
                    if (self._animal_ids is not None and self._animal_ids[0])
                    else self._excluded
                ),
                graph_preset=self._bodypart_graph,
            )
            # Compares with existing table and removes all nodes from graph that are not part of the table columns
            table_metadata = get_dt(self._tables, list(self._tables.keys())[0], only_metainfo=True)
            table_columns = table_metadata["columns"]
            table_column_names = [column[0] for column in table_columns]
            if _focal:
                table_column_names = [_strip_animal_prefix(name, animal_id) for name in table_column_names
                                      if str(name).startswith(f"{animal_id}_")]
            nodes_to_remove=list(set(list(graph.nodes)) - set(table_column_names))
            for node in nodes_to_remove:
                graph.remove_node(node)

            tab_dict._connectivity = graph

            if type(list(tab_dict.values())[0]) == dict:
                feature_names = pd.Index(get_dt(tab_dict,list(tab_dict.keys())[0], only_metainfo=True)['columns'])
            else:
                feature_names = pd.Index([i for i in list(tab_dict.values())[0].columns])

            # Sorting everything
            nodes = sorted(graph.nodes())
            edges = sorted(tuple(sorted(e)) for e in graph.edges())
            adj_matrix = nx.adjacency_matrix(graph, nodelist=nodes).todense() #adj_matrix in new node order

            # A merged imputation mask (also in a precomputed_tab_dict built with include_imputation_mask) is the fourth
            # node feature
            has_mask = (nodes[0], "mask") in feature_names
            node_feature_names = (
                [(i, "x") for i in nodes]
                + [(i, "y") for i in nodes]
                + nodes
                + ([(i, "mask") for i in nodes] if has_mask else [])
                #+ get_dt(angles,list(angles.keys())[0], only_metainfo=True)['columns'][0:11]
            )

            # Sort indices to have always the same node order
            node_sorting_indices = []
            angle_sorting_indices = []
            edge_sorting_indices = []
            for n in node_feature_names:
                for j, f in enumerate(feature_names):
                    if n == f:
                        node_sorting_indices.append(j)

            for n in angle_feature_names:
                for j, f in enumerate(feature_names):
                    if n == f:
                        angle_sorting_indices.append(j)
            # Kinematics (get_kinematics) follow the angles in the third array. get_kinematics covers all animals, so
            # with animal_id only the columns of the selected animals are kept (<a>_kinematics, and <a>_<b>_kinematics
            # if both are selected): a single-animal dataset must not contain the other animals as targets
            selected_ids = None if animal_id is None else set([animal_id] if isinstance(animal_id, str) else animal_id)
            all_kinematics_indices = [
                j for j, f in enumerate(feature_names) if isinstance(f, tuple) and len(f) == 2
                and str(f[0]).endswith("kinematics")
            ]
            kinematics_sorting_indices = [
                j for j in all_kinematics_indices
                if selected_ids is None or str(feature_names[j][0]) == "kinematics"
                or set(str(feature_names[j][0])[:-len("_kinematics")].split("_")) <= selected_ids
            ]


            inner_link_bool_mask = []
            for e in [tuple(sorted(e)) for e in edges]:
                for j, f in enumerate(edge_feature_names):
                    if e == f:
                        edge_sorting_indices.append(j)

                if len(self._animal_ids) > 1:
                    inner_link_bool_mask.append(
                        len(set([node.split("_")[0] for node in e])) == 1
                    )
            # Positions among the edge columns (preprocess=False slices them first), then in the whole table
            edge_sorting_local = np.array(edge_sorting_indices, dtype=int)
            edge_sorting_indices = (edge_sorting_local + len(node_sorting_indices) + len(angle_sorting_indices)
                                    + len(all_kinematics_indices))  # all kinematics columns lie before the distances

            pbar.update()

        # Create metainfo
        metainfo={}

        # Create graph datasets
        if preprocess:

            to_preprocess, metainfo, global_scaler = tab_dict.preprocess(
                coordinates=self,
                #binning info, explicitely stated as otherwise warnings seem to get suppressed
                bin_size=bin_size,
                bin_index=bin_index,
                precomputed_bins=precomputed_bins,
                samples_max=samples_max,
                align_video_lengths=align_video_lengths,
                downsample_windows=True,  # samples_max raises the window step instead of cutting the videos
                save_as_paths=return_as_paths,
                dist_standardize=dist_standardize,
                speed_standardize=speed_standardize,
                coord_standardize=coord_standardize,
                window_size=window_size,
                scale=scale,
                mouse_size_normalization=mouse_size_normalization,
                frame_mask=frame_mask,
                coord_reference=reference,
                animal_ids=[""] if _focal else None,
                fit_only=_fit_only,
                desc_suffix=animal_tag,
                **kwargs,
                )
            if _fit_only:  # (tables without id prefix, (valid keys, scaler samples, body lengths))
                return tab_dict, (to_preprocess, metainfo, global_scaler)
            # Centering and alignment, also for a later preprocessing of the same data (embedding_per_video)
            metainfo['center'], metainfo['align'], metainfo['align_per_window'] = center, align, bool(align_per_window)
            # Preprocessing choices: in meta_info and in the scaler (a preprocessing with it repeats them)
            metainfo.update(choices)
            # Animal of the nodes (training._node_animals; a per-animal dataset overwrites it with all its ids)
            metainfo['animal_ids'] = [a for a in self._animal_ids if a]
            if isinstance(global_scaler, dict):
                global_scaler = dict(global_scaler, **choices)
            metainfo['node_columns']=feature_names[node_sorting_indices]
            metainfo['edge_columns']=feature_names[edge_sorting_indices]
            metainfo['angle_columns']=feature_names[angle_sorting_indices]
            metainfo['kinematics_columns']=feature_names[kinematics_sorting_indices]
            metainfo['node_channels']=4 if has_mask else 3  # x, y, speed, (imputation mask)
            metainfo['frame_rate']=self._frame_rate
            metainfo['window_step']=metainfo.get('window_step', kwargs.get('window_step', 1))  # the step used
            # Social context nodes (per_animal): after the body parts in every channel block, the same layout
            social_names = list(dict.fromkeys(f[0] for f in feature_names if isinstance(f, tuple) and len(f) == 2
                                              and f[1] == "sx"))
            social_sorting_indices = [[list(feature_names).index((name, channel)) for name in social_names]
                                      for channel in ("sx", "sy", "ss")]
            if social_names:
                metainfo['social_nodes'] = len(social_names)
                metainfo['social_partners'] = len({name.split("_", 1)[0] for name in social_names})
                metainfo['social_columns'] = social_names

            with tqdm(total=len(to_preprocess), desc=f"{f'Reshaping{animal_tag}':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table") as pbar:
                for k in range(0,len(to_preprocess)):
                
                    num_rows=0
                    for key in to_preprocess[k].keys():

                        #load table if not already loaded
                        result = get_dt(to_preprocess[k], key, return_path=True)
                        if result and len(result)==2 :
                            tab = result[0].astype(self._bit_precision.dtype)
                            table_path = result[1]
                        tab_nodes = tab[:, :, node_sorting_indices]
                        if align_per_window:
                            deepof.utils.align_windows(tab_nodes, len(nodes), nodes.index(reference),
                                                       nodes.index(prefix + align))
                        if social_names:
                            blocks = np.split(tab_nodes, metainfo['node_channels'], axis=2)
                            social = [tab[:, :, idx] for idx in social_sorting_indices]
                            social += [np.zeros_like(social[0])] * (len(blocks) - 3)  # imputation mask channel: 0
                            tab_nodes = np.concatenate([part for pair in zip(blocks, social) for part in pair], axis=2)
                        tab_edges = tab[:, :, edge_sorting_indices] 
                        tab_angles = tab[:, :, angle_sorting_indices + kinematics_sorting_indices]
                        dataset = (tab_nodes, tab_edges, tab_angles)

                        num_rows=num_rows+tab.shape[0]
                    

                        # save paths for modified tables (replaces the window table by the reshaped one)
                        to_preprocess[k][key] = _save_replacing_table(dataset, table_path, return_as_paths)
                    # collect shapes (an empty split, e.g. test_videos=0, gets (0,) entries under its own name; before
                    # 2026-11-18 an empty test split overwrote shape_train)
                    name = 'shape_train' if k == 0 else 'shape_test'
                    if len(to_preprocess[k].keys()) > 0:
                        metainfo[name] = [(num_rows, d.shape[1], d.shape[2]) for d in dataset]
                    else:
                        metainfo[name] = [(0,), (0,), (0,)]
                    pbar.update()

            return (
                to_preprocess,
                metainfo,
                adj_matrix,
                tab_dict,
                global_scaler,
            )


        else:  # pragma: no cover
            to_preprocess = tab_dict #np.concatenate(list(tab_dict.values()))

            shapes=[]
            num_rows=0
            with tqdm(total=len(to_preprocess), desc=f"{f'Reshaping{animal_tag}':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="array") as pbar:
                for key in to_preprocess.keys():

                    tab, table_path = get_dt(to_preprocess, key, return_path=True) 

                    tab = np.array(tab).astype(self._bit_precision.dtype)

                    # Split node features (positions, speeds) from edge features (distances)
                    dataset = (
                        tab[:, ~feature_names.isin(edge_feature_names)][
                            :, node_sorting_indices
                        ].reshape([tab.shape[0], len(nodes), -1], order="F"),
                        deepof.utils.edges_to_weighted_adj(
                            adj_matrix,
                            tab[:, feature_names.isin(edge_feature_names)][
                                :, edge_sorting_local  # (whole-table positions until 0.9.1: IndexError)
                            ],
                        ),
                    )
                    num_rows=num_rows+tab.shape[0]


                    # save paths for modified tables (replaces the original table by the reshaped one)
                    to_preprocess[key] = _save_replacing_table(dataset, table_path, return_as_paths)
                    pbar.update()


                metainfo[f'shape_{key}']=[(num_rows, dataset[0].shape[1],dataset[0].shape[2]),(num_rows, dataset[1].shape[1],dataset[1].shape[2])]

            # add standardizations
            metainfo['node_columns']=feature_names[node_sorting_indices]
            metainfo['edge_columns']=feature_names[edge_sorting_indices]
            metainfo['angle_columns']=feature_names[angle_sorting_indices]
            metainfo['node_channels']=4 if has_mask else 3  # x, y, speed, (imputation mask)
            metainfo['dist_standardize'] = dist_standardize
            metainfo['speed_standardize'] = speed_standardize
            metainfo['coord_standardize'] = coord_standardize
            return to_preprocess, metainfo, adj_matrix, tab_dict, None
                
    def _social_context_table(self, coords: pd.DataFrame, animal: str, center: str, align: str, body_length: float,
                              social_range: float, absent_partner: str = "zero") -> pd.DataFrame:
        """Social context of one animal in one video (deepof.utils.social_context_features for every other animal, in
        the order of the animal ids) with the columns ("social<i>_<node>", "sx" / "sy" / "ss")."""
        def positions(aid):
            parts = sorted({c[0] for c in coords.columns if c[1] == "x" and c[0].startswith(aid + "_")})
            xy = np.stack([coords[[(p, "x") for p in parts]].to_numpy(float),
                           coords[[(p, "y") for p in parts]].to_numpy(float)], axis=-1)
            return xy, [p[len(aid) + 1:] for p in parts]

        focal, names = positions(animal)
        if not np.isfinite(body_length) or body_length <= 0:  # animal (almost) never tracked in this video
            body_length = 1.0
            focal = np.full_like(focal, np.nan)
        values, columns = [], []
        for i, other in enumerate([a for a in self._animal_ids if a != animal], start=1):
            partner, partner_names = positions(other)
            nodes, node_names = deepof.utils.social_context_features(
                focal, partner, names, partner_names, center, align, body_length, self._frame_rate, social_range,
                absent_partner=absent_partner)
            for j, node in enumerate(node_names):
                values.append(nodes[:, j])
                columns += [(f"social{i}_{node}", channel) for channel in ("sx", "sy", "ss")]
        return pd.DataFrame(np.concatenate(values, axis=1).astype(self._bit_precision.dtype), index=coords.index,
                            columns=pd.Index(columns, tupleize_cols=False))

    def _get_graph_dataset_per_animal(self, args: dict, kwargs: dict, precomputed_tab_dict=None) -> tuple:
        """get_graph_dataset(per_animal=True): one dataset per animal (own body parts without id prefix, centered and
        aligned on itself, own body length), standardized with one scaler fitted on all animals, pooled under the keys
        "<video>::<animal>". precomputed_tab_dict: {animal: table_dict}, the fourth return value of an earlier call."""
        ids = list(self._animal_ids)
        kwargs = dict(kwargs)
        scaler = kwargs.pop("pretrained_scaler", None)
        tabs, samples, lengths = {}, {}, {}
        if precomputed_tab_dict is not None:
            tabs = {a: precomputed_tab_dict[a] for a in ids}
        if scaler is None or not tabs:
            for a in ids:  # tables of every animal and the samples for the shared scaler
                tab_dict, (_, s, lengths[a]) = self.get_graph_dataset(
                    animal_id=a, _focal=True, _fit_only=True, precomputed_tab_dict=tabs.get(a),
                    pretrained_scaler=animal_scaler(scaler, a),
                    **dict(args, include_kinematics=args["include_kinematics"] and a not in tabs), **kwargs)
                tabs[a] = tab_dict
                for name, values in s.items():
                    samples.setdefault(name, []).extend(values)
        if scaler is None:
            scaler = deepof.utils._pp_fit_global_scaler(
                scale=args["scale"], pretrained_scaler=None, samples=samples,
                dist_standardize=args["dist_standardize"], speed_standardize=args["speed_standardize"],
                coord_standardize=args["coord_standardize"], log_distances=kwargs.get("log_distances", True),
                body_lengths=lengths,
            )
            if scaler is not None:
                scaler["per_animal"] = True
        if isinstance(scaler, dict):  # the preprocessing choices go with the scaler (see PREPROCESSING_CHOICES)
            scaler = dict(scaler, **{name: args[name] for name in PREPROCESSING_CHOICES})

        train, test, meta_info, adjacency = {}, {}, None, None
        base_file_name = kwargs.get("file_name", "preprocessed")
        for a in ids:
            per_animal_kwargs = dict(kwargs, file_name=f"{base_file_name}_{a}")
            (tr, te), meta, adjacency, _, _ = self.get_graph_dataset(
                animal_id=a, _focal=True, precomputed_tab_dict=tabs[a], pretrained_scaler=animal_scaler(scaler, a),
                **dict(args, include_kinematics=False), **per_animal_kwargs)
            train.update({f"{key}{PER_ANIMAL_SEP}{a}": value for key, value in tr.items()})
            test.update({f"{key}{PER_ANIMAL_SEP}{a}": value for key, value in te.items()})
            if meta_info is None:
                meta_info, header = dict(meta), (tr, te)
            else:
                for name in ("shape_train", "shape_test"):
                    if name in meta and name in meta_info:
                        # (entries are plain numbers for an empty split, e.g. test_videos=0)
                        meta_info[name] = [(m[0] + s[0],) + tuple(s[1:]) if np.ndim(m) and np.ndim(s) else s
                                           for m, s in zip(meta[name], meta_info[name])]
        # Windows of one video stay together (all its animals; important when splitting or shuffling by video)
        order = lambda d: {k: d[k] for k in sorted(d, key=lambda k: k.rsplit(PER_ANIMAL_SEP, 1))}
        meta_info.update(per_animal=True, animal_ids=ids)
        return ((header[0].new_dict_same_header(order(train)), header[1].new_dict_same_header(order(test))),
                meta_info, adjacency, tabs, scaler)

    # noinspection PyDefaultArgument
    def get_supervised_parameters(self) -> dict:
        """Return the most frequent behaviour in a window of window_size frames.

        Args:
            hparams (dict): dictionary containing hyperparameters to overwrite

        Returns:
            defaults (dict): dictionary with overwritten parameters. Those not specified in the input retain their default values

        """
        if not hasattr(self, '_supervised_parameters'):
            self.reset_supervised_parameters()


        return copy.copy(self._supervised_parameters)


    # noinspection PyDefaultArgument
    def reset_supervised_parameters(self) -> dict:
        """Return the most frequent behaviour in a window of window_size frames.

        Args:
            hparams (dict): dictionary containing hyperparameters to overwrite

        Returns:
            defaults (dict): dictionary with overwritten parameters. Those not specified in the input retain their default values

        """
        defaults = {
            "close_contact_tol": 25,                           # Body parts need to be 25 mm apart or closer
            "side_contact_tol": 50,                            # Sides need to be 50 mm apart or closer
            #"rearing_tol": 50,                                 # Distance between nose and tail_base needs to be 50 mm or less (from top view as mosue stands up)
            "median_filter_width": int(self._frame_rate/2),    # Width of median filter, determins smoothing degree of behavior signals
            "follow_frames": int(self._frame_rate/2),          # Frames over which following is considered, Half of a second
            "min_follow_frames": int(self._frame_rate/4),      # Minimum time mouse needs to follow, Quarter of a second
            "follow_tol": 25,                                  # Tail base of followed mouse needs to be 25 mm or closer to Nose of following mouse up to follow_frames in the past
            "climb_tol": 0.15,                                 # If mouse nouse is 15% or more of it's length outside of the arena for it to count as climbing
            "sniff_arena_tol": 12.5,                           # Noses needs to be 12.5 mm apart from the arena edge or closer
            "min_immobility": int(self._frame_rate),           # Min Time interval the mouse needs to be immobile to be counted as immobility, 1 second 
            #"max_immobility": 120*int(self._frame_rate),      # Max Time interval the mouse needs to be immobile to be counted as immobility, 2 minutes (anything longer is counted as "sleeping")                              
            "stationary_threshold": 40,                        # 40 mm per s, Speed below which the mouse is considered to only move neglegibly, before: 2 pixel per frame
            "nose_likelihood": 0.85,                           # Minimum degree of certainty of the Nose position prediction, relevant for lookaround and sniffing
        }

        self._supervised_parameters = defaults 
        if not getattr(self, "_is_subset", False):  # a subset only keeps them in memory
            self.save(timestamp=False)


    # noinspection PyDefaultArgument
    def set_supervised_parameters(self, hparams: dict = {}):
        """Return the most frequent behaviour in a window of window_size frames.

        Args:
            hparams (dict): dictionary containing hyperparameters to overwrite

        Returns:
            defaults (dict): dictionary with overwritten parameters. Those not specified in the input retain their default values

        """
        self._raise_if_subset("set_supervised_parameters")
        params = self.get_supervised_parameters()

        for k, v in hparams.items():
            if k in list(params.keys()):
                params[k] = v
            else:
                warning_message = (
                "\033[38;5;208m\n"
                "Warning! At least one of the given parameter names does not match any supervised parameter names!"
                "\nPlease check if you spelled the parameter name correctly!"
                "\033[0m"
            )
                warnings.warn(warning_message)

        self._supervised_parameters = params
        self.save(timestamp=False)  

    # noinspection PyDefaultArgument
    #from memory_profiler import profile
    #@profile
    @deepof.data_loading._suppress_warning(
        warn_messages=[
            "Creating an ndarray from ragged nested sequences .* is deprecated. If you meant to do this, you must specify 'dtype=object' when creating the ndarray."
        ]
    )
    def supervised_annotation(
        self,
        center: str = "Center",
        align: str = "Spine_1",
        custom_behaviors: list[deepof.annotation_utils.DeepOF_behavior] = None,
        custom_behavior_context: dict = {}
    ) -> table_dict:
        """Annotates coordinates with behavioral traits using a supervised pipeline.

        Args:
            center (str): Body part to center coordinates on. "Center" by default.
            align (str): Body part to rotationally align the body parts with. "Spine_1" by default.
            custom_behaviors (list[DeepOF_behavior]): a list of custom DeepOF_behavior objects. Added at the beginning of supervised behaviors if provided
            custom_behavior_context (dict): a dictionary containing additional information you need for your custom behaviors

        Returns:
            table_dict: A table_dict object with all supervised annotations per experiment as values.

        """
        deepof.skeleton.check_supervised_support(getattr(self, "_skeleton", None), self._bodypart_graph)
        # Additional old version error for better user feedback, can get removed in a few versions
        if not (hasattr(self, "_run_numba")):
            raise ValueError(
                """You are trying to use a deepOF project that was created with version 0.6.3 or earlier.\n
            This is not supported by the current version of deepof"""
            )  # pragma: no cover
        
        deepof.annotation_utils.validate_custom_behaviors(custom_behaviors,custom_behavior_context)
        self._custom_behaviors=deepof.annotation_utils.assign_custom_behavior_colors(custom_behaviors)
        self._custom_continuous_behavior_names=[]
        if self._custom_behaviors is not None:
            self._custom_continuous_behavior_names=[ #collect custom continous behaviors
                custom_behavior.name for 
                custom_behavior in self._custom_behaviors 
                if custom_behavior.output_type==deepof.annotation_utils.Behavior_output.CONTINUOUS
            ]

        # get immobility classifer
        self._trained_model_path = os.path.join(self._project_path, self._project_name, "trained_models",)  
        immobility_estimator = deepof.utils.load_precompiled_model(
            None,
            download_path="https://datashare.mpcdf.mpg.de/s/kiLpLy1dYNQrPKb/download",
            model_path=os.path.join("trained_models", "deepof_supervised","deepof_supervised_huddle_estimator.pkl"),
            model_name="Immobility classifier"
            ) 

    
        N_preprocessing_steps=2+len(self._animal_ids)
        N_processing_steps=len(self._tables.keys())
        
        with tqdm(total=N_preprocessing_steps, desc=f"{'data preprocessing':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="step") as pbar:

            pbar.set_postfix(step="Loading raw coords")

            tag_dict = {}
            params = self.get_supervised_parameters()

            #get all kinds of tables
            raw_coords = self.get_coords(center=None, file_name='raw', return_path=self._very_large_project)
            pbar.update()
            pbar.set_postfix(step="Loading coords")
            def load_coords():
                try:
                    return self.get_coords(center=center, align=align, align_group=False, return_path=self._very_large_project)
                except ValueError:
                    try:
                        return self.get_coords(center="Center", align="Spine_1", align_group=False, return_path=self._very_large_project)
                    except ValueError:
                        return self.get_coords(center="Center", align="Nose", align_group=False, return_path=self._very_large_project)

            # Disable warnings manually around ThreadPoolExecutor
            # Reason: ThreadPoolExecutor will break the warnings if warning decorator functions are accessed in parallel
            with warnings.catch_warnings(record=True) as caught_warnings:  

                # Disable warning decorators
                token = suppress_warnings_context.set(False)

                # Manually set warnings to ignore
                warning = "Creating an ndarray from ragged nested sequences .* is deprecated. If you meant to do this, you must specify 'dtype=object' when creating the ndarray."
                ignore_warning=f"(\n)?.*{warning}.*"
                warnings.filterwarnings("ignore", message=ignore_warning)  
                
                # Parallel execution of data gathering
                with ThreadPoolExecutor() as executor:
                    future_coords = executor.submit(load_coords)
                    future_speeds = executor.submit(self.get_coords, speed=1, file_name='speeds', return_path=self._very_large_project)
                    future_dists = executor.submit(self.get_distances, return_path=self._very_large_project)
                    future_angles = executor.submit(self.get_angles, return_path=self._very_large_project)

                    coords = future_coords.result()
                    speeds = future_speeds.result()
                    dists = future_dists.result()
                    angles = future_angles.result()
                pbar.update()
                pbar.set_postfix(step="Loading distances")
            
            # Display caught and not ignored warnings
            for caught_warning in caught_warnings:
                warnings.warn(caught_warning.message)
            
            # Reset warning decorators
            suppress_warnings_context.reset(token)


            #get kinematics
            pbar.set_postfix(step="Loading kinematics")
            # Per animal id, as compute_immobility expects for every animal with an id (also a single one)
            if not any(self._animal_ids):
                features_dict = (
                    deepof.post_hoc.align_deepof_kinematics_with_unsupervised_labels(
                        self, center=center, align=align, include_angles=False, return_path=self._very_large_project
                    )
                )
                pbar.update() 
            else:  # pragma: no cover
                features_dict={}
                for _id in self._animal_ids:
                    features_dict[_id]=deepof.post_hoc.align_deepof_kinematics_with_unsupervised_labels(
                        self,
                        center=center,
                        align=align,
                        animal_id=_id,
                        include_angles=False,
                        file_name='kinematics_'+_id,
                        return_path=self._very_large_project
                    )
                    pbar.update() 

        with tqdm(total=N_processing_steps, desc=f"{'supervised annotations':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="table") as pbar:
            # noinspection PyTypeChecker
            for key in self._tables.keys():
                               
                pbar.set_postfix(step="supervised tagging")

                # Remove indices and add at the very end, to avoid conflicts if
                # frame_rate is specified in project
                duckdb_file = ''
                table = ''
                if isinstance(raw_coords[key], dict):
                    duckdb_file = raw_coords[key].get("duckdb_file")
                    table = raw_coords[key].get("table")
                if isinstance(raw_coords[key], str) or (isinstance(duckdb_file, str) and isinstance(table, str)):
                    tag_index = get_dt(raw_coords,key, only_metainfo=True, load_index=True)['index_column']
                else:
                    tag_index = raw_coords[key].index

                supervised_tags = deepof.annotation_utils.supervised_tagging(
                    self,
                    raw_coords=raw_coords,
                    coords=coords,
                    dists=dists,
                    angles=angles,
                    full_features=features_dict,
                    speeds=speeds,
                    key=key, 
                    immobility_estimator=immobility_estimator,
                    center=center,
                    align=align,
                    params=params,
                    run_numba=self._run_numba,
                    custom_behaviors = custom_behaviors,
                    custom_behavior_context = custom_behavior_context
                )

                supervised_tags.index = tag_index

                pbar.set_postfix(step="post processing")

                quality=self.get_quality().filter_videos([key])
                quality[key] = get_dt(quality,key)
                table_dict={key:supervised_tags}
                # Set table_dict to NaN if animals are missing
                table_dict = deepof.utils.set_missing_animals(
                    self, 
                    table_dict, 
                    quality,
                    animal_ids=self._animal_ids + ["supervised"],
                    animal_presence_threshold = self._animal_presence_threshold,
                    )
                supervised_tags = table_dict[key]

                # Add missing tags to all animals
                presence_masks = deepof.utils.compute_animal_presence_mask(quality, animal_presence_threshold=self._animal_presence_threshold)   
                for animal in self._animal_ids:
                    supervised_tags[
                        "{}missing".format(("{}_".format(animal) if animal else ""))
                    ] = (1 - presence_masks[key][animal].values)

                # save paths for modified tables
                table_path = os.path.join(coords._table_path,key, key + '_' + "supervised_annotations")
                tag_dict[key] = save_dt(supervised_tags,table_path,self._very_large_project) 

                pbar.update() 

        del features_dict, dists, speeds, coords, raw_coords

        supervised_annotation_instance = TableDict(
            tag_dict,
            typ="supervised",
            table_path=os.path.join(self._project_path, self._project_name, "Tables"),
            animal_ids=self._animal_ids,
            arena=self._arena,
            arena_dims=self._arena_dims,
            connectivity=self._connectivity,
            exp_conditions=self._exp_conditions,
        )
        if getattr(self, "_is_subset", False):
            print("\033[33mInfo! The annotations of a subset are only returned, not saved as supervised_annotations.pkl: "
                  "this file belongs to the full project.\033[0m")
        else:
            self.save(file=supervised_annotation_instance, filename="supervised_annotations", timestamp=False)

        return supervised_annotation_instance

    def deep_unsupervised_embedding(
        self,
        preprocessed_object: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        adjacency_matrix: np.ndarray = None,
        meta_info: Optional[dict] = None,
        #binning info
        bin_size=None,
        bin_index=None,
        precomputed_bins=None,
        samples_max=None,
        #model info (None defers to CommonFitCfg / TurtleTeacherCfg / VaDECfg / ContrastiveCfg defaults)
        embedding_model: Optional[str] = None,
        encoder_type: Optional[str] = None,
        batch_size: Optional[int] = None,
        latent_dim: Optional[int] = None,
        epochs: Optional[int] = None,
        log_history: Optional[bool] = None,
        log_hparams: bool = False,
        n_clusters: Optional[int] = None,
        kmeans_loss: Optional[float] = None,
        temperature: Optional[float] = None,
        contrastive_similarity_function: Optional[str] = None,
        contrastive_loss_function: Optional[str] = None,
        beta: Optional[float] = None,
        tau: Optional[float] = None,
        output_path: str = "",
        pretrained: Optional[str] = False,
        save_checkpoints: Optional[bool] = None,
        save_weights: bool = True,
        input_type: str = False,
        run: Optional[int] = None,
        kl_annealing_mode: Optional[str] = None,
        kl_warmup: Optional[int] = None,
        reg_cat_clusters: Optional[float] = None,
        recluster: Optional[bool] = None,
        interaction_regularization: Optional[float] = None,
        bootstrap_training: bool = False,
        bootstrap_block_len: int = 250,
        random_seed: Optional[int] = None,
        **kwargs,
    ) -> Tuple:  # pragma: no cover
        """Annotates coordinates using a deep unsupervised autoencoder or contrastive model.

        Model-specific arguments left as None inherit the defaults from the config dataclasses in
        deepof.clustering.model_utils_new (CommonFitCfg, TurtleTeacherCfg, VaDECfg, ContrastiveCfg).

        Args:
            preprocessed_object (tuple): Tuple containing a preprocessed object (X_train, y_train, X_test, y_test).
            adjacency_matrix (np.ndarray): adjacency matrix of the connectivity graph to use.
            meta_info (dict): Metadata dictionary returned by get_graph_dataset.
            bin_size (Union[int,str]): bin size for time filtering.
            bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
            precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
            samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
            embedding_model (str): Name of the embedding model to use: "Contrastive" (default), "VaDE", or "VQVAE".
            encoder_type (str): Encoder architecture to use: "TCN" (default), "recurrent", or "transformer".
            batch_size (int): Batch size for training (None: CommonFitCfg default).
            latent_dim (int): Latent dimension size (None: CommonFitCfg default).
            epochs (int): Maximum number of epochs to train the model (None: CommonFitCfg default).
            log_history (bool): Whether to log the history of the model to TensorBoard.
            log_hparams (bool): Whether to log the hyperparameters of the model to TensorBoard.
            n_clusters (int): Number of latent clusters for VaDE/VQVAE models.
            kmeans_loss (float): Weight of the gram loss, which adds a regularization term to VaDE and VQVAE models which penalizes the correlation between the dimensions in the latent space.
            temperature (float): Temperature parameter for contrastive loss functions (None: ContrastiveCfg default).
            contrastive_similarity_function (str): Similarity function between positive and negative pairs (None: ContrastiveCfg default).
            contrastive_loss_function (str): Contrastive loss function (None: ContrastiveCfg default, "softclt").
            beta (float): Beta (concentration) parameter for the hard_dcl contrastive loss. Higher values lead to 'harder' negative samples.
            tau (float): Tau parameter for the dcl and hard_dcl contrastive losses, indicating positive class probability.
            output_path (str): Path to save the trained model and all log files.
            pretrained (str): Whether to load a pretrained model. If False, model is trained from scratch. If not, must be the path to a saved model.
            save_checkpoints (bool): Whether to save checkpoints of the model during training.
            save_weights (bool): Whether to save the weights of the model during training. Defaults to True.
            input_type (str): Type of the preprocessed_object passed as the first parameter. See deepof.data.TableDict for more details.
            run (int): Run number for the model. Used to save the model and log files. Optional.
            kl_annealing_mode (str): Mode of the KL annealing. Must be one of "linear", "sigmoid", or "tf_sigmoid".
            kl_warmup (int): Number of epochs to warm up the KL annealing.
            reg_cat_clusters (bool): whether to penalize uneven cluster membership in the latent space, by minimizing the KL divergence between cluster membership and a uniform categorical distribution.
            recluster (bool): whether to recluster after training using a Gaussian Mixture Model. Only valid for VaDE.
            interaction_regularization (float): weight of the interaction regularization term for all encoders.
            bootstrap_training (bool): If true, will train by sampling from data with replacement for stability estimation. False per default.
            bootstrap_block_len (int): Minimum number of samples that stay in the same block during boots_trapping to reduce effect of window overlap. Will be rounded up to a multiple of the batch size. 
            random_seed (int): Random seed to be used for mainly data loader shuffling
            **kwargs: Additional keyword arguments to pass to the model.

        Returns:
            Tuple: Tuple containing all trained models. See specific model documentation under deepof.clustering.training for details.
        """
        
        # get full pretrained model path
        if pretrained:
            pretrained = os.path.join(self._project_path, self._project_name, "Trained_models","models",pretrained)  
        else:
            pretrained = None

        try:
            model_val, model_score, model_part, log_summary = deepof.clustering.training.train_deepof_model(
                preprocessed_object=preprocessed_object,
                adjacency_matrix=adjacency_matrix,
                meta_info=meta_info,
                model_name=embedding_model,
                encoder_type=encoder_type,
                batch_size=batch_size,
                latent_dim=latent_dim,
                epochs=epochs,
                log_history=log_history,
                n_clusters=n_clusters,
                kmeans_loss=kmeans_loss,
                temperature=temperature,
                contrastive_similarity_function=contrastive_similarity_function,
                contrastive_loss_function=contrastive_loss_function,
                beta=beta,
                tau=tau,
                output_path=os.path.join(
                    self._project_path,
                    self._project_name,
                    output_path,
                    "Trained_models",
                ),
                data_path=os.path.join(self._project_path, self._project_name, 'Tables'),
                pretrained=pretrained,
                save_weights=save_weights if save_checkpoints is None else save_checkpoints,
                run=run,
                kl_annealing_mode=kl_annealing_mode,
                kl_warmup=kl_warmup,
                reg_cat_clusters=reg_cat_clusters,
                recluster=recluster,
                interaction_regularization=interaction_regularization,
                bootstrap_training=bootstrap_training,
                bootstrap_block_len=bootstrap_block_len,
                random_seed=random_seed,
                **kwargs,
            )
        except IndexError:
            raise ValueError(
                "No pretrained model found for the given parameters. Please train a model first."
            )  # pragma: no cover

        # returns a list of trained pytorch models
        return model_val, model_score, model_part, log_summary


class TableDict(dict):
    """Main class for storing a single dataset as a dictionary with individuals as keys and pandas.DataFrames as values.

    Includes methods for generating training and testing datasets for the supervised and unsupervised models.
    """

    def __init__(
        self,
        tabs: Dict,
        typ: str,
        table_path: str = None,
        arena: str = None,
        arena_dims: np.array = None,
        animal_ids: List = tuple([""]),
        center: str = None,
        connectivity: nx.Graph = None,
        polar: bool = None,
        exp_conditions: dict = None,
        #start_markers: dict = None,
        shapes: Dict = {},
    ):
        """Store single datasets as dictionaries with individuals as keys and pandas.DataFrames as values.

        Includes methods for generating training and testing datasets for the autoencoders.

        Args:
            tabs (Dict): Dictionary of pandas.DataFrames with individual experiments as keys.
            typ (str): Type of the dataset. Examples are "coords", "dists", and "angles". For logging purposes only.
            table_path (str): Path to the root directory that is going to be used to save table iterations.
            arena (str): Type of the arena. Must be one of "circular-autodetect", "circular-manual", or "polygon-manual". Handled internally.
            arena_dims (np.array): Dimensions of the arena in mm.
            animal_ids (list): list of animal ids.
            center (str): Type of the center. Handled internally.
            connectivity (nx.Graph): Bodypart graph of a mouse.
            polar (bool): Whether the dataset is in polar coordinates. Handled internally.
            exp_conditions (dict): dictionary with experiment IDs as keys and experimental conditions as values.
            start_markers (dict): dictionary with experiment IDs as keys and start markers as values.
            shapes (Dict): Dictionary containing the shapes of all stored tables

        """
        super().__init__(tabs)
        self._type = typ
        self._center = center
        self._connectivity = connectivity
        self._polar = polar
        self._arena = arena
        self._arena_dims = arena_dims
        self._animal_ids = animal_ids
        self._exp_conditions = exp_conditions
        #self._start_markers = start_markers
        self._table_path = table_path
        self._shapes = shapes


    def filter_videos(self, keys: list) -> table_dict:
        """Return a subset of the original table_dict object, containing only the specified keys.

        Useful, for example, to select data coming from videos of a specified condition.

        Args:
            keys (list): List of keys to keep.

        Returns:
            TableDict: Subset of the original table_dict object, containing only the specified keys.
        """
        table = deepof.utils.deepcopy(self)
        assert np.all([k in table.keys() for k in keys]), "Invalid keys selected"

        return self.new_dict_same_header({k: value for k, value in table.items() if k in keys})
            
    def filter_condition(self, exp_filters: dict) -> table_dict:
        """Return a subset of the original table_dict object, containing only videos belonging to the specified experimental condition.

        Args:
            exp_filters (dict): experimental conditions and values to filter on.

        Returns:
            TableDict: Subset of the original table_dict object, containing only the specified keys.
        """
        table = deepof.utils.deepcopy(self)

        for exp_condition, exp_value in exp_filters.items():

            filtered_table = {
                k: value
                for k, value in table.items()
                if self._exp_conditions[k][exp_condition].values == exp_value
            }
            table = TableDict(
                filtered_table,
                self._type,
                self._table_path,
                connectivity=self._connectivity,
                exp_conditions={
                    k: value
                    for k, value in self._exp_conditions.items()
                    if k in filtered_table.keys()
                },
            )

        return table
    
    def filter_id(self, selected_id: str = None) -> table_dict:
        """Filter a TableDict object to keep only those columns related to the selected id.

        Leave labels untouched if present.

        Args:
            selected_id (str): select a single animal on multi animal settings. Defaults to None (all animals are processed).

        Returns:
            table_dict: Filtered TableDict object, keeping only the selected animal.
        """
        tabs = self.copy()
        for key, val in tabs.items():

            tabs[key] = deepof.utils.filter_animal_id_in_table(val, selected_id, self._type)

        return self.new_dict_same_header(tabs)

    
    def new_dict_same_header(self, tabs: dict = None, only_keys: bool=False):
        """Creates a new table dict based on a given dictionary and the existing header information.

        Args:
            tabs (dict): Dictionary of table entries 
            only_keys (bool): Copy dictionary keys and create empty dictionary with same keys

        Returns:
            table_dict: New TableDict object, based on given tabs and existing header info.
        """


        #create empty dict with same keys
        if tabs is None and only_keys:
            tabs={key: None for key in self.keys()}
        #create empty dict
        elif tabs is None:
            tabs={}

        return TableDict(
            tabs,
            typ = self._type,
            table_path = self._table_path,
            arena = self._arena,
            arena_dims = self._arena_dims,
            animal_ids = self._animal_ids,
            center = self._center,
            connectivity = self._connectivity,
            polar = self._polar,
            exp_conditions=self._exp_conditions,
            #start_markers=self._start_markers,
        )

    def _prepare_projection(self) -> np.ndarray:
        """Return a numpy ndarray from the preprocessing of the table_dict object, ready for projection into a lower dimensional space."""
        labels = None

        X = {k: np.mean(v, axis=0) for k, v in self.items()}
        X = np.concatenate(
            [np.array(exp)[:, np.newaxis] for exp in X.values()], axis=1
        ).T

        return X, labels

    def _projection(
        self,
        projection_type: str,
        n_components: int = 2,
        kernel: str = None,
    ) -> Tuple[Any, Any]:
        """Return a training set generated from the 2D original data (time x features) and a specified projection to an n_components space.

        The sample parameter allows the user to randomly pick a subset of the data for performance or visualization reasons. For internal usage only.

        Args:
            projection_type (str): Projection to be used.
            n_components (int): Number of components to project to.
            kernel (str): Kernel to be used for the random and PCA algorithms.

        Returns:
            tuple: Tuple containing projected data and projection type.
        """
        X, labels = self._prepare_projection()

        if projection_type == "random":
            projection_type = random_projection.GaussianRandomProjection(
                n_components=n_components
            )
        elif projection_type == "pca":
            projection_type = KernelPCA(n_components=n_components, kernel=kernel)
        elif projection_type == "umap":  # pragma: no cover
            projection_type = umap.UMAP(n_components=n_components)

        X = projection_type.fit_transform(X)

        if labels is not None:
            return X, labels, projection_type

        return X, projection_type

    def random_projection(
        self, n_components: int = 2, kernel: str = "linear"
    ) -> Tuple[Any, Any]:
        """Return a training set generated from the 2D original data (time x features) and a random projection to a n_components space.

        The sample parameter allows the user to randomly pick a subset of the data for
        performance or visualization reasons.

        Args:
            n_components (int): Number of components to project to. Default is 2.
            kernel (str): Kernel to be used for projections. Defaults to linear.

        Returns:
            tuple: Tuple containing projected data and projection type.
        """
        return self._projection("random", n_components=n_components, kernel=kernel)

    def pca(self, n_components: int = 2, kernel: str = "linear") -> Tuple[Any, Any]:
        """Return a training set generated from the 2D original data (time x features) and a PCA projection to a n_components space.

        The sample parameter allows the user to randomly pick a subset of the data for
        performance or visualization reasons.

        Args:
            n_components (int): Number of components to project to. Default is 2.
            kernel (str): Kernel to be used for projections. Defaults to linear.

        Returns:
            tuple: Tuple containing projected data and projection type.
        """
        return self._projection("pca", n_components=n_components, kernel=kernel)

    def umap(
        self,
        n_components: int = 2,
    ) -> Tuple[Any, Any]:  # pragma: no cover
        """Return a training set generated from the 2D original data (time x features) and a PCA projection to a n_components space.

        The sample parameter allows the user to randomly pick a subset of the data for
        performance or visualization reasons.

        Args:
            n_components (int): Number of components to project to. Default is 2.

        Returns:
            tuple: Tuple containing projected data and projection type.

        """
        return self._projection(
            "umap",
            n_components=n_components,
        )

    def merge(self, *args, ignore_index=False, file_name='merged', save_as_paths=False):
        """Take a number of table_dict objects and merges them to the current one.

        Returns a table_dict object of type 'merged'.
        Only annotations of the first table_dict object are kept.

        Args:
            *args (table_dict): table_dict objects to be merged.
            ignore_index (bool): ignore index when merging. Defaults to False.
            file_name (str): Name that is used for saving the merged table
            save_as_paths (bool): If True, Saves merged datasets as paths to file locations instead of keeping tables in RAM

        Returns:
            table_dict: Merged table_dict object.
        """
        args = [copy.deepcopy(self)] + list(args)

        merged_dict={}
        for key in args[0]:
            merged_tab = []
            for tabdict in args:

                #load table 
                tab = get_dt(tabdict, key)

                merged_tab.append(tab)

            merged_tab=pd.concat(merged_tab, axis=1, ignore_index=ignore_index, join="inner")

            # save paths for modified tables
            table_path = os.path.join(self._table_path,key, key + '_' + file_name)
            merged_dict[key] = save_dt(merged_tab,table_path,save_as_paths)           

        merged_tables = TableDict(
            merged_dict,
            typ="merged",
            table_path=self._table_path,
            connectivity=self._connectivity,
        )

        # Retake original table dict properties
        merged_tables._animal_ids = self._animal_ids

        return merged_tables

    def get_training_set(
        self, current_table_dict: table_dict, test_videos: Union[int, list] = 0
    ) -> tuple:
        """Generate training and test sets as table_dicts for model training.

        Intended for internal usage only.

        Args:
            current_table_dict (table_dict): table_dict object containing the data to be used for training.
            test_videos (Union[int, list]): Number of videos to be used for testing or keys of test videos. Defaults to 0.

        Returns:
            IF there are no test videos:
            X_train (table_dict): only training data
            ELSE:
            tuple: Tuple containing training data, test data (as table_dicts), and test keys (if any).
        """

        # Padding of videos with slightly different lengths
        # Making sure that the training and test sets end up balanced in terms of labels

        keys=np.array(list(current_table_dict.keys()))

        if isinstance(test_videos,int):
            # own generator (the same draw as the former np.random.seed(42), without reseeding the global one)
            test_indices = np.random.RandomState(42).choice(
                range(len(current_table_dict)), test_videos, replace=False,
            )
            test_keys = keys[test_indices]
        elif isinstance(test_videos,list) and all([key in list(current_table_dict.keys()) for key in test_videos]):
                    
            test_keys = test_videos
        else: # pragma: no cover
            raise ValueError("\"test_videos\" bust be either an integer that denotes the numebr of test videos or a list of valid keys that denote test videos.")  
        
        train_keys = list(set(keys)-set(test_keys))

        X_test = TableDict({},current_table_dict._type, current_table_dict._table_path)
        if len(test_keys) > 0:
            try:
                X_test = current_table_dict.filter_videos(test_keys)   
                X_train = current_table_dict.filter_videos(train_keys)  
            except ValueError:  # pragma: no cover
                test_keys = np.array([], dtype=int)
                X_train = copy.deepcopy(current_table_dict)
                warnings.warn(
                    "Could not find more than one sample for at least one condition. "
                    "Partition between training and test set was not possible."
                )

        else:
            X_train = copy.deepcopy(current_table_dict)

        return (
            X_train,
            X_test,
            test_keys,
        )



    # ========== Main preprocess method ==========


    # ---------------------------------------------------------------------
    # Method to add to TableDict (keep preprocess() unchanged; add preprocess_new)
    # ---------------------------------------------------------------------
    def preprocess(
        self,
        coordinates,
        window_size: int = None,
        window_step: int = 1,
        bin_size=None,
        bin_index=None,
        precomputed_bins=None,
        samples_max: int = 227272,
        align_video_lengths: bool = False,
        downsample_windows: bool = False,
        scale: str = "standard",
        pretrained_scaler=None,
        test_videos: int = 0,
        interpolate_normalized: int = 10,
        filter_low_variance: bool = False,
        file_name: str = "preprocessed",
        save_as_paths: Optional[bool] = None,
        shuffle: bool = False,
        dist_standardize: str = "groupwise",
        speed_standardize: str = "groupwise",
        coord_standardize: str = "groupwise",
        log_distances: bool = True,
        mouse_size_normalization: bool = False,
        frame_mask: Optional[dict] = None,
        coord_reference: Optional[str] = None,
        animal_ids: Optional[list] = None,
        fit_only: bool = False,
        desc_suffix: str = "",
    ) -> tuple:
        """
        Preprocess pose tables for model training (refactor of preprocess).

        animal_ids: animal ids of the body part names in the tables (None: those of the project; [""] for tables of
        one animal without id prefix, as built by get_graph_dataset(per_animal=True)). fit_only: stop after step 1 and
        return (valid keys, samples for the global scalers, body lengths), to fit one scaler on several table dicts.

        Pipeline:
        1. Filter by time bins, drop all-NaN tables
        2. Collect samples to fit global scalers (size-normalized but not standardized)
        3. Apply full scaling (size per video, standardization over all videos) and save
        4. Extract sliding windows for training

        frame_mask ({video: boolean array over all frames of its table}): only these frames enter the statistics (body
        length per video, global scalers); all frames are scaled. coord_reference (body part column name, e.g.
        "Center"): the coordinate scaler is fitted on, and outliers are tested with, the positions relative to it.

        samples_max: without downsample_windows, videos longer than samples_max frames are cut at that length (callers
        that map window i to frame i, e.g. post_hoc.annotate_time_chunks). With downsample_windows (get_graph_dataset),
        whole videos are used and, if the longest one has more than samples_max windows at window_step, the window step
        of all videos is raised to the smallest multiple of window_step that keeps it within samples_max (uniform
        downsampling of the window starts; the frames within a window stay consecutive). The step used is returned as
        metainfo["window_step"].
        """
        SCALERS = {"standard", "minmax", "robust"}

        # ========== Step 0: Validation & setup ==========

        if window_size is None:
            window_size = int(np.round(coordinates._frame_rate))
        if scale and scale not in SCALERS:
            raise ValueError(f"Invalid scaler: {scale}")
        if save_as_paths is None:
            save_as_paths = bool(coordinates._very_large_project)

        keys_list = sorted(self.keys())
        if animal_ids is None:
            animal_ids = coordinates._animal_ids

        # Time bins. Without downsample_windows, videos longer than samples_max are cut (not downsampled, so that the
        # frames within a window stay consecutive); with it, whole videos and a larger window step (below)
        bin_kwargs = dict(
            coordinates=coordinates,
            bin_size=bin_size,
            bin_index=bin_index,
            precomputed_bins=precomputed_bins,
            tab_dict_for_binning=self,
            samples_max=None if downsample_windows else samples_max,
            down_sample=False,
            table_lengths=coordinates.get_table_lengths(tab_dict_for_binning=self),
            warned=set(),
        )
        bin_info = _preprocess_time_bins(align_lengths=align_video_lengths, **bin_kwargs)
        no_bins = bin_size is None and bin_index is None and precomputed_bins is None
        if align_video_lengths and no_bins and bin_info:
            full_info = _preprocess_time_bins(align_lengths=False, **bin_kwargs)
            used, longest = min(len(b) for b in bin_info.values()), max(len(b) for b in full_info.values())
            if used < longest:
                print(
                    "\033[33m\n"
                    f"Info! All videos are cut to the length of the shortest one ({used} frames, longest video: "
                    f"{longest} frames), so that every video has the same weight in training. "
                    "Set align_video_lengths=False to use all frames."
                    "\033[0m"
                )
        if downsample_windows and samples_max is not None and bin_info:
            longest = max(len(b) for b in bin_info.values())
            n_windows = (longest - window_size) // window_step + 1 if longest >= window_size else 0
            if n_windows > samples_max:
                factor = int(np.ceil(n_windows / samples_max))
                print(
                    "\033[33m\n"
                    f"Info! The longest video has {n_windows} windows at window_step={window_step}, more than "
                    f"samples_max={samples_max}: every video is downsampled to every {factor}. window "
                    f"(window_step={window_step * factor}), so that whole videos are used. Set samples_max=None to keep "
                    f"window_step={window_step} (more memory)."
                    "\033[0m"
                )
                window_step = window_step * factor

        # ========== Step 1: Collect samples for global scaler fitting ==========

        pass1_desc = (
            f"Fitting scaler{desc_suffix}"
            if fit_only
            else (f"Validating tables{desc_suffix}" if (pretrained_scaler is not None and desc_suffix) else f"Sampling{desc_suffix}")
        )
        valid_keys, samples, _refs, body_lengths = deepof.utils._pp_pass1_collect_samples(
            self,
            keys_list=keys_list,
            animal_ids=animal_ids,
            bin_info=bin_info,
            samples_max=None if downsample_windows else samples_max,  # scaler sample: at most 227272 rows per video
            scale=scale,
            pretrained_scaler=pretrained_scaler,
            filter_low_variance=filter_low_variance,
            dist_standardize=dist_standardize,
            speed_standardize=speed_standardize,
            coord_standardize=coord_standardize,
            log_distances=log_distances,
            mouse_size_normalization=mouse_size_normalization,
            frame_mask=frame_mask,
            coord_reference=coord_reference,
            desc=pass1_desc,
        )

        if not valid_keys:
            raise ValueError(
                "No data left to preprocess: the selected frames (time bins) of all videos contain only NaNs."
            )
        if fit_only:
            return valid_keys, samples, body_lengths
        if isinstance(test_videos, int) and test_videos > len(valid_keys):
            raise ValueError(
                f"test_videos={test_videos} exceeds the number of videos with data ({len(valid_keys)}); videos whose "
                "selected frames contain only NaNs are skipped."
            )

        # ========== Step 2: Fit global scaler ==========

        global_scaler = deepof.utils._pp_fit_global_scaler(
            scale=scale,
            pretrained_scaler=pretrained_scaler,
            samples=samples,
            dist_standardize=dist_standardize,
            speed_standardize=speed_standardize,
            coord_standardize=coord_standardize,
            log_distances=log_distances,
            body_lengths=body_lengths,
        )

        # ========== Step 3: Apply scaling + save ==========

        table_temp = deepof.utils._pp_pass2_scale_and_save(
            self,
            coordinates=coordinates,
            valid_keys=valid_keys,
            bin_info=bin_info,
            animal_ids=animal_ids,
            scale=scale,
            global_scaler=global_scaler,
            filter_low_variance=filter_low_variance,
            interpolate_normalized=interpolate_normalized,
            dist_standardize=dist_standardize,
            speed_standardize=speed_standardize,
            coord_standardize=coord_standardize,
            log_distances=log_distances,
            mouse_size_normalization=mouse_size_normalization,
            file_name=file_name,
            save_as_paths=save_as_paths,
            frame_mask=frame_mask,
            coord_reference=coord_reference,
            desc=f"Scaling{desc_suffix}",
        )

        # ========== Step 4: Extract windows ==========

        X_train, X_test, test_index = self.get_training_set(table_temp, test_videos)

        X_train, train_shape = deepof.utils.extract_windows(
            to_window=X_train,
            window_size=window_size,
            window_step=window_step,
            save_as_paths=save_as_paths,
            shuffle=shuffle,
            windows_desc=f"Get training windows{desc_suffix}",
        )

        if test_videos and len(test_index) > 0:
            X_test, test_shape = deepof.utils.extract_windows(
                to_window=X_test,
                window_size=window_size,
                window_step=window_step,
                save_as_paths=save_as_paths,
                shuffle=shuffle,
                windows_desc=f"Get testing windows{desc_suffix}",
            )
        else:
            test_shape = (0,)

        to_preprocess = (X_train, X_test)

        metainfo = {
            "shape_train": train_shape,
            "shape_test": test_shape,
            "window_step": window_step,  # the step used (downsample_windows may have raised it)
            "dist_standardize": dist_standardize,
            "speed_standardize": speed_standardize,
            "coord_standardize": coord_standardize,
            "mouse_size_normalization": mouse_size_normalization,
        }

        return to_preprocess, metainfo, global_scaler


    def _get_data_tables(self, key: str) -> Tuple[Union[np.ndarray, pd.DataFrame], Optional[Union[np.ndarray, pd.DataFrame]]]:
        """
        Retrieves the main data table and an optional edge data table for a given key.
        
        This helper standardizes the data retrieval, always returning a tuple of
        (main_table, edge_table), where edge_table can be None.
        """
        raw_data = get_dt(self, key)
        if isinstance(raw_data, tuple) and len(raw_data) > 0:
            return raw_data[0], raw_data[1] if len(raw_data) > 1 else None
        return raw_data, None

    def _get_sample_indices(self, table: Union[np.ndarray, pd.DataFrame], n_windows: int, no_nans: bool, rng = None) -> np.ndarray:
        """
        Generates a contiguous block of sample indices for a single table.
        
        If no_nans is True, it first filters out rows containing NaNs before sampling.
        The returned indices are always relative to the original, unfiltered table.
        """
        if no_nans:
            if isinstance(table, pd.DataFrame):
                valid_rows_mask = ~table.isna().any(axis=1)
                source_table = table[valid_rows_mask]
            else: # np.ndarray
                valid_rows_mask = ~np.isnan(table).any(axis=tuple(range(1, table.ndim)))
                source_table = table[valid_rows_mask]
            original_indices = np.where(valid_rows_mask)[0]
        else:
            source_table = table
            original_indices = np.arange(len(table))

        # Ensure we don't sample more windows than available
        n_windows_to_sample = min(n_windows, len(source_table))

        # Determine the last possible start position
        max_start = len(source_table) - n_windows_to_sample
        
        # Select a random start position
        if rng is None:
            rng = np.random.default_rng(0)  # or raise
        start = rng.integers(low=0, high=max(1, max_start + 1))
        end = start + n_windows_to_sample

        # Map the relative slice back to the original table's indices
        return original_indices[start:end]

    def _slice_data(self, data: Union[np.ndarray, pd.DataFrame], indices: np.ndarray) -> Union[np.ndarray, pd.DataFrame]:
        """Slices a numpy array or pandas DataFrame using the provided indices."""
        if isinstance(data, pd.DataFrame):
            return data.iloc[indices]
        return data[indices]

    def _get_edge_slice(self, 
                        edge_table: Optional[Union[np.ndarray, pd.DataFrame]],
                        sampled_main_table: Union[np.ndarray, pd.DataFrame], 
                        indices: np.ndarray) -> Union[np.ndarray, pd.DataFrame]:
        """
        Gets the corresponding slice from the edge table or creates a zero-filled
        placeholder if the edge table does not exist.
        """
        if edge_table is not None:
            return self._slice_data(edge_table, indices)
        
        # Create a zero-filled placeholder with the same shape and type
        zeros = np.zeros_like(sampled_main_table)
        if isinstance(sampled_main_table, pd.DataFrame):
            return pd.DataFrame(zeros, columns=sampled_main_table.columns, index=sampled_main_table.index)
        return zeros


    def sample_windows_from_data(self,
                                 time_bin_info: Dict[str, np.ndarray] = None,
                                 N_windows_tab: int = 10000,
                                 return_edges: bool = False,
                                 no_nans: bool = False) -> Union[Tuple[np.ndarray, Dict], Tuple[np.ndarray, np.ndarray, Dict]]:
        """
        Samples a set of windows from data entries, enhancing readability and reducing complexity.

        Args:
            time_bin_info (dict, optional): Pre-defined indices to sample for each key. 
                                            If provided, sampling logic is bypassed and the rows are returned in the
                                            order of its keys, so that they match the data the indices were taken from.
                                            Defaults to None.
            N_windows_tab (int): Max number of windows to sample from each recording if time_bin_info is not given.
            return_edges (bool): If True, returns a second dataset for edges.
            no_nans (bool): If True and time_bin_info is not given, only samples from rows without NaNs.
                            Note: This may result in non-contiguous original indices.

        Returns:
            - np.array: The concatenated main dataset (X_data).
            - np.array: The concatenated edge dataset (a_data), if return_edges is True.
            - dict: A dictionary with the sampled indices for each key (time_bin_info).
        """
        if time_bin_info is None:
            time_bin_info = {}

        X_data_list, a_data_list = [], []
        output_time_bin_info = {}

        # Determine if we should use provided indices or generate new ones.
        use_provided_indices = bool(time_bin_info)
        missing = sorted(set(time_bin_info) - set(self.keys()))
        if missing:
            raise ValueError(f"time_bin_info contains experiments without data: {missing}.")

        for key in (time_bin_info if use_provided_indices else self).keys():
            main_table, edge_table = self._get_data_tables(key)

            if use_provided_indices:
                indices = time_bin_info[key]
            else:
                indices = self._get_sample_indices(main_table, N_windows_tab, no_nans)
            
            output_time_bin_info[key] = indices

            # Slice the main data table and append to our list
            sampled_x = self._slice_data(main_table, indices)
            X_data_list.append(sampled_x)
            
            # Handle the edge data if requested
            if return_edges:
                sampled_a = self._get_edge_slice(edge_table, sampled_x, indices)
                a_data_list.append(sampled_a)

        # Concatenate all the pieces into final numpy arrays
        X_data = pd.concat(X_data_list).values if isinstance(X_data_list[0], pd.DataFrame) else np.concatenate(X_data_list, axis=0)

        if return_edges:
            a_data = pd.concat(a_data_list).values if isinstance(a_data_list[0], pd.DataFrame) else np.concatenate(a_data_list, axis=0)
            return X_data, a_data, output_time_bin_info
        
        return X_data, output_time_bin_info
    

if __name__ == "__main__":
    # Remove excessive logging
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
