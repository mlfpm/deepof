# @author NoCreativeIdeaForGoodusername
# encoding: utf-8
# module deepof

"""Plotting utility functions for the deepof package."""
import calendar
import copy
import os
import re
import time
import warnings
import itertools
from typing import Any, List, NewType, Tuple, Union, Optional, NamedTuple
from tqdm import tqdm
import cv2
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import clear_output
from matplotlib.patches import Ellipse, Patch
from natsort import os_sorted
from scipy.interpolate import interp1d
from sklearn.impute import IterativeImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
import umap
import hdbscan
from hdbscan.validity import validity_index
from scipy.stats import kruskal, chi2_contingency, entropy, mannwhitneyu, wilcoxon, friedmanchisquare
from scipy.spatial.distance import pdist, squareform
from statsmodels.stats.multitest import multipletests
#from skbio.stats.distance import permanova, DistanceMatrix




import deepof.conditions
import deepof.post_hoc
import deepof.utils
from deepof.data_loading import get_dt
from deepof.config import (
    PROGRESS_BAR_FIXED_WIDTH,
    ONE_ANIMAL_COLOR_MAP,
    TWO_ANIMALS_COLOR_MAP_NONDIRECTIONAL,
    TWO_ANIMALS_COLOR_MAP_DIRECTIONAL,
    CUSTOM_BEHAVIOR_COLOR_MAP,
    CONTINUOUS_COLOR_MAP,
    DEEPOF_8_BODYPARTS,
    DEEPOF_11_BODYPARTS,
    DEEPOF_14_BODYPARTS,
    BODYPART_COLORS,
    SINGLE_BEHAVIORS,
    SYMMETRIC_BEHAVIORS,
    ASYMMETRIC_BEHAVIORS,
    CONTINUOUS_BEHAVIORS,
    CONTINUOUS_UNITS,
    ARENA_COLOR,
    ROI_COLORS,
    DistanceUnit,
    TimeUnit,
)
from deepof.annotation_utils import DeepOF_behavior, Behavior_scope, Behavior_output



# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)


def hex_to_BGR(hex_color):
    color = hex_color.lstrip('#')
    return tuple(int(color[i:i+2], 16) for i in (4, 2, 0))

def BGR_to_hex(bgr_color):
    r, g, b = bgr_color[2], bgr_color[1], bgr_color[0]
    return "#{:02X}{:02X}{:02X}".format(r, g, b)

def RGB_to_hex(rgb_color):
    r, g, b = rgb_color[0], rgb_color[1], rgb_color[2]
    return "#{:02X}{:02X}{:02X}".format(r, g, b)

def RGB_to_BGR(rgb_color):
    r, g, b = rgb_color[0], rgb_color[1], rgb_color[2]
    return tuple([b,g,r])

def BGR_to_RGB(bgr_color):
    b, g, r = bgr_color[0], bgr_color[1], bgr_color[2]
    return tuple([r,g,b])

def get_behavior_colors(behaviors: list, animal_ids: Union[list, pd.DataFrame]=None, custom_behaviors: List[DeepOF_behavior] =None, include_continuous = False):
    """
    Gets corresponding colors for all supervised behaviors or clusters within behaviors list.

    Args:
        behaviors (list): List of strings containing behaviors
        animal_ids Union[list,pd.DataFrame]: Either list of strings representing animal ids or supervised dataframe from which said list can be automatically extracted.

    Returns:
        list: A list of strings that contain hex color codes for each behavior. Behaviors unknown to deepOF get colors from a fallback palette.
    """    


    # Organize input
    if type(behaviors)==str:
        behaviors=[behaviors]
    if animal_ids is None:
        pass
    elif type(animal_ids) == str:
        animal_ids=[animal_ids]
    # extract aids from data frame columns    
    elif type(animal_ids)==pd.DataFrame:
        animal_ids_raw=animal_ids.columns
        # Get list of all aids in each behavior
        animal_ids_raw=[s.split('_')[:-1] for s in animal_ids_raw]
        # Flatten list
        flat_aid_list = [aid for aid_list in animal_ids_raw for aid in aid_list]
        animal_ids=list(np.sort(np.unique(flat_aid_list)))
        if len(animal_ids) == 0:
            animal_ids = ['']
    else:
        animal_ids=list(np.sort(animal_ids))
        
    #######
    # Set cluster colors
    #######

    # Find all cluster behaviors if any
    clusters=[re.search(r'Cluster(_| )\d+', behavior)[0] 
                for behavior 
                in behaviors
                if (re.search(r'Cluster(_| )\d+', behavior)) is not None
    ]
    # Find maximum Cluster
    Cluster_max=1
    if len(clusters) > 0:
        Cluster_max=np.max([int(re.search(r'\d+', cluster)[0]) for cluster in clusters])+1
    # Generate color map of appropriate length
    cluster_colors = np.tile(
        list(sns.color_palette("tab20").as_hex()),
        int(np.ceil(Cluster_max / 20)),
    )

    #######
    # Set supervised colors
    #######

    # Behavior name lists. 
    single_behaviors=list(ONE_ANIMAL_COLOR_MAP.keys())
    continuous_behaviors=list(CONTINUOUS_COLOR_MAP.keys())
    symmetric_behaviors=list(TWO_ANIMALS_COLOR_MAP_NONDIRECTIONAL.keys())
    asymmetric_behaviors=list(TWO_ANIMALS_COLOR_MAP_DIRECTIONAL.keys())

    # Create name-color dictionaries for all in the current setting possible behaviors
    if animal_ids is None or animal_ids[0]=='':
        supervised = single_behaviors              
        supervised_colors = {key: val[0] for key, val in ONE_ANIMAL_COLOR_MAP.items()}
        if include_continuous:
            supervised = supervised + continuous_behaviors
            supervised_colors = supervised_colors | {key: val[0] for key, val in CONTINUOUS_COLOR_MAP.items()}

        # append custom behaviors
        if custom_behaviors is not None:
            palette = itertools.cycle(CUSTOM_BEHAVIOR_COLOR_MAP.values())
            supervised = [custom_behavior.name for custom_behavior in custom_behaviors] + supervised
            supervised_colors.update({
                custom_behavior.name: (
                    next(palette)[0] if custom_behavior.color is None  # the palette holds color pairs (one per animal)
                    else (custom_behavior.color if isinstance(custom_behavior.color, str) else custom_behavior.color[0])
                )
                for custom_behavior in custom_behaviors
            })

    elif len(animal_ids)==1:
        supervised = [animal_ids[0] + "_" + behavior for behavior in single_behaviors]            
        supervised_colors = {animal_ids[0] + "_" + key: val[0] for key, val in ONE_ANIMAL_COLOR_MAP.items()}
        if include_continuous:
            supervised = supervised + [animal_ids[0] + "_" + behavior for behavior in continuous_behaviors]
            supervised_colors = supervised_colors | {animal_ids[0] + "_" + key: val[0] for key, val in CONTINUOUS_COLOR_MAP.items()}
        
        # append custom behaviors
        if custom_behaviors is not None:
            palette = itertools.cycle(CUSTOM_BEHAVIOR_COLOR_MAP.values())
            supervised = [animal_ids[0] + "_" + custom_behavior.name for custom_behavior in custom_behaviors] + supervised
            supervised_colors.update({
                animal_ids[0] + "_" + custom_behavior.name: (
                    next(palette)[0] if custom_behavior.color is None  # the palette holds color pairs (one per animal)
                    else (custom_behavior.color if isinstance(custom_behavior.color, str) else custom_behavior.color[0])
                )
                for custom_behavior in custom_behaviors
            })

    else:
        supervised, supervised_colors = generate_behavior_combinations(animal_ids,True,True,True, include_continuous, custom_behaviors)

    # Select appropriate color for all given behaviors. Behaviors unknown to deepOF (e.g. labels from other
    # sources) get colors from a fallback palette, in order of appearance
    fallback_colors = iter(np.tile(list(sns.color_palette("Set1").as_hex()), len(behaviors)))
    colors=[]
    for behavior in behaviors:
        if behavior in clusters:
            colors.append(cluster_colors[int(re.search(r'\d+', behavior)[0])])
        elif behavior in supervised:
            colors.append(supervised_colors[behavior])
        else:
            colors.append(next(fallback_colors))

    return colors


def generate_behavior_combinations(
    animal_ids,
    symmetric_behaviors: Union[bool, List]=True,
    asymmetric_behaviors: Union[bool, List]=True,
    single_behaviors: Union[bool, List]=True,
    continuous_behaviors: Union[bool, List]=True,
    custom_behaviors: List[DeepOF_behavior] = None,
):
    """Return (result_list, color_dict) with full column names and their colors."""
    custom_behaviors = custom_behaviors or []

    # Resolve behavior lists (built-ins + customs by scope)
    sym = list(SYMMETRIC_BEHAVIORS) if symmetric_behaviors is True else []
    asym = list(ASYMMETRIC_BEHAVIORS) if asymmetric_behaviors is True else []
    single = list(SINGLE_BEHAVIORS) if single_behaviors is True else []
    cont = list(CONTINUOUS_BEHAVIORS) if continuous_behaviors is True else []

    if isinstance(symmetric_behaviors, list):
        sym = symmetric_behaviors
    if isinstance(asymmetric_behaviors, list):
        asym = asymmetric_behaviors
    if isinstance(single_behaviors, list):
        single = single_behaviors
    if isinstance(continuous_behaviors, list):
        cont = continuous_behaviors

    # Add custom behaviors by scope
    for b in custom_behaviors:
        if b.scope == Behavior_scope.PAIR_NONDIRECTIONAL:
            sym.append(b.name)
        elif b.scope == Behavior_scope.PAIR_DIRECTIONAL:
            asym.append(b.name)
        elif b.scope == Behavior_scope.INDIVIDUAL:
            (cont if b.output_type == Behavior_output.CONTINUOUS else single).append(b.name)

    ids = [""] if (animal_ids is None or (isinstance(animal_ids,list) and len(animal_ids[0])==0) or (isinstance(animal_ids,str) and len(animal_ids)==0)) else [f"{aid}_" for aid in animal_ids]
    n = len(ids)

    # Custom color lookup (user-provided .color or from palette)
    custom_colors = {}
    palette = itertools.cycle(CUSTOM_BEHAVIOR_COLOR_MAP.values())
    for b in custom_behaviors:
        custom_colors[b.name] = b.color if b.color is not None else next(palette)

    result = []
    color_dict = {}

    # Symmetric (nondirectional) pairs
    for beh in sym:
        col = custom_colors.get(beh, TWO_ANIMALS_COLOR_MAP_NONDIRECTIONAL.get(beh))
        for a, b in itertools.combinations(ids, 2):
            key = f"{a}{b}{beh}"
            result.append(key)
            color_dict[key] = col if isinstance(col, str) else col[0]

    # Asymmetric (directional) pairs
    for beh in asym:
        c = custom_colors.get(beh, TWO_ANIMALS_COLOR_MAP_DIRECTIONAL.get(beh))
        c0, c1 = c if isinstance(c, (tuple, list)) else (c, c)
        remember=[]
        for a, b in itertools.permutations(ids, 2):
            key = f"{a}{b}{beh}"
            result.append(key)
            color_dict[key] = c0 if b+a not in remember else c1
            remember.append(a+b)

    # Single-mouse behaviors
    for i, aid in enumerate(ids):
        for beh in single:
            if beh == "missing":
                continue
            key = f"{aid}{beh}"
            result.append(key)

            c = custom_colors.get(beh, ONE_ANIMAL_COLOR_MAP.get(beh))
            if isinstance(c, (tuple, list)):
                color_dict[key] = c[0] if n <= 1 else c[i % 2]
            else:
                color_dict[key] = c

    # Special case for missing (if requested)
    if "missing" in single:
        for i, aid in enumerate(ids):
            key = f"{aid}missing"
            result.append(key)
            c0, c1 = ONE_ANIMAL_COLOR_MAP["missing"]
            color_dict[key] = c0 if n <= 1 else (c0 if i % 2 == 0 else c1)
            
    # continuous-mouse behaviors
    for i, aid in enumerate(ids):
        for beh in cont:

            key = f"{aid}{beh}"
            result.append(key)

            c = custom_colors.get(beh, CONTINUOUS_COLOR_MAP.get(beh))
            if isinstance(c, (tuple, list)):
                color_dict[key] = c[0] if n <= 1 else c[i % 2]
            else:
                color_dict[key] = c

    return result, color_dict


def calculate_average_arena(
    all_vertices: dict[List[Tuple[float, float]]], num_points: int = 10000
) -> np.array:
    """
    Calculates the average arena based on a list of polynomial vertices
    lists representing arenas. Polynomial vertices can have different lengths and start at different positions

    Args:
        all_vertices (dict[List[Tuple[float, float]]]): A dictionary of lists of 2D tuples representing the vertices of the arenas.
        num_points (int): number of points in the averaged arena.

    Returns:
        numpy.ndarray: A 2D NumPy array containing the averaged arena.
    """

    # ensure that enough points are available for interpolation
    max_length = max(len(lst) for lst in all_vertices.values()) + 1
    assert (
        num_points > max_length
    ), "The num_points variable needs to be larger than the longest list of vertices!"

    # initialize averaged arena polynomial
    avg_points = np.empty([num_points, 2])
    avg_points.fill(0.0)

    # iterate over all arenas
    for key in all_vertices.keys():
        # calculate relative segment lengths between vertices
        vertices = np.stack(all_vertices[key]).astype(float)
        vertices = np.insert(vertices, 0, vertices[-1, :]).reshape(
            -1, 2
        )  # close polynomial
        xy1 = vertices[:-1, :]
        xy2 = vertices[1:, :]
        segment_lengths = np.sqrt(((xy1 - xy2) ** 2).sum(1))
        segment_lengths = segment_lengths / (np.sum(segment_lengths) + 0.00001)

        # Calculate the number of additional points for each segment
        N_new_points = np.round(segment_lengths * (num_points)).astype(int)

        # ensure that the sum of all lengths after discretization is the chosen interpolated length
        if np.sum(N_new_points) != (num_points):
            N_new_points[np.argmax(N_new_points)] += num_points - np.sum(N_new_points)

        # cumulative sum for indexing and new empty arrays
        Cumsum_points = np.insert(np.cumsum(N_new_points), 0, 0)
        intp_points = np.empty([num_points, 2])
        intp_points.fill(np.nan)

        # Fill interpolated arena with new values from interpolation for all edges
        for j in range(len(vertices) - 1):

            start_point = vertices[j, :]
            end_point = vertices[j + 1, :]
            interp_points = N_new_points[j]

            intp_points[Cumsum_points[j] : Cumsum_points[j + 1], 0] = np.linspace(
                start_point[0], end_point[0], interp_points
            )
            intp_points[Cumsum_points[j] : Cumsum_points[j + 1], 1] = np.linspace(
                start_point[1], end_point[1], interp_points
            )
 
        # check orientation to correct for clockwise / counterclockwise differences with signed area
        s = np.sign(0.5 * np.sum(intp_points[:,0] * np.roll(intp_points[:,1], -1) - np.roll(intp_points[:,0], -1) * intp_points[:,1]))
        if s <= 0:
            intp_points = intp_points[::-1].copy()
        
        # reorganize points so that array starts at top left corner and sum to average
        min_pos = np.argmin(np.sum(intp_points, 1))
        avg_points[0 : (num_points - min_pos)] += intp_points[min_pos:]
        avg_points[(num_points - min_pos) :] += intp_points[:min_pos]
        first_arena = False

    avg_points = avg_points / len(all_vertices)

    return avg_points


def _keep_videos(table, keys):
    """Subset of a TableDict or dict with only the given (existing) video keys."""
    keys = [k for k in table.keys() if k in set(keys)]
    if hasattr(table, "filter_videos"):
        return table.filter_videos(keys)
    return {k: table[k] for k in keys}


def _filter_embeddings(
    coordinates,
    embeddings,
    soft_counts,
    supervised_annotations,
    exp_condition,
    condition_source: str = "composition",
):
    """Auxiliary function to plot_embeddings. Filters all available data based on the provided keys and experimental condition."""
    # Get experimental conditions per video
    if embeddings is None and supervised_annotations is None:
        raise ValueError(
            "Either embeddings and soft_counts or supervised_annotations must be provided."
        )  # pragma: no cover

    if embeddings is not None:
        soft_counts = _keep_videos(soft_counts, embeddings.keys())
    keys = list((embeddings if embeddings is not None else supervised_annotations).keys())
    # One condition per video; videos left out by condition_source (e.g. "exclude_mixed") are dropped below
    if coordinates.get_exp_conditions:
        video_conds = deepof.conditions.video_conditions(
            coordinates.get_exp_conditions, exp_condition, getattr(coordinates, "get_animal_conditions", None),
            condition_source, keys=keys,
        )
    else:  # project without experimental conditions: keep all videos
        video_conds = {k: "None" for k in keys}
    concat_hue = [video_conds[k] for k in keys if k in video_conds]

    # Keep only those experiments for which we have an experimental condition assigned
    if embeddings is not None:
        embeddings = {
            key: val
            for key, val in embeddings.items()
            if key in video_conds
        }
        soft_counts = {
            key: val
            for key, val in soft_counts.items()
            if key in video_conds
        }
    if supervised_annotations is not None:
        supervised_annotations = {
            key: val
            for key, val in supervised_annotations.items()
            if key in video_conds
        }

    return embeddings, soft_counts, supervised_annotations, concat_hue


def _preprocess_embedding_evaluation(
    coordinates: "coordinates",
    embeddings: "table_dict",
    supervised_annotations: "table_dict",
    include_behaviors: list = None,
    window_size: int = None,
    alignment_mode: str = "any",
    minimum_number_of_positives: int = 200,
    normalize: bool = True,
    random_state: int = 0,
) -> pd.DataFrame:
    """Compute embedding-quality metrics for every detected binary behavior.

    Detects binary behavior columns in *supervised_annotations*, aligns them
    with the corresponding embeddings, and computes compactness, logistic-
    regression separability, and kNN label agreement for each behavior.

    Args:
        coordinates (coordinates): deepOF project (reserved for future metadata).
        embeddings (table_dict): Experiment ID → embedding array (T, D).
        supervised_annotations (table_dict): Experiment ID → annotation DataFrame.
        include_behaviors (list): list of behaviors to include in evaluation, if None, defaults to a subset of up behaviors
        window_size(int): window size used for the model. If None, size get'S estmated from difference in size of embeddings and supervised annotations.
        alignment_mode (str): How embedding windows and supervised detections should be aligned. Can be "center" (embedding window is labled as the behavior that occurs in its central frame) or "any" (embedding window is labled as the behavior(s) that occur in an of its frames).         
        minimum_number_of_positives (int): minimum number of frame-wise occurences of a behavior to perform analysis.
        normalize (bool): Normalizes ap and knn based on positive rate. 
        random_state (int): random state used for computations for reproducibility. Default is 0
        
    Returns:
        pd.DataFrame: One row per behavior with all metric columns.
    """

    # get all continuous behaviors
    continuous_behaviors=[]
    if coordinates._custom_behaviors is not None:
        for custom_behavior in coordinates._custom_behaviors:
            if custom_behavior.output_type==Behavior_output.CONTINUOUS:
                continuous_behaviors.append(custom_behavior.name)
    continuous_behaviors = continuous_behaviors+CONTINUOUS_BEHAVIORS

    first_key=list(supervised_annotations.keys())[0]
    all_behaviors=get_dt(supervised_annotations, first_key, only_metainfo=True)['columns']
    noncontinuous_behaviors = [behavior for behavior in all_behaviors if str.split(behavior,'_')[-1] not in continuous_behaviors ]

    if include_behaviors is None:
        behaviors, _ = generate_behavior_combinations(
            coordinates._animal_ids, 
            single_behaviors=["stat-active","stat-passive","moving","stat-lookaround","sniff-arena","climb-arena"],
            symmetric_behaviors=["nose2nose","sidebyside"],
            asymmetric_behaviors=["following"],
            continuous_behaviors=False,
        )
        # re-sort behaviors to nicer order
        behavior_order = ["moving", "stat-active", "stat-passive", "stat-lookaround", "sniff-arena", "climb-arena", "nose2nose", "sidebyside", "following"]
        rank = {s: i for i, s in enumerate(behavior_order)}
        resorted_behaviors = os_sorted(behaviors, key=lambda x: rank[x.rsplit("_", 1)[-1]])

        include_behaviors = resorted_behaviors

    noncontinuous_behaviors = [behavior for behavior in include_behaviors if behavior in noncontinuous_behaviors]

    # Global spread for compactness normalisation (trace of the covariance of all embeddings), accumulated video by
    # video (Chan et al. merge of means and squared deviations), so that the embeddings are never all in memory
    n_all, mean_all, m2_all = 0, None, None
    for k in embeddings:
        Z = np.asarray(get_dt(embeddings, k), np.float64)
        if Z.shape[0] == 0:
            continue
        n_k, mean_k = Z.shape[0], Z.mean(axis=0)
        m2_k = ((Z - mean_k) ** 2).sum(axis=0)
        if mean_all is None:
            n_all, mean_all, m2_all = n_k, mean_k, m2_k
        else:
            delta = mean_k - mean_all
            n_new = n_all + n_k
            mean_all = mean_all + delta * n_k / n_new
            m2_all = m2_all + m2_k + delta ** 2 * n_all * n_k / n_new
            n_all = n_new
        del Z
    trace_all = float(m2_all.sum() / (n_all - 1)) if n_all > 1 else float("nan")


    # Sample aligned embeddings and labels
    Xs, ys = [], {}
    for key in embeddings.keys():

        current_emb, current_sup = deepof.utils.align_embeddings_at_key(
            embeddings=embeddings,
            supervised_annotations=supervised_annotations,
            key=key,
            window_size=window_size,
            alignment_mode=alignment_mode,  
        )

        sample_ids = np.random.default_rng(random_state).choice(
            range(current_emb.shape[0]), np.min([current_emb.shape[0], 1000]), replace=False,
        )

        Xs.append(current_emb[sample_ids])

        for beh in noncontinuous_behaviors:

            if beh not in ys.keys():
                ys[beh]=[]
            
            ys[beh].append(np.asarray(current_sup[beh].iloc[sample_ids], dtype=np.float32))
    
    X = np.concatenate(Xs, axis=0)
    y = {beh: np.concatenate(ys[beh], axis=0) for beh in noncontinuous_behaviors}

    # Calculate metrics per behavior
    rows = []
    for beh in tqdm(noncontinuous_behaviors, desc="Evaluating embeddings", unit="behavior"):

        yb = (y[beh] > 0.5)
        n = int(X.shape[0]) if X.size > 0 else 0
        n_pos = int(yb.sum()) if y[beh].size > 0 else 0
        pos_rate = float(n_pos / max(1, n)) if n > 0 else float("nan")

        row = {"behavior": beh, "n_windows": n, "pos_windows": n_pos, "pos_rate": pos_rate}

        # Too few windows with, or too few without the behavior (nothing to compare with) → NaN metrics
        if min(n_pos, n - n_pos) < minimum_number_of_positives or X.size == 0:
            warning_message = (
                "\033[38;5;208m\n"
                f"Warning! Not enough instances found of behavior {beh} within supervised_annotations.\n"
                f"Found {n_pos} windows with and {n - n_pos} without it, needed {minimum_number_of_positives} each. You can adjust \"minimum_number_of_positives\" but measures may become imprecise."
                "\033[0m"
            )
            warnings.warn(warning_message)
            row.update({k: float("nan") for k in [
                "trace_cov_pos", "trace_cov_pos_norm_global",
                "ap_mean", "ap_std"]})
            row.update({"ap_n_used": 0, "knn_k": 25,
                        "pos_knn_agree_mean": float("nan"),
                        "pos_knn_agree_std": float("nan"),
                        "knn_n_ref": 0, "knn_n_pos_queries": 0})
            rows.append(row)
            continue

        Z_pos = X[yb]

        comp = deepof.utils.compute_compactness(Z_pos, trace_all=trace_all)
        row["trace_cov_pos"] = comp["trace_cov_pos"]
        row["trace_cov_pos_norm_global"] = comp["trace_cov_pos_norm_global"]
        
        sep = deepof.utils.compute_separability_logreg(X, y[beh], seed=random_state)
        row["ap_mean"] = sep["ap_mean"]
        row["ap_std"] = sep["ap_std"]
        row["ap_n_used"] = sep["n_used"]
        if normalize: 
            row["ap_mean"] = float(np.clip((row["ap_mean"] - pos_rate) / (1.0 - pos_rate), 0.0, 1.0))
            row["ap_std"] = float(row["ap_std"] / (1.0 - pos_rate)) if np.isfinite(row["ap_std"]) else float("nan")

        knn = deepof.utils.compute_knn_agreement(X, y[beh], seed=random_state)
        row["knn_k"] = knn["k"]
        row["pos_knn_agree_mean"] = knn["pos_knn_agree_mean"]
        row["pos_knn_agree_std"] = knn["pos_knn_agree_std"]
        row["knn_n_ref"] = knn["n_ref"]
        row["knn_n_pos_queries"] = knn["n_pos_queries"]
        if normalize:
            row["pos_knn_agree_mean"] = float(np.clip((row["pos_knn_agree_mean"] - pos_rate) / (1.0 - pos_rate), 0.0, 1.0))
            row["pos_knn_agree_std"] = float(row["pos_knn_agree_std"] / (1.0 - pos_rate)) if np.isfinite(row["pos_knn_agree_std"]) else float("nan")

        rows.append(row)

    return pd.DataFrame(rows)



def _get_polygon_coords(data, animal_id=""):
    """Generate polygons to animate for the indicated animal in the provided dataframe."""
    if animal_id:
        animal_id += "_"

    elif animal_id is None:
        animal_id = ""

    bodypart_list=list(data.columns.levels[0])
    # Remove animal ids from bodyparts to compare with different types of raw bodypart lists
    if any([bp.startswith(animal_id) for bp in bodypart_list]):
        id_start = len(animal_id)
        bodypart_list=list(set([bp[id_start:] for bp in bodypart_list]))
    bodypart_list.sort()
    if bodypart_list == DEEPOF_11_BODYPARTS:
        head_names = [f"{animal_id}Nose", f"{animal_id}Left_ear", 
                      f"{animal_id}Spine_1", f"{animal_id}Right_ear"]
        body_names = [f"{animal_id}Spine_1", f"{animal_id}Left_fhip", 
                      f"{animal_id}Left_bhip", f"{animal_id}Spine_2", 
                      f"{animal_id}Right_bhip", f"{animal_id}Right_fhip"]
        tail_names = [f"{animal_id}Spine_2", f"{animal_id}Tail_base"]
    elif bodypart_list == DEEPOF_14_BODYPARTS:
        head_names = [f"{animal_id}Nose", f"{animal_id}Left_ear", 
                      f"{animal_id}Spine_1", f"{animal_id}Right_ear"]
        body_names = [f"{animal_id}Spine_1", f"{animal_id}Left_fhip", 
                      f"{animal_id}Left_bhip", f"{animal_id}Tail_base", 
                      f"{animal_id}Right_bhip", f"{animal_id}Right_fhip"]
        tail_names = [f"{animal_id}Tail_base", f"{animal_id}Tail_1",
                      f"{animal_id}Tail_2", f"{animal_id}Tail_tip"]
    elif bodypart_list == DEEPOF_8_BODYPARTS:
        head_names = [f"{animal_id}Nose", f"{animal_id}Left_ear", 
                      f"{animal_id}Right_ear"]
        body_names = [f"{animal_id}Left_fhip", f"{animal_id}Right_fhip", 
                      f"{animal_id}Tail_base"]
        tail_names = [f"{animal_id}Tail_base", f"{animal_id}Tail_tip"]
    elif isinstance(bodypart_list,List):
        head_names = [f"{animal_id}{h}" for h in ["Nose","Left_ear","Spine_1","Right_ear"] if h in bodypart_list]
        body_names = [f"{animal_id}{h}" for h in ["Spine_1","Left_fhip","Left_bhip","Tail_base","Right_bhip","Right_fhip"] if h in bodypart_list]  
        tail_names = [f"{animal_id}{h}" for h in ["Tail_base","Tail_1","Tail_2","Tail_tip"] if h in bodypart_list] 
    else:
        raise ValueError(f"Invalid configuration: {list(data.columns.levels[0]).sort()}")  # pragma: no cover

    # Helper function to safely extract body parts
    def extract_parts(names):
        parts = []
        for name in names:
            try:
                parts.append(data.xs(name, axis=1).values)
            except KeyError:
                continue
        return np.concatenate(parts, axis=1) if parts else np.empty((data.shape[0], 0))
    
    # Extract all segments
    head = extract_parts(head_names)
    body = extract_parts(body_names)
    tail = extract_parts(tail_names)

    return [head, body, tail]


def _process_animation_data(
    coords: table_dict,
    cur_embeddings: table_dict,
    cur_soft_counts: table_dict,
    min_confidence: float,
    min_bout_duration: int,
    selected_cluster: np.ndarray,
    umap_random_state: int = 0,
):
    """Auxiliary function to process data for animation outputs.

        Args:
        coords (table_dict): position data to prepare for displaying.
        cur_embeddings (table_dict): embedding data to prepare for displaying
        cur_soft_counts (table_dict): soft_counts to prepare for displaying
        min_confidence (float): Minimum confidence threshold to render a cluster assignment bout.
        min_bout_duration (int): Minimum number of frames to render a cluster assignment bout.
        selected_cluster (int): cluster to filter. If provided together with cluster_assignments,
        umap_random_state (int): Random state of Umap, default 0. If None, no fixed random state is selected (different U-map representation every time)

        Returns:
        coords (table_dict): position data afetr preprocessing
        twoDim_embeddings (list(np.ndarray)): 2D UMAP representation of embeddings
        cluster_embedding (list(np.ndarray)): 2D UMAP representation of embeddings for specific cluster with sufficient confidence
        concat_embedding (np.ndarray): 2D UMAP representation of embeddings with sufficient confidence
        hard_counts (np.ndarray): 1D array of active cluster number for each frame

    """
    
    cluster_embedding, concat_embedding = None, None

    # Filter assignments and embeddings
    cluster_confidence = cur_soft_counts.max(axis=1)
    hard_counts = cur_soft_counts.argmax(axis=1)
    confidence_indices = np.ones(hard_counts.shape[0], dtype=bool)

    # Compute bout lengths, and filter out bouts shorter than min_bout_duration
    full_confidence_indices = deepof.utils.filter_short_bouts(
        hard_counts,
        cluster_confidence,
        confidence_indices,
        min_confidence,
        min_bout_duration,
    )
    confidence_indices = full_confidence_indices.copy()

    # Reduce full embeddings to 2D UMAP (fit on strided frames for long single-video trajectories)
    fit_stride = max(1, cur_embeddings.shape[0] // 300)
    twoDim_embeddings = deepof.post_hoc.compute_UMAP(
        cur_embeddings,
        hard_counts,
        umap_random_state,
        fit_stride=fit_stride,
        min_dist=0.5 if fit_stride > 1 else 0.99,
    )
    #twoDim_embeddings = reducers[1].fit_transform(reducers[0].fit_transform(cur_embeddings))


    # Ensure that shapes are matching
    assert (
        twoDim_embeddings.shape[0] == coords.shape[0]
    ), "there should be one embedding per row in data"
    assert (
        len(cur_soft_counts) == coords.shape[0]
    ), "there should be one cluster assignment per row in data"

    concat_embedding = twoDim_embeddings

    # Only keep information for specific cluster if specific cluster is chosen
    if selected_cluster is not None:

        assert selected_cluster in set(
            hard_counts
        ), "The cluster you selected did not occur in the data range given!"

        cluster_embedding = twoDim_embeddings[hard_counts == selected_cluster]
        confidence_indices = confidence_indices[
            hard_counts == selected_cluster
        ]

        coords = coords.loc[hard_counts == selected_cluster, :]
        coords = coords.loc[confidence_indices, :]
        cluster_embedding = cluster_embedding[confidence_indices]
        concat_embedding = concat_embedding[full_confidence_indices]
        hard_counts = hard_counts[full_confidence_indices]

        assert coords.shape[0]>0, (
            "In the given range the selected cluster did occur, but was only predicted with low confidence or in very short sections!\n"
            "Either increase bin_size, increase min_confidence or lower min_bout_duration!"
        )

    else:
        cluster_embedding = twoDim_embeddings

    return (
        coords,
        [twoDim_embeddings],
        [cluster_embedding],
        concat_embedding,
        hard_counts,
    )



def create_bin_pairs(L_array: int, N_time_bins: int):
    """
    Creates a List of bin_index and bin_size pairs when splitting a list in N_time_bins

    Args:
        L_array (int): Length of the array to index.
        N_time_bins (int): number of time bins to create.

    Returns:
        bin_pairs (list(tuple)): A 2D list containing start and end positions of each bin.
    """

    if L_array < N_time_bins:
        L_array = N_time_bins
        print(
            "Number of bins needs to be smaller or equal array length! Set L_array=N_time_bins!"
        )

    # Calculate the base bin size and the number of bins that need an extra element
    base_bin_size = L_array // N_time_bins
    extra_elements = L_array % N_time_bins

    bin_pairs = []
    current_index = 0

    for i in range(N_time_bins):
        # Determine the size of the current bin
        if i < extra_elements:
            bin_size = base_bin_size + 1
        else:
            bin_size = base_bin_size

        # Add the pair (bin_size, bin_index) to the result
        bin_pairs.append([current_index, current_index + bin_size - 1])

        # Update the current_index for the next iteration
        current_index += bin_size

    return bin_pairs


def build_valid_multibins(
    coordinates,
    N_time_bins,
    L_shortest,
    custom_time_bins=None,
    hide_time_bins=None,
    min_bins_required=4,
    start_marker=None,
    bin_size: Union[int, str] = None,
    bin_step: Union[int, str] = None,
):
    """
    Validates/creates a multi-bin definition.

    If custom_time_bins is provided, it is validated and returned.
    If custom_time_bins is None:
      - if bin_size is provided: create fixed-size or sliding windows (if bin_step < bin_size)
      - else: create N_time_bins equal(-ish) partitions across L_shortest

    Notes:
      * bin_size/bin_step follow the conventions of other time-binning functions:
        - int inputs are interpreted as seconds
        - str inputs are interpreted as time strings 'HH:MM:SS(.ssss)'
      * Returned bins are always frame indices [start_frame, end_frame] relative to the selected
        start_marker (i.e., start at 0 in the post-marker time domain).
    """

    def _to_frames(x):
        """Convert seconds/time-string to frames. Integers are interpreted as seconds."""
        if x is None:
            return None
        if isinstance(x, str):
            seconds = deepof.utils.time_to_seconds(x)
            if seconds is None:
                raise ValueError(
                    'Invalid time string format! Use "HH:MM:SS" or "HH:MM:SS.SSS..."'
                )  # pragma: no cover
            return int(np.round(seconds * coordinates._frame_rate))
        if isinstance(x, int):
            return int(np.round(x * coordinates._frame_rate))
        raise ValueError("bin_size/bin_step need to be int (seconds) or str (time)!")  # pragma: no cover

    generated_sliding = False

    # Init bin ranges if not given
    if custom_time_bins is None:

        if bin_size is not None:
            bs = _to_frames(bin_size)
            if bs is None or bs < 1:
                raise ValueError('"bin_size" needs to be > 0!')  # pragma: no cover

            if bin_step is None:
                # fixed-size bins by default
                st = bs
            else:
                st = _to_frames(bin_step)

            if st is None or st < 1:
                raise ValueError('"bin_step" needs to be > 0!')  # pragma: no cover

            generated_sliding = st < bs

            custom_time_bins = []
            current_index = 0
            while current_index < L_shortest:
                end_index = current_index + bs - 1
                if end_index >= L_shortest:
                    end_index = L_shortest - 1  # include final partial bin to cover full range
                custom_time_bins.append([current_index, end_index])
                if end_index == L_shortest - 1:
                    break
                current_index += st


        else:
            custom_time_bins = create_bin_pairs(L_shortest, N_time_bins)

    # Init hidden bins if not given
    if hide_time_bins is None:
        hide_time_bins = np.array([False] * len(custom_time_bins))
    elif not len(hide_time_bins) == len(custom_time_bins):
        raise ValueError(
            'The variables "hide_time_bins" and "custom_time_bins" need to have the same length!'
        )  # pragma: no cover
    else:
        hide_time_bins = np.array(hide_time_bins)

    # Check custom_time_bin validity
    if len(custom_time_bins) >= min_bins_required and all(
        isinstance(sublist, list) and len(sublist) == 2 for sublist in custom_time_bins
    ):  # List has shape Nx2

        # Convert time string elements to integers
        custom_time_bins = [
            [
                int(
                    np.round(
                        deepof.utils.time_to_seconds(sublist[k]) * coordinates._frame_rate
                    )
                )
                if type(sublist[k]) == str
                else sublist[k]
                for k in range(len(sublist))
            ]
            for sublist in custom_time_bins
        ]

        # Further checks
        if not all(
            all(isinstance(x, int) and x >= 0 for x in sublist)
            for sublist in custom_time_bins
        ) or not all(
            sublist[0] <= sublist[1] for sublist in custom_time_bins
        ):
            raise ValueError(
                'Each element of "custom_time_bins" needs to contain either two integers > 0 and int2 > int1\n'
                "or the corresponding time strings given as HH:MM:SS.SS... with t_str2 > t_str1!"
            )  # pragma: no cover
        elif np.max(custom_time_bins) >= L_shortest:
            prefix = (
                f"Based on your start marker {start_marker}, "
                if start_marker is not None
                else ""
            )
            raise ValueError(
                f"{prefix}'custom_time_bins' contains at least one element that exceeds the length of your shortest data set!"
            )  # pragma: no cover

        # Warn in case of overlapping elements
        # NOTE: Sliding windows overlap by design, so don't warn when bins were auto-generated from bin_size/bin_step.
        elif not generated_sliding and not (
            list(itertools.chain(*custom_time_bins))
            == sorted(list(itertools.chain(*custom_time_bins)))
        ):
            warning_message = (
                "\033[38;5;208m\n"
                'Warning! Your "custom_time_bins" list contains overlapping elements!\n'
                f"Ignore this warning if providing overlapping or repeating bins was your intention.\n"
                "\033[0m"
            )
            warnings.warn(warning_message)
    else:
        raise ValueError(
            f'At least {min_bins_required} bins are required! If "custom_time_bins" is used, it needs to be a list of at least {min_bins_required} elments with each element being a list!'
        )  # pragma: no cover

    return custom_time_bins, hide_time_bins


def postprocess_df_bins(df: pd.DataFrame, bin_lengths, hide_time_bins):

    #Remove missing values (less than 20% of values remaining per group) 
    min_frac = 0.05 #20
    num_bins = len(bin_lengths)
    condition_values = sorted(df["exp_condition"].astype(str).unique().tolist())
    behavior_to_plot = df.columns[2]

    # Add bin length column
    time_bin_idx = df.columns.get_loc('time_bin')
    df.insert(time_bin_idx + 1, 'bin_length', np.array(bin_lengths)[df['time_bin'].astype(int)])
    
    # Create table denoting the nan percentage for each group and bin
    coverage = df.pivot_table(
        index="time_bin", columns="exp_condition", values=behavior_to_plot,
        aggfunc=lambda s: s.notna().mean()
    ).reindex(index=range(num_bins), columns=list(condition_values)).fillna(0.0)

    enough_data_per_bin = coverage.ge(min_frac).all(axis=1).to_numpy()
    hide_time_bins = hide_time_bins | ~enough_data_per_bin # hide additonal bins if groups in these bins only have little data
    if not all(enough_data_per_bin):
        warning_message = (
            "\033[38;5;208m\n"
            f'Warning! The time bins {np.where(~enough_data_per_bin)[0]+1}\n'
            f"are empty in more than {100-min_frac*100}% of your tables and hence were excluded!\n"
            "\033[0m"
        )
        print(warning_message)    

    if np.sum(df[behavior_to_plot])<0.000001:
        "None of the selected behavior was measured within the given time bins and ROI!"
        warning_message = (
            "\033[38;5;208m"
            f'Warning! No the selected behavior {behavior_to_plot} did not occur!'
            "\033[0m"
        )
        print(warning_message)  

    return df, hide_time_bins



def cohend(array_a: np.array, array_b: np.array):
    """
    calculate Cohen's d effect size. Does not assume equal population standard deviations, and can still be used for unequal sample sizes

    Args:
        array_a (np.array): First array of values to compare.
        array_b (np.array): Second array of values to compare.

    Returns:
        Cohens d (int):

    Cohen's d can be used to calculate the standardized difference between two categories, e.g. difference between means
    The value of Cohen's d varies from 0 to infinity. Sign indicates directionality?
    show both hypothesis test (likelihood of observing the data given an assumption (null hypothesis) w p-value) and effect size (quantify the size of the effect assuming that the effect is present)
    Cohen's d measures the difference between the mean from two Gaussian-distributed variables.
    It is a standard score that summarizes the difference in terms of the number of standard deviations.
    Because the score is standardized, there is a table for the interpretation of the result, summarized as:

        Small Effect Size: d=0.20
        Medium Effect Size: d=0.50
        Large Effect Size: d=0.80.
    """
    if not hasattr(cohend, '_warning_issued'):
        cohend._warning_issued = False

    if len(array_a)<2 or len(array_b) < 2:
        warnings.warn(
            '\033[33mInfo! At least one of the selected groups has only one element!\n Setting cohens D to 0!\033[0m'
            ) 
        return 0

    # Calculate the size of samples
    n1, n2 = len(array_a), len(array_b)
    # Calculate the means of the samples
    u1, u2 = np.mean(array_a), np.mean(array_b)

    # Calculate the pooled standard deviation, unbiased estimate of the variance (with ddof=1), and it adjusts for the degrees of freedom in the calculation.
    s = np.sqrt(
        ((n1 - 1) * np.var(array_a, ddof=1) + (n2 - 1) * np.var(array_b, ddof=1))
        / (n1 + n2 - 2)
    )
    # Check if the pooled standard deviation is 0
    if s < 1e-10:
        # Handle the case when the standard deviation is 0 by setting effect size to 0
        if not cohend._warning_issued:
            print("Standard deviation is close to 0 (std < 1e-10). Setting Cohen's d to 0.")
            cohend._warning_issued = True
        return 0
    else:
        # Calculate the effect size (Cohen's d)
        return (u1 - u2) / s


def cohend_effect_size(d: float):  # pragma: no cover
    """
    categorizes Cohen's d effect size.

    Args:
        d (float): Cohens d

    Returns:
        int: Categorized effect size 
    """

    if abs(d) >= 0.8:
        return 3  # Large effect
    elif abs(d) >= 0.5:
        return 2  # Medium effect
    elif abs(d) < 0.5:
        return 1  # Small effect
    else:
        return 0

class _BinningResult(NamedTuple):
    """A structured result from a binning strategy."""
    bin_info: Any
    start_too_late: dict[str, bool]
    end_too_late: dict[str, bool]
    pre_start_warnings: dict[str, str]
    bin_size_frames: Optional[int] = None


def _get_bins_from_precomputed(
    precomputed_bins: np.ndarray, start_frames: dict[str, int], table_lengths: dict[str, int]
) -> _BinningResult:
    """Strategy for when precomputed bins are provided."""
    bin_info = {}
    end_too_late = {key: False for key in table_lengths}
    start_too_late = {key: False for key in table_lengths}

    for key, length in table_lengths.items():
        arr = np.full(length, False, dtype=bool)
        effective_len = min(length-start_frames[key], len(precomputed_bins))
        
        if effective_len <= 0:
            effective_len=0
            start_too_late[key] = True

        arr[:effective_len] = precomputed_bins[:effective_len]
        bin_info[key] = np.where(arr)[0]+start_frames[key]

        if len(precomputed_bins) > length:
            end_too_late[key] = True

    return _BinningResult(bin_info, start_too_late, end_too_late, {}, len(precomputed_bins))


def _get_bins_from_frames(
    bin_size: int, bin_index: int, start_frames: dict[str, int], table_lengths: dict[str, int], frame_rate: float
) -> _BinningResult:
    """Strategy for when bin size/index are given as integers."""
    bin_size_frames = bin_size
    if bin_size_frames <= 0:
        raise ValueError("bin_size must result in a frame count greater than 0.")  # pragma: no cover

    bin_info = {}
    start_too_late = {key: False for key in table_lengths}
    end_too_late = {key: False for key in table_lengths}

    for key, length in table_lengths.items():
        start_frame = bin_index
        end_frame = start_frame + bin_size_frames

        if start_frame >= length:
            start_too_late[key] = True
        if end_frame > length:
            end_too_late[key] = True

        bin_start = min(length, start_frame+start_frames[key])
        bin_end = min(length, end_frame+start_frames[key])
        bin_info[key] = np.arange(bin_start, bin_end)

    return _BinningResult(bin_info, start_too_late, end_too_late, {}, bin_size_frames)


def _get_bins_from_integers(
    bin_size: int, bin_index: int, start_frames: dict[str, int], table_lengths: dict[str, int], frame_rate: float
) -> _BinningResult:
    """Strategy for when bin size/index are given as integers."""
    bin_size_frames = int(round(bin_size * frame_rate))
    if bin_size_frames <= 0:
        raise ValueError("bin_size must result in a frame count greater than 0.")  # pragma: no cover

    bin_info = {}
    start_too_late = {key: False for key in table_lengths}
    end_too_late = {key: False for key in table_lengths}

    for key, length in table_lengths.items():
        start_frame = bin_size_frames * bin_index
        end_frame = start_frame + bin_size_frames

        if start_frame >= length:
            start_too_late[key] = True
        if end_frame > length:
            end_too_late[key] = True

        bin_start = min(length, start_frame+start_frames[key])
        bin_end = min(length, end_frame+start_frames[key])
        bin_info[key] = np.arange(bin_start, bin_end)

    return _BinningResult(bin_info, start_too_late, end_too_late, {}, bin_size_frames)


def _get_bins_from_strings(
    bin_size_str: str, bin_index_str: str, start_frames: dict[str, int], table_lengths: dict[str, int],
    frame_rate: float
) -> _BinningResult:
    """Strategy for when bin size/index are given as time strings."""
    bin_size_frames = int(round(deepof.utils.time_to_seconds(bin_size_str) * frame_rate))
    if bin_size_frames <= 0:
        raise ValueError("bin_size string must represent a duration > 0.")  # pragma: no cover

    bin_info = {}
    start_too_late = {key: False for key in table_lengths}
    end_too_late = {key: False for key in table_lengths}
    pre_start_warnings = {}

    bin_index_sec = deepof.utils.time_to_seconds(bin_index_str)

    for key, length in table_lengths.items():
        bin_start_raw = int(round((bin_index_sec) * frame_rate))

        if bin_start_raw >= length:
            start_too_late[key] = True
        
        bin_start = np.clip(bin_start_raw+start_frames[key], 0, length)
        bin_end = np.clip(bin_start + bin_size_frames, 0, length)
        
        if bin_start + bin_size_frames > length:
            end_too_late[key] = True

        bin_info[key] = np.arange(bin_start, bin_end)

    return _BinningResult(bin_info, start_too_late, end_too_late, pre_start_warnings, bin_size_frames)


def _get_full_range_bins(start_frames: dict[str, int], table_lengths: dict[str, int]) -> _BinningResult:
    """Strategy to use the full time range for each experiment."""
    bin_info = {}
    for key in start_frames.keys():
        bin_info[key] = np.arange(start_frames[key], table_lengths[key])
    
    return _BinningResult(bin_info, {}, {}, {})


def _downsample_bins(
    bin_info: Any, samples_max: int, down_sample: bool, warned: Optional[set] = None,
    frame_weights: Optional[dict] = None,
) -> Any:
    """Downsamples bin indices if they exceed the maximum allowed samples.

    Args:
        bin_info: Dictionary mapping experiment IDs to arrays of frame indices.
        samples_max: Maximum number of samples allowed per experiment.
        down_sample: If True, use uniform downsampling. If False, cut at samples_max.
        warned (set, optional): Mutable set tracking which warnings have already
            been issued. If None, warnings are always shown. If provided, each
            warning is shown at most once and its key is added to the set.
            Tracked key: "downsampled".
        frame_weights (dict, optional): Filled with the number of original frames that each kept frame stands for,
            per experiment (1 without downsampling). Frame counts need this factor to be converted to time.
    """
    downsampled_info = {}
    downsampled_at_all = False
    
    for key, indices in bin_info.items():
        full_length = len(indices)
        if full_length > samples_max:
            downsampled_at_all = True
            if down_sample:
                selected_indices = np.linspace(0, full_length - 1, samples_max, dtype=int)
            else:
                selected_indices = np.arange(samples_max)
            downsampled_info[key] = indices[selected_indices]
        else:
            downsampled_info[key] = indices
        if frame_weights is not None:
            thinned = down_sample and full_length > samples_max
            frame_weights[key] = full_length / samples_max if thinned else 1.0

    if downsampled_at_all and (warned is None or "downsampled" not in warned):
        print(
            "\033[33m\n"
            f"Info! Selected range exceeds {samples_max} samples and has been "
            f"{'downsampled' if down_sample else 'cut'} by a factor of approx. {int((full_length-1)/samples_max)}\n"
            "To avoid this, increase 'samples_max'. This will also result in increased computation time"
            "\033[0m"
        )
        if warned is not None:
            warned.add("downsampled")

    return downsampled_info


def _align_bin_lengths(
    result: Any,
):
    """Makes sure that all bins have the same length"""
    min_len = min(len(arr) for arr in result.bin_info.values())
    for key in result.bin_info:
        result.bin_info[key] = result.bin_info[key][:min_len] 
    
    return result

    

def _validate_and_warn(
    result: Any,
    table_lengths: dict[str, int],
    frame_rate: float,
    bin_size_orig: Union[int, str],
    warned: Optional[set] = None,
):
    """Handles all final validation checks and user warnings.

    Args:
        result: A _BinningResult containing bin info and boundary-check flags.
        table_lengths: Dictionary mapping experiment IDs to their frame counts.
        frame_rate: Frame rate of the recordings.
        bin_size_orig: Original bin_size as provided by the user (for error messages).
        warned (set, optional): Mutable set tracking which warnings have already
            been issued. If None, warnings are always shown. If provided, each
            warning is shown at most once and its key is added to the set.
            Tracked keys: "pre_start", "truncated_bin".
    """
    if result.pre_start_warnings and (warned is None or "pre_start" not in warned):
        warn_str = ", ".join(f"{k}: {v}" for k, v in result.pre_start_warnings.items())
        warnings.warn(
            "\033[38;5;208m\n"
            "Chosen time range starts before the data time axis begins in at least "
            f"one experiment. Truncated bin lengths are: {warn_str}"
            "\033[0m"
        )
        if warned is not None:
            warned.add("pre_start")

    for key, is_late in result.start_too_late.items():
        if is_late:
            max_time = deepof.utils.seconds_to_time(table_lengths[key] / frame_rate, False)
            max_index = int(np.ceil(table_lengths[key] / result.bin_size_frames)) - 1
            raise ValueError(
                f"[Error in {key}]: bin_index is out of range. "
                f"It must be less than {max_time} or index < {max_index} for a "
                f"bin_size of {bin_size_orig}."
            )  # pragma: no cover

    warned_once = False
    for key, is_truncated in result.end_too_late.items():
        if is_truncated and not warned_once:
            if warned is None or "truncated_bin" not in warned:
                truncated_len = deepof.utils.seconds_to_time(len(result.bin_info[key]) / frame_rate, False)
                message = (
                    "\033[38;5;208m\n"
                    f"[For {key} and possibly others]: Chosen time range exceeds signal length. "
                    f"Bin size was truncated to {truncated_len}."
                    "\033[0m"
                )
                # Add helpful suggestion only if applicable
                if result.bin_size_frames and table_lengths[key] > result.bin_size_frames:
                    max_start_time = deepof.utils.seconds_to_time((table_lengths[key] - result.bin_size_frames) / frame_rate, False)
                    max_index = int(np.ceil(table_lengths[key] / result.bin_size_frames)) - 2
                    message += (
                        "\033[38;5;208m\n"
                        f"\nFor full bins, choose start time <= {max_start_time} or "
                        f"index <= {max_index} for a bin_size of {bin_size_orig}."
                        "\033[0m"
                    )
                warnings.warn(message)
                if warned is not None:
                    warned.add("truncated_bin")
            warned_once = True


def _preprocess_time_bins(
    coordinates: coordinates,
    bin_size: Optional[Union[int, str]] = None,
    bin_index: Optional[Union[int, str]] = None,
    precomputed_bins: Optional[np.ndarray] = None,
    tab_dict_for_binning: Optional[table_dict] = None,
    experiment_id: Optional[str] = None,
    start_marker: Optional[str] = None,
    samples_max: int = 20000,
    down_sample: bool = True,
    given_in_frames=False,
    warned: Optional[set] = None,
    start_times: dict = None,
    table_lengths: dict = None,
    align_lengths: bool = True,
    frame_weights: Optional[dict] = None,
):
    """
    Preprocesses various time-bin formats into a consistent dictionary of indices.

    This function determines the correct indices to use for time-based analysis
    based on one of several possible user inputs (e.g., precomputed arrays,
    integer-based bins, or time-string based bins).

    Args:
        coordinates: deepOF project object containing data and metadata.
        bin_size: Bin size for time filtering. Can be an integer (seconds) or a
                  time string ('HH:MM:SS.sss').
        bin_index: Start of the bin. Can be an integer index or a time string
                   ('HH:MM:SS.sss') for the absolute start time.
        precomputed_bins: A pre-calculated boolean or index array. If provided,
                          `bin_size` and `bin_index` are ignored.
        tab_dict_for_binning: Optional table dictionary to use as a reference for
                              video lengths. Defaults to `coordinates`.
        experiment_id: If specified, processing is limited to this single experiment.
        start_marker: If specified, starting point of bins is chosen relativ to start_marker.
        samples_max: Maximum number of samples to return per experiment. Data is
                     downsampled or cut if the selection is larger.
        down_sample: If True, use uniform downsampling. If False, cut the data
                     at `samples_max`.
        given_in_frames: bin_index and size are directly given in frames with no
                         conversions being necessary.
        warned (set, optional): Mutable set tracking which warnings have already
            been issued. If None, warnings are always shown. If provided, each
            warning is shown at most once and its key is added to the set.
            Tracked keys: "precomputed_ignores_args", "invalid_format_default",
            and all keys from _validate_and_warn and _downsample_bins
            ("pre_start", "truncated_bin", "downsampled").
        frame_weights: Optional dictionary, filled with the number of original frames per kept frame of each experiment
                       (see _downsample_bins).
        align_lengths: If True (default), all experiments are cut to the length of the shortest one, so that each
                       experiment has the same weight. If False, every experiment keeps its full selected range.

    Returns:
        A dictionary mapping each experiment ID to a numpy array of frame indices.

    Raises:
        ValueError: If inputs are invalid or logically inconsistent (e.g.,
                    bin_size=0, or bin_index is out of bounds).
    """
    # --- 1. Initial Setup and Data Preparation ---
    if precomputed_bins is not None and (bin_size is not None or bin_index is not None):
        if warned is None or "precomputed_ignores_args" not in warned:
            warnings.warn(
                "\033[38;5;208m\n"
                "precomputed_bins is provided. Ignoring bin_size and bin_index."
                "\033[0m"
            )
            if warned is not None:
                warned.add("precomputed_ignores_args")

    if start_times is None:
        start_times = coordinates.get_start_times(start_marker=start_marker)
    start_frames = {key: np.round(deepof.utils.time_to_seconds(time)*coordinates._frame_rate).astype(int) for key, time in start_times.items()}
    if table_lengths is None:
        table_lengths = coordinates.get_table_lengths(tab_dict_for_binning=tab_dict_for_binning)
    start_frames = {key: val for key, val in start_frames.items() if key in list(table_lengths.keys())}

    if experiment_id:
        if experiment_id not in table_lengths:
            raise KeyError(f"Experiment ID '{experiment_id}' not found.")
        start_frames = {experiment_id: start_frames[experiment_id]}
        table_lengths = {experiment_id: table_lengths[experiment_id]}

    # --- 2. Strategy Selection and Execution ---
    TIME_STR_PATTERN = r"^\d{1,6}:\d{1,6}:\d{1,6}(?:\.\d{1,12})?$"
    result = None

    if precomputed_bins is not None:
        result = _get_bins_from_precomputed(precomputed_bins, start_frames, table_lengths)
    
    elif isinstance(bin_size, int) and isinstance(bin_index, int) and given_in_frames:
        result = _get_bins_from_frames(
            bin_size, bin_index, start_frames, table_lengths, coordinates._frame_rate
        )

    elif isinstance(bin_size, int) and isinstance(bin_index, int):
        result = _get_bins_from_integers(
            bin_size, bin_index, start_frames, table_lengths, coordinates._frame_rate
        )

    elif (isinstance(bin_size, str) and re.match(TIME_STR_PATTERN, bin_size) and
          isinstance(bin_index, str) and re.match(TIME_STR_PATTERN, bin_index)):
        result = _get_bins_from_strings(
            bin_size, bin_index, start_frames, table_lengths, coordinates._frame_rate
        )

    elif bin_size is None and bin_index is None:
        result = _get_full_range_bins(start_frames, table_lengths)

    else:
        if warned is None or "invalid_format_default" not in warned:
            warnings.warn(
                "\033[38;5;208m\n"
                "Invalid or mismatched bin_size/bin_index format. "
                "Expected two integers, or two 'HH:MM:SS' strings. "
                "Defaulting to a 60-second bin starting at 0.\033[0m"
            )
            if warned is not None:
                warned.add("invalid_format_default")
        # Recurse with default values for simplicity.
        return _preprocess_time_bins(
            coordinates=coordinates, bin_size=60, bin_index=0,
            tab_dict_for_binning=tab_dict_for_binning, experiment_id=experiment_id,
            samples_max=samples_max, down_sample=down_sample,
            warned=warned, align_lengths=align_lengths, frame_weights=frame_weights,
        )
    
    # --- 3. Post-processing (a): ensuring bin length alignment ---
    if align_lengths:
        result = _align_bin_lengths(result)

    # --- 4. Post-processing (b): Validation and Downsampling ---
    _validate_and_warn(result, table_lengths, coordinates._frame_rate, bin_size, warned)

    if samples_max is not None:
        final_bins = _downsample_bins(result.bin_info, samples_max, down_sample, warned, frame_weights)
    else:
        final_bins = result.bin_info
        if frame_weights is not None:
            frame_weights.update({key: 1.0 for key in final_bins})

    return final_bins


def _apply_rois_to_bin_info(
    coordinates: coordinates,
    roi_numbers: List[int],
    bin_info_time: dict = None,
    in_roi_criterion: str = "Center",
    invert_roi: bool = False,
):
    """Retrieve annotated behaviors that occured within a given roi.

    Args:
        coordinates (coordinates): coordinates object for the current project. Used to get video paths.
        roi_number (int): number of the roi 
        bin_info_time (dict): A dictionary containing start and end positions or indices for plotting 
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse   
    """

    animal_ids=coordinates._animal_ids
    if animal_ids is None:
        animal_ids=[""]
    if roi_numbers is not None and not isinstance(roi_numbers, List):
        roi_numbers=[roi_numbers]

    # if no time bin info object was given, create one
    if bin_info_time is None:
        bin_info_time={}
        for key in coordinates._tables.keys():
            bin_info_time[key] = np.array(range(0,len(coordinates._tables[key])), dtype=int)

    #unify bin info format
    for key in bin_info_time.keys():
        if len(bin_info_time[key])==2 and bin_info_time[key][0]+1 < bin_info_time[key][1]:
            bin_info_time[key] = np.array(range(bin_info_time[key][0],bin_info_time[key][1]+1), dtype=int)

    bin_info = {}
    for key in bin_info_time.keys():
        bin_info[key] = {}
        bin_info[key]["time"]=bin_info_time[key]
        if roi_numbers is not None:
            roi_polygons=[]
            for roi_number in roi_numbers:
                roi_polygons.append(coordinates._roi_dicts[key][roi_number])
            
            for aid in animal_ids:

                tab = get_dt(coordinates._tables,key)
                mouse_in_roi = deepof.utils.mouse_in_roi(tab, aid, in_roi_criterion, roi_polygons, invert_roi, coordinates._run_numba)

                # only keep boolean indices that were within the time bins for this mouse
                bin_info[key][aid]=mouse_in_roi[bin_info_time[key]]
            
    return bin_info
    

def calculate_FSTTC(preceding_behavior: pd.Series, proximate_behavior: pd.Series, frame_rate: float, delta_T: float=2.0):
    """Calculates the association measure FSTTC between two behaviors given as boolean series"""
    
    # calculate delta T in frames
    delta_T_frames=int(frame_rate*delta_T)
    
    # Get total length of interval in which behaviors can occur
    L = len(preceding_behavior)+1
    # Inits
    preceding_onsets=np.zeros(L)
    proximate_onsets=np.zeros(L)
    preceding_active=np.concatenate(( [0], copy.copy(preceding_behavior.astype(int)), [0] ))
    proximate_active=np.concatenate(( [0], copy.copy(proximate_behavior.astype(int)), [0] )) 

    # Calculate positions of both behavior onsets
    preceding_onsets=np.diff(preceding_active)
    proximate_onsets=np.diff(proximate_active)
    pre_offset_pos = np.where(preceding_onsets == -1)[0]   
    prox_offset_pos = np.where(proximate_onsets == -1)[0]
    prox_onset_pos = np.where(proximate_onsets == 1)[0]


    # Calculate relevant interval of frames close to any behavior starts 
    for pre_stop in pre_offset_pos:
        preceding_active[pre_stop:np.min([pre_stop+delta_T_frames,L])]=1
    for prox_stop in prox_offset_pos:
        proximate_active[prox_stop:np.min([prox_stop+delta_T_frames,L])]=1

    t_A = np.sum(preceding_active)/L #proportion of frames following preceding behavior onset of all frames
    t_B = np.sum(proximate_active)/L #proportion of frames following proximate behavior onset of all frames
    
    if t_A==0 or t_B==0:
        return 0
    else:
        # Calculate FSTTC
        if len(prox_onset_pos) > 0:
            p = np.sum(preceding_active[prox_onset_pos])/len(prox_onset_pos) #proportion of proximate behavior onsets that fall within preceding behavior onset interval
            fsttc = 0.5*((p-t_B)/(1-p*t_B)+(p-t_A)/(1-p*t_A))
        else:
            fsttc = 0
    return fsttc


#@nb.njit(error_model='python')
def calculate_simple_association(
    preceding_behavior: np.ndarray,
    proximate_behavior: np.ndarray,
    frame_rate: float,
    min_T: float = 10.0,
):
    """Calculates Yule's coefficient Q between two behaviors given as boolean arrays"""

    # Early exit in case one of the behaviors is too rare to be meaningful. Returns 0 for no association
    min_T_frames = int(frame_rate * min_T)
    if np.sum(preceding_behavior) < min_T_frames or np.sum(proximate_behavior) < min_T_frames:
        return 0.0
    
    #chi2, p, dof, expected = chi2_contingency(cont_table)
    a = np.sum(preceding_behavior & proximate_behavior) # Both behaviors present
    b = np.sum(preceding_behavior & ~proximate_behavior)  # A present, B absent
    c = np.sum(~preceding_behavior & proximate_behavior)  # A absent, B present
    d = np.sum(~preceding_behavior & ~proximate_behavior)  # Both absent

    # For identical only True or only False arrays
    if ((a * d) + (b * c)) == 0 and (a>0 or d > 0) and (b==0 and c == 0):
        Q = 1
    # For inverse arrays
    elif ((a * d) + (b * c)) == 0 and (b>0 or c > 0) and (a==0 and d == 0):
        Q = -1 
    # Other badly defined cases 
    elif ((a * d) + (b * c)) == 0:
        Q = 0 
    else:
        Q = ((a * d) - (b * c)) / ((a * d) + (b * c))

    return Q


def contiguous_segments(mask: np.ndarray):
    # yields slices for contiguous True blocks
    if mask.ndim != 1:
        mask = np.asarray(mask).ravel()
    if not mask.any():
        return []
    edges = np.where(np.diff(np.r_[False, mask, False]))[0].reshape(-1, 2)
    return [slice(s, e) for s, e in edges]


def scale_units(coordinates, key, data, unit: str, target_distance: str = None, target_time: str = None):
    """
    Scale `data` from `unit` to requested target units and return (scaled, new_unit).
    `unit` can be "<u>" or "<u_num>/<u_den>", where each u is in TimeUnit or DistanceUnit.
    """
    if unit is None or unit.strip().strip("[]").lower() in {"a.u.", "au", "arbitrary", "unitless"}:
        return data, unit

    fps = float(coordinates._frame_rate)
    mm_to_px = coordinates._scales[key][2] / coordinates._scales[key][3]  # px per mm (per exp_id)

    def sec_per(u: str) -> float:
        tu = TimeUnit.parse(u)
        return (1.0 / fps) if tu.name == "frames" or tu.name == "fr" else float(tu.value)

    def dist_factor(u_from: str, u_to: str) -> float:
        return DistanceUnit.parse(u_to).factor(mm_to_px) / DistanceUnit.parse(u_from).factor(mm_to_px)

    def time_factor(u_from: str, u_to: str) -> float:
        return sec_per(u_from) / sec_per(u_to)

    def convert_component(u: str, invert: bool):
        # distance?
        try:
            DistanceUnit.parse(u)
            u2 = u if target_distance is None else target_distance
            f = 1.0 if u2 == u else dist_factor(u, u2)
            if invert: f = 1.0 / f
            return f, u2
        except ValueError:
            pass

        # time?
        try:
            TimeUnit.parse(u)
            u2 = u if target_time is None else target_time
            f = 1.0 if u2 == u else time_factor(u, u2)
            if invert: f = 1.0 / f
            return f, u2
        except ValueError as e:
            raise ValueError(f'Invalid unit component "{u}". Must be in TimeUnit or DistanceUnit.') from e  # pragma: no cover

    # remove white space and brackets
    u = unit.strip().strip("[]")
    parts = u.split("/", 1)
    num = parts[0]
    den = parts[1] if len(parts) == 2 else None

    f_num, num_out = convert_component(num, invert=False)
    factor = f_num
    unit_out = num_out

    if den is not None:
        f_den, den_out = convert_component(den, invert=True)
        factor *= f_den
        unit_out = f"{num_out}/{den_out}"

    return data * factor, unit_out

def get_square_shape_for_gridlike_plot(N):
    """get best number of rows and columns for grid like plots"""
    assert N > 0
    assert isinstance(N, int)
    
    sqrt_n = np.sqrt(N)
    # Find divisor closest to sqrt(N)
    n_cols = min(
        (d for d in range(int(sqrt_n), 0, -1) if N % d == 0),
        key=lambda d: abs(d - sqrt_n)
    )
    n_rows = N // n_cols
    return n_rows, n_cols


######
#Functions not included in property based testing for not having a clean return
######


#not covered by testing as the only purpose of this function is to throw specific exceptions
def _check_enum_inputs(
    coordinates: coordinates,
    supervised_annotations: Optional[table_dict] = None,
    soft_counts: Optional[table_dict] = None,
    origin: Optional[str] = None,
    experiment_ids: Optional[Union[List[str],dict[List[str]]]] = None,
    start_markers: Optional[Union[List[str],dict[List[str]]]] = None,
    exp_condition: Optional[str] = None,
    exp_condition_order: Optional[List[str]] = None,
    condition_values: Optional[List[str]] = None,
    behaviors: Optional[List[str]] = None,
    bodyparts: Optional[List[str]] = None,
    in_roi_bodyparts: Optional[List[str]] = None,
    animal_id: Optional[str] = None,
    center: Optional[str] = None,
    visualization: Optional[str] = None,
    normative_model: Optional[str] = None,
    aggregate_experiments: Optional[str] = None,
    colour_by: Optional[str] = None,
    roi_number: Optional[List[int]] = None,
    animals_in_roi: Optional[List[str]] = None,
    roi_mode: str = "mousewise",
    distance_unit: str = None,
):  # pragma: no cover
    """
    Checks and validates enum-like input parameters for various plot functions.

    This function acts as a centralized guard to ensure that all categorical
    and list-based inputs are valid before being used in downstream logic.

    Args:
        coordinates (Coordinates): deepof Coordinates object.
        supervised_annotations (Optional[TableDict]): Info on supervised annotations.
        soft_counts (Optional[TableDict]): Info on unsupervised annotations.
        origin (Optional[str]): Name of the calling function for context-specific checks.
        experiment_ids (Optional[List[str]]): List of experiment IDs to plot.
        exp_condition (Optional[str]): Experimental condition to plot.
        exp_condition_order (Optional[List[str]]): Order for plotting conditions.
        condition_values (Optional[List[str]]): Specific condition values to plot.
        behaviors (Optional[List[str]]): List of animal behaviors to analyze.
        bodyparts (Optional[List[str]]): List of body parts to plot.
        in_roi_bodyparts (Optional[List[str]]): List of body parts to plot, excluding animal ids, including "all".
        animal_id (Optional[str]): ID of a specific animal.
        center (Optional[str]): Center point for position normalization (e.g., 'arena').
        visualization (Optional[str]): Visualization mode (e.g., 'networks', 'heatmaps').
        normative_model (Optional[str]): Cohort to use as a control group.
        aggregate_experiments (Optional[str]): Method to aggregate embeddings.
        colour_by (Optional[str]): Hue for coloring embeddings.
        roi_number (Optional[int]): ROI number to use for filtering.
        animals_in_roi (Optional[List[str]]): Animals that must be inside the ROI.
        roi_mode (str): Mode for ROI filtering ('mousewise' or 'behaviorwise').
        distance_unit (str): Unit for measuring distance
    """
    # Activate warnings for immediate user feedback
    # warnings.simplefilter("always", UserWarning)

    # =========================================================================
    # 1. NORMALIZE INPUTS
    # Ensure that parameters expecting a list are lists, even if a single string was passed.
    # =========================================================================
    def _to_list(value: Any) -> Any:
        return [value] if isinstance(value, str) or isinstance(value, int) else value

    experiment_ids = _to_list(experiment_ids)
    exp_condition_order = _to_list(exp_condition_order)
    condition_values = _to_list(condition_values)
    start_markers = _to_list(start_markers)
    behaviors = _to_list(behaviors)
    bodyparts = _to_list(bodyparts)
    in_roi_bodyparts = _to_list(in_roi_bodyparts)
    animals_in_roi = _to_list(animals_in_roi)
    roi_number = _to_list(roi_number)
    

    # =========================================================================
    # 2. GENERATE LISTS OF VALID OPTIONS
    # =========================================================================
    
    # --- Dynamically generated options from data ---
    exp_id_opts = (["average"] if origin == "plot_heatmaps" else []) + \
                   os_sorted(list(coordinates._tables.keys()))

    behavior_opts = []
    if supervised_annotations:
        first_key = list(supervised_annotations.keys())[0]
        supervised_columns = get_dt(supervised_annotations, first_key, only_metainfo=True)['columns']
        behavior_opts.extend(supervised_columns)
        behavior_opts.extend(coordinates._animal_ids)
        if coordinates.get_animal_conditions is not None:
            # With animal-level conditions, behaviors can also be given pooled over animals ("climb-arena")
            behavior_opts.extend(deepof.conditions.pooled_behavior_names(supervised_columns, coordinates._animal_ids))
    if soft_counts:
        first_key = list(soft_counts.keys())[0]
        n_clusters = get_dt(soft_counts, first_key, only_metainfo=True)['num_cols']
        behavior_opts.extend([f"Cluster_{i}" for i in range(n_clusters)])

    exp_cond_opts, cond_val_opts = [], []
    if coordinates.get_exp_conditions:
        all_conditions = [cond.columns.values for cond in coordinates.get_exp_conditions.values()]
        exp_cond_opts = np.unique(np.concatenate(all_conditions)).tolist()
        if exp_condition in exp_cond_opts:
            # Animal-level values are valid too (e.g. for exp_condition_order in animal-level plots)
            cond_val_opts = [str(v) for v in coordinates.get_condition_values(exp_condition, level="any")]
    start_marker_opts = []
    if coordinates.get_start_markers:
        all_markers = [start_marker.columns.values for start_marker in coordinates.get_start_markers.values()]
        start_marker_opts = np.unique(np.concatenate(all_markers)).tolist()

    all_bps = []
    for key, table in coordinates._tables.items():
        cols = get_dt(coordinates._tables, key, only_metainfo=True)['columns']
        all_bps.extend([c[0] for c in cols])
    bodypart_opts = [bp for bp in np.unique(all_bps) if bp not in coordinates._excluded]
    if coordinates.get_animal_conditions is not None:
        # With animal-level conditions, body parts can also be given pooled over animals ("Center")
        bodypart_opts += deepof.conditions.pooled_behavior_names(bodypart_opts, coordinates._animal_ids)
    # remove ids for in roi version (also for a single animal with an id, e.g. "B_Center")
    if any(coordinates._animal_ids):
        in_roi_bodypart_opts=[bp.partition("_")[2] for bp in bodypart_opts]
    else:
        in_roi_bodypart_opts=copy.copy(bodypart_opts)
    in_roi_bodypart_opts = in_roi_bodypart_opts + ["all"]

    animal_id_opts = coordinates._animal_ids
    
    roi_num_opts = []
    if coordinates._roi_dicts:
        first_key = list(coordinates._roi_dicts.keys())[0]
        roi_num_opts = list(coordinates._roi_dicts[first_key].keys())

    # --- Statically defined options ---
    center_opts = ["arena"]
    vis_opts = ["networks", "heatmaps"] if origin == "plot_transitions" else ["confusion_matrix", "balanced_accuracy"]
    agg_exp_opts = ["time on cluster", "mean", "median"]
    roi_mode_opts = ["mousewise", "behaviorwise"]
    color_by_opts = ["cluster", "exp_condition", "exp_id"]
    colour_by_is_behaviors=False
    if colour_by is not None and isinstance(colour_by,list):
        colour_by = _to_list(colour_by)
        color_by_opts=behavior_opts
        colour_by_is_behaviors=True

    # =========================================================================
    # 3. CONFIGURE AND RUN VALIDATION CHECKS
    # Format: (param_name, param_value, valid_options, is_list, custom_error)
    # =========================================================================
    validation_checks = [
        ("experiment_ids", experiment_ids, exp_id_opts, True, None, True, True),
        ("exp_condition", exp_condition, exp_cond_opts, False, "No experiment conditions loaded!", True, False),
        ("exp_condition_order", exp_condition_order, cond_val_opts, True, "No conditions to order; check 'exp_condition'.", False, False),
        ("condition_values", condition_values, cond_val_opts, True, "No condition values available; check 'exp_condition'.", True, False),
        ("start_markers", start_markers, start_marker_opts, True, "No start markers available; check 'start_markers'.", True, False),
        ("normative_model", normative_model, cond_val_opts, False, "No condition values available to select a normative model.", True, False),
        ("behaviors", behaviors, behavior_opts, True, "No supervised annotations or soft counts loaded!", False, False),
        ("bodyparts", bodyparts, bodypart_opts, True, None, False, False),
        ("bodyparts", in_roi_bodyparts, in_roi_bodypart_opts, True, None, False, False),
        ("animals_in_roi", animals_in_roi, animal_id_opts, True, None, True, False),
        ("animal_id", animal_id, animal_id_opts, False, None, True, False),
        ("center", center, center_opts, False, None, True, False),
        ("visualization", visualization, vis_opts, False, None, True, False),
        ("aggregate_experiments", aggregate_experiments, agg_exp_opts, False, None, True, False),
        ("colour_by", colour_by, color_by_opts, colour_by_is_behaviors, "color_by can either be \"cluster\", \"exp_condition\", \"exp_id\" or a list of behaviors!", False, False),
        ("roi_number", roi_number, roi_num_opts, True, "No ROIs were defined for this project.", False, False),
        ("roi_mode", roi_mode, roi_mode_opts, False, None, True, False),
        ("distance_unit", distance_unit, DistanceUnit._member_names_, False, None, False, False)
    ]

    for name, value, options, is_list, error_msg, only_one_of_many, can_be_dict in validation_checks:
        deepof.utils.validate_parameter(name, value, options, is_list, error_msg, only_one_of_many, can_be_dict)

    # =========================================================================
    # 4. HANDLE SPECIAL CASES AND WARNINGS
    # =========================================================================
    if roi_mode != "mousewise" and roi_number is None:
        print(
            '\033[33mInfo! The input "roi_mode" only has an effect if an ROI is '
            'selected via "roi_number"!\033[0m'
        )


def plot_arena(
    coordinates: coordinates, center: str, color: str, ax: Any, key: str, roi_number: int = None,
): # pragma: no cover
    """Plot the arena in the given canvas.

    Args:
        coordinates (coordinates): deepof Coordinates object.
        center (str): Name of the body part to which the positions will be centered. If false, the raw data is returned; if 'arena' (default), coordinates are centered in the pitch.
        color (str): color of the displayed arena.
        ax (Any): axes where to plot the arena.
        key str: key of the animal to plot with optional "all of them" (if key=="average").
        roi_number int: number of a roi, if given
    """
    if key != "average" and roi_number is None:
        arena = copy.copy(coordinates._arena_params[key])
    elif key != "average":
        arena = copy.copy(coordinates._roi_dicts[key][roi_number])

    if isinstance(coordinates._arena_params[list(coordinates._arena_params.keys())[0]], Tuple) and roi_number is None:

        if key == "average":
            arena = [
                np.mean(np.array([i[0] for i in coordinates._arena_params.values()]), axis=0),
                np.mean(np.array([i[1] for i in coordinates._arena_params.values()]), axis=0),
                np.mean(np.array([i[2] for i in coordinates._arena_params.values()]), axis=0),
            ]

        ax.add_patch(
            Ellipse(
                xy=((0, 0) if center == "arena" else arena[0]),
                width=arena[1][0] * 2,
                height=arena[1][1] * 2,
                angle=arena[2],
                edgecolor=color,
                fc="None",
                lw=3,
                ls="--",
            )
        )

    elif isinstance(coordinates._arena_params[list(coordinates._arena_params.keys())[0]], np.ndarray) or roi_number is not None:

        if center == "arena" and key == "average":

            if roi_number is None:
                polygon_dictionary = copy.copy(coordinates._arena_params)
            else:
                polygon_dictionary = {
                    exp: copy.copy(roi_data[roi_number]) 
                    for exp, roi_data in coordinates._roi_dicts.items()
                }

            arena = calculate_average_arena(polygon_dictionary)
            avg_scaling = np.mean(np.array(list(coordinates._scales.values()))[:, :2], 0)
            arena -= avg_scaling

        elif center == "arena":
            arena -= np.expand_dims(
                np.array(coordinates._scales[key][:2]).astype(int), axis=1
            ).T

        # Repeat first element for the drawn polygon to be closed
        arena_corners = np.array(list(arena) + [arena[0]])

        ax.plot(
            *arena_corners.T,
            color=color,
            lw=3,
            ls="--",
        )

def heatmap(
    dframe: pd.DataFrame,
    bodyparts: List,
    xlim: tuple = None,
    ylim: tuple = None,
    title: str = None,
    mask: np.ndarray = None,
    extrapolate_heatmap: bool = True,
    save: str = False,
    dpi: int = 200,
    ax: Any = None,
    **kwargs,
) -> plt.figure: # pragma: no cover
    """Return a heatmap of the movement of a specific bodypart in the arena.

    If more than one bodypart is passed, it returns one subplot for each.

    Args:
        dframe (pandas.DataFrame): table_dict value with info to plot bodyparts (List): bodyparts to represent (at least 1).
        bodyparts (list): list of body parts to plot.
        xlim (float): limits of the x-axis.
        ylim (float): limits of the y-axis.
        title (str): title of the figure.
        mask (np.ndarray): mask to apply to the heatmap across time.
        extrapolate_heatmap (bool): Show full heatmap including extrapolated parts (default = True)
        save (str): if provided, saves the figure to the specified file.
        dpi (int): dots per inch of the figure to create.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        kwargs: additional arguments to pass to the seaborn kdeplot function.

    Returns:
        heatmaps (plt.figure): figure with the specified characteristics
    """
    # noinspection PyTypeChecker
    if ax is None:

        n_rows,n_cols=get_square_shape_for_gridlike_plot(len(bodyparts))

        heatmaps, ax = plt.subplots(
            n_rows, 
            n_cols,
            sharex=True,
            sharey=True,
            dpi=dpi,
            figsize=(8 * n_cols, 8 * n_rows),
        )
    # Turn into array for streamlined processing
    if not isinstance(ax,np.ndarray):    
        ax = np.array([ax])

    if isinstance(dframe, dict):

        if mask is not None:
            assert isinstance(
                mask, dict
            ), "If dframe is a dictionary, mask must be one as well."

            # Pad each mask in the dictionary with False values to match the length of each dataframe
            mask = {
                k: np.pad(
                    v, (0, len(dframe[k]) - len(v)), "constant", constant_values=False
                )
                for k, v in mask.items()
            }
            mask = np.concatenate(list(mask.values()), axis=0)

        # Concatenate all dataframes which are values of the dictionary into a single one
        dframe = pd.concat(dframe.values(), axis=0).reset_index(drop=True)

    if mask is None:
        mask = np.ones(len(dframe), dtype=bool)

    else:
        # Pad the mask with False values to match the length of the dataframe
        mask = np.pad(
            mask, (0, len(dframe) - len(mask)), "constant", constant_values=False
        )

    for x, bpart in zip(ax.ravel(),bodyparts):
        heatmap = dframe[bpart].loc[mask].dropna()

        cut=0
        if extrapolate_heatmap:
            cut=3
        sns.kdeplot(
            x=heatmap.x,
            y=heatmap.y,
            cmap="magma",
            fill=True,
            cut=cut,
            #bw_adjust=0.5,
            alpha=1,
            ax=x,
            **kwargs,
        )
        if len(bodyparts) <= 1:
            ax = np.array([ax])

    for x, bp in zip(ax.ravel(), bodyparts):
        if xlim is not None:
            x.set_xlim(xlim)
        if ylim is not None:
            x.set_ylim(ylim)
        if title is not None:
            x.set_title(f"{bp} - {title}", fontsize=10)

    if save:  # pragma: no cover
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_heatmaps{}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    calendar.timegm(time.gmtime()),
                ),
            )
        )


    return ax


def _scatter_embeddings(
    embeddings: np.ndarray,
    soft_counts: np.ndarray = None,
    ax: Any = None,
    save: str = False,
    show: bool = True,
    dpi: int = 200,
) -> plt.figure: # pragma: no cover
    """Return a scatter plot of the passed projection. Each dot represents the trajectory of an entire animal.

    If labels are propagated, it automatically colours all data points with their respective condition.

    Args:
        embeddings (np.ndarray): sequence embeddings obtained with the unsupervised pipeline within deepof
        soft_counts (np.ndarray): labels of the clusters. If None, aggregation method should be provided.
        ax: axes where to plot the arena.
        save (str): if provided, saves the figure to the specified file.
        show (bool): if True, displays the current figure. If not, returns the given axes.
        dpi (int): dots per inch of the figure to create.

    Returns:
        projection_scatter (plt.figure): figure with the specified characteristics
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, dpi=dpi)

    # Plot entire UMAP
    ax.scatter(
        embeddings[:, 0],
        embeddings[:, 1],
        c=soft_counts,
        cmap=("tab20" if soft_counts is not None else None),
        edgecolor="black",
        linewidths=0.25,
    )

    plt.tight_layout()

    if save:
        plt.savefig(save)

    if not show:
        return ax

    plt.show()


def _preprocess_transitions(
    coordinates: coordinates,
    supervised_annotations: table_dict = None,
    soft_counts: table_dict = None,
    # Time selection parameters
    bin_size: Union[int, str] = None,
    bin_index: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max: int=20000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    in_roi_criterion: str = "Center",
    invert_roi: bool = False,
    # Selection parameters
    exp_condition: str = None,
    condition_source: str = "composition",
    delta_T: float = 0.5,
    silence_diagonal: bool = False,
    diagonal_behavior_counting: str = "Events",
    normalize:bool = True,
    # Visualization parameters
    visualization="networks",
): # pragma: no cover
    """Compute and plots transition matrices for all data or per condition. Plots can be heatmaps or networks.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                      
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.
        condition_source (str): Only relevant with animal-level conditions: which condition a video gets. "composition" (default; the shared value, or e.g. "control+stressed" for mixed videos), "exclude_mixed" (leave out videos whose animals have different values) or an animal id (e.g. "B"; the condition of that animal).
        delta_T: Time after the offset of one behavior during which the onset of the next behavior counts as a transition      
        silence_diagonal (bool): If True, diagonals are set to zero.
        diagonal_behavior_counting (str): How to count diagonals (self-transitions). Options: 
            - "Frames": Total frames where behavior is active (after extension)
            - "Time": Total time where behavior is active
            - "Events": number of instances of the behavior occuring 
            - "Transitions": number of frame-wise internal behavior transitions e.g. A behavior of 4 frames in length would have 3 transitions.      
        normalize (bool): Row-normalizes transition probabilities if True. Default=True.
        visualization (str): visualization mode. Can be either 'networks', or 'heatmaps'.
        kwargs: additional arguments to pass to the seaborn kdeplot function.
    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        origin="plot_transitions",
        exp_condition=exp_condition,
        start_markers=start_marker,
        visualization=visualization,
        supervised_annotations=supervised_annotations,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
    )
    diagonal_behavior_counting_options=["Frames","Time","Events","Transitions"]  
    if diagonal_behavior_counting not in diagonal_behavior_counting_options:
        raise ValueError(
            '"diagonal_behavior_counting" needs to be one of the following: {}'.format(
                str(diagonal_behavior_counting_options)[1:-1]
            )  # pragma: no cover
        )
    if (supervised_annotations is None and soft_counts is None) or (supervised_annotations is not None and soft_counts is not None):
        raise ValueError(
            "Eet either supervised_annotations or soft_counts, not both or neither!"
        )  # pragma: no cover
    elif supervised_annotations is not None:
        tab_dict=supervised_annotations
    else:
        tab_dict=soft_counts
    if visualization == "networks" and normalize ==False:
        normalize=True
        print(
        '\033[33mInfo! Cannot use networks visulization without normalization!\033[0m'
        )
    if delta_T is None:
        delta_T=0.0
    if animals_in_roi is None:
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animal_id is only relevant if a ROI was selected!\033[0m'
        )

    exp_conditions=None
    if exp_condition is not None:
        exp_conditions = deepof.conditions.video_conditions(coordinates.get_exp_conditions, exp_condition, coordinates.get_animal_conditions, condition_source)
        # videos left out by condition_source (e.g. "exclude_mixed") are removed from the data as well
        tab_dict = _keep_videos(tab_dict, exp_conditions.keys())
        if soft_counts is not None:
            soft_counts = _keep_videos(soft_counts, exp_conditions.keys())

    # preprocess information given for time binning
    bin_info_time = _preprocess_time_bins(
        coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker, tab_dict_for_binning=soft_counts, samples_max=samples_max, down_sample=False,
    )
    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion=in_roi_criterion, invert_roi=invert_roi)

    grouped_transitions, columns, combined_columns = deepof.utils.count_transitions(
        tab_dict=tab_dict,
        exp_conditions=exp_conditions,
        bin_info=bin_info,
        animals_in_roi=animals_in_roi,
        delta_T = delta_T,
        frame_rate=coordinates._frame_rate,
        silence_diagonal=silence_diagonal,
        aggregate=(exp_conditions is not None), 
        normalize=normalize,
        diagonal_behavior_counting=diagonal_behavior_counting,
        custom_continuous_behavior_names=coordinates._custom_continuous_behavior_names,
    )

    return grouped_transitions, columns, combined_columns, exp_conditions, normalize


# Thrown for slice averageing if only one value is present
@deepof.data_loading._suppress_warning(
    warn_messages=[
        "Mean of empty slice",
        "Degrees of freedom <= 0 for slice.",
        "All-NaN slice encountered",
    ]
)
def _animal_level_roi_units(coordinates, exp_condition, condition_values, mode, bodyparts, animal_id):
    """Measured units for ROI interactions with animal-level conditions: {condition: {exp_id: [(animal, bodyparts)]}}.

    Pooled body parts (no animal prefix) and fov without animal_id measure every animal with the condition value.
    Prefixed body parts are measured per animal (e.g. B_Nose for B, W_Nose for W), each under its own condition;
    an explicit animal_id measures that animal where it has the value.
    """
    animal_ids = coordinates._animal_ids
    head = ["Left_ear", "Nose", "Right_ear"]
    if mode == "distance":
        prefixes = {deepof.conditions.split_behavior_column(bp, animal_ids)[0] for bp in bodyparts}
        if len(prefixes) > 1 and () in prefixes:
            raise ValueError(
                "With animal-level conditions, bodyparts need to be given either all with animal prefix "
                "(e.g. 'B_Nose', only these animals) or all without (e.g. 'Nose', every animal with the condition)."
            )
        pooled = prefixes == {()}
        # prefixed body parts grouped by their animal
        owned = {}
        for bp in bodyparts:
            prefix = deepof.conditions.split_behavior_column(bp, animal_ids)[0]
            if prefix:
                owned.setdefault(prefix[0], []).append(bp)
    else:
        pooled = animal_id is None
        owned = {animal_id: [f"{animal_id}_{bp}" for bp in head]} if animal_id is not None else {}

    units = {}
    for condition_value in condition_values:
        units[condition_value] = {}
        matching = deepof.conditions.animals_with_condition(coordinates.get_animal_conditions, exp_condition, condition_value)
        for exp_id, animals in matching.items():
            if pooled:
                exp_units = [
                    (a, [f"{a}_{bp}" for bp in (head if mode == "fov" else bodyparts)]) for a in animals
                ]
            else:
                exp_units = [(a, bps) for a, bps in owned.items() if a in animals]
            if exp_units:
                units[condition_value][exp_id] = exp_units
    return units


def _preprocess_mouse_roi_interaction(
    coordinates: coordinates,
    bodyparts: list,  
    animal_id: str,      
    # Time selection parameters
    N_time_bins: int = 24,
    custom_time_bins: List[List[Union[int, str]]] = None,
    start_marker: str = None,
    samples_max=20000,
    # ROI functionality
    roi_number: int = None,
    # Visualization parameters
    hide_time_bins: list[bool] = None,
    experiment_ids: list = None,  
    exp_condition: str = None, 
    condition_values: Union[str, List[str]] = None,
    mode: str = "distance",
    add_stats: str = "Mann-Whitney",
    error_bars: str = "sem",
    unit_distance: str = "m",
    fov_angle_deg: int = 90,
    get_raw_data: bool = False,
):
    """Preprocess mouse-ROI interaction data for plotting and statistical analysis.

    Computes per-frame interaction signals (distance or field-of-view) for every
    experiment, bins them into time windows, and derives group-level statistics
    and effect sizes.  Called internally by ``plot_mouse_roi_interaction`` and
    ``return_mouse_roi_interaction``.

    Args:
        coordinates (coordinates): deepOF project containing the stored data.
        bodyparts (list): List of bodyparts whose distance to the ROI/arena is measured. Used in "distance" mode.
        animal_id (str): ID of the animal to use. Used in "fov" mode to construct the required bodypart triplet (Left_ear, Nose, Right_ear).
        N_time_bins (int): Number of time bins for data separation. Defaults to 24.
        custom_time_bins (List[List[Union[int, str]]]): Custom time bins array consisting of pairs of start- and stop positions given as integers or time strings. Overrides N_time_bins if provided.
        samples_max (int): Maximum number of samples taken per bin to avoid excessive computation times. Defaults to 20000.
        roi_number (int): Number of the ROI to measure interaction with. If None, the arena boundary is used.
        hide_time_bins (list[bool]): List of booleans denoting which bins should be visible (False) or hidden (True). Defaults to displaying all time bins.
        experiment_ids (list): List of experiment IDs to include. If None, all experiments are used. Ignored when a valid exp_condition/condition_values combination is provided.
        exp_condition (str): Experimental condition to compare.
        condition_values (str): Condition values to compare. If a string is provided it is wrapped in a list.
        mode (str): Interaction measure to compute. Must be one of "distance" (bodypart-ROI distance) or "fov" (field-of-view overlap). Defaults to "distance".
        add_stats (str): Statistical test to use for pairwise comparisons. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.
        error_bars (str): Type of error bars to compute (either standard deviation ("std") or standard error ("sem")). Defaults to standard error.
        unit_distance (str): Distance unit (m, cm, mm, …) used when mode is "distance".
        fov_angle_deg (int): Angle of the field of view of the mouse, defaults to 90 deg.
        get_raw_data (bool): If True, skips binning and returns raw per-frame interaction values. Defaults to False.

    Returns:
        tuple: (mean_values, error_values, df, binned_effect_sizes_df, hide_time_bins).
            When ``get_raw_data=True``, mean_values, error_values, binned_effect_sizes_df
            and hide_time_bins are None and df contains the raw per-frame data.

    """

    if fov_angle_deg > 179 or fov_angle_deg < 1:
        raise ValueError("Error! \"fov_angle_deg\" needs to be within a range of 1 to 179 degrees!")
    if roi_number==0:
        roi_number=None
    # Checks and init preprocessing
    _check_enum_inputs(
        coordinates,
        roi_number=roi_number,
        bodyparts=bodyparts,
        experiment_ids=experiment_ids,
        exp_condition=exp_condition,
        start_markers=start_marker,
        condition_values=condition_values,
        animal_id=animal_id,
    )
    # Check if correct inputs for modes are present
    if isinstance(condition_values, str):
        condition_values=[condition_values]
    named_animals = any(str(a) != "" for a in coordinates._animal_ids)
    if exp_condition is not None and condition_values is None:
        level = "animal" if coordinates.get_animal_conditions is not None and named_animals else "video"
        condition_values=coordinates.get_condition_values(exp_condition, level=level)

    # With animal-level conditions (and named animals), the animals with a condition value are measured instead of
    # whole videos: pooled body parts / fov without animal_id measure every such animal, prefixed body parts / an
    # explicit animal_id only count where these animals have the value
    animal_level = (
        exp_condition is not None and condition_values is not None
        and coordinates.get_animal_conditions is not None
        and named_animals
        and all(str(v) in coordinates.get_condition_values(exp_condition, level="animal") for v in condition_values)
    )

    if mode == "fov" and animal_id is not None:
        bodyparts = ["Left_ear", "Nose", "Right_ear"]
        if animal_id != "":
            bodyparts = [animal_id + "_" + bp for bp in bodyparts]
    elif mode == "distance" and bodyparts is not None:
        if isinstance(bodyparts, str):
            bodyparts=[bodyparts]
    elif not (mode == "fov" and animal_level): # pragma: no cover
        raise ValueError("Error! This function requires either bodyparts for distance mode or an animal_id for foc mode!")  # pragma: no cover

    exp_ids_given=True
    if experiment_ids is None:
        exp_ids_given=False
        experiment_ids={'all':list(coordinates._tables.keys())}
    elif isinstance(experiment_ids, str):
        experiment_ids={'selection':[experiment_ids]}

    if exp_condition is not None and condition_values is not None:
        experiment_ids={}
        for condition_value in condition_values:
            experiment_ids[condition_value]=[
                    k
                    for k, v in coordinates.get_exp_conditions.items()
                    if v[exp_condition].values.astype(str) == condition_value
                ]

        if exp_ids_given:
            warning_message = (
                "\033[38;5;208m\n"  # Set text color to orange
                "Warning! Since a valid exp_condition / condition_value combination was selected, the experiment_ids will be ignored!"
                "\033[0m"  # Reset text color
            )
            warnings.warn(warning_message)

    # Measured units per condition and video: [(unit name, bodyparts)], one per video without animal-level conditions
    if animal_level:
        units = _animal_level_roi_units(coordinates, exp_condition, condition_values, mode, bodyparts, animal_id)
        experiment_ids = {cond: list(units[cond]) for cond in units}
    else:
        units = {cond: {exp_id: [("", bodyparts)] for exp_id in exp_ids} for cond, exp_ids in experiment_ids.items()}

    latest_start=0
    if start_marker is not None:
        start_positions_dict=coordinates.get_start_marker_values(start_marker)
        latest_start=int(max(start_positions_dict[key] for key in start_positions_dict.keys()))
    
    L_shortest = min(
        get_dt(coordinates._tables,key,only_metainfo=True)['num_rows']-latest_start for key in coordinates._tables.keys()
    )

    # preprocess time bin info
    custom_time_bins, hide_time_bins = build_valid_multibins(coordinates, N_time_bins, L_shortest, custom_time_bins, hide_time_bins, min_bins_required = 1, start_marker=start_marker)
    bin_lengths = [sublist[1] - sublist[0] for sublist in custom_time_bins]

    multi_bin_info={}
    # Create bin_info objects for each custom time bin
    warned = set()
    for j, (bin_start, bin_end) in enumerate(custom_time_bins):

        #create full time bins covering entire signal
        bin_info_time = _preprocess_time_bins(
        coordinates, bin_index=bin_start, bin_size=bin_end-bin_start+1, start_marker=start_marker, samples_max=int(samples_max/len(custom_time_bins)),
        given_in_frames=True, warned=warned,
        )
                
        multi_bin_info[j]=bin_info_time


    # Prepare dict of rois (one per video) to measure distance from
    roi_dict = {}
    # if no roi number is given, take the arena as default "roi"
    if roi_number is None:
        for exp_cond in experiment_ids:
            roi_dict[exp_cond]={}
            for exp_id in experiment_ids[exp_cond]:
            
                params = coordinates._arena_params[exp_id]
                # Legacy, transform cicular arenas to polygons 
                if isinstance(params,tuple):
                    polygon = deepof.arena_utils.extract_corners_from_arena(params)
                else:
                    polygon = params
                roi_dict[exp_cond][exp_id] = polygon
    else:
        for exp_cond in experiment_ids:
            roi_dict[exp_cond]={}
            for exp_id in experiment_ids[exp_cond]:
        
                rois= coordinates._roi_dicts[exp_id]
                polygon = rois[roi_number]
                roi_dict[exp_cond][exp_id] = polygon

    # Collect minimum interaction measure for all sets of experiments and all bins
    interaction_dict = {}
    rows = []  # accumulate for final df
    raw_cols = {}
    for exp_cond, exp_polys in roi_dict.items():
        for exp_id, polygon in exp_polys.items():

            exp_coords = coordinates.get_coords_at_key(
                key=exp_id, scale=coordinates._scales[exp_id]
            )
            polygon = np.asarray(polygon, dtype=np.float64)
            if polygon.shape[0] >= 2 and np.allclose(polygon[0], polygon[-1]):
                polygon = polygon[:-1]

            for unit_name, unit_bodyparts in units[exp_cond][exp_id]:
                bps = exp_coords[unit_bodyparts]

                if mode == "fov":
                    pts = bps.to_numpy().reshape(-1, 3, 2)
                    interaction_full = deepof.utils.in_field_of_view_numba(
                        np.asarray(pts, dtype=np.float64), float(fov_angle_deg), polygon, data_type=coordinates._bit_precision.dtype,
                    )  # shape (T,)

                elif mode == "distance":
                    T = bps.shape[0]
                    B = len(unit_bodyparts)
                    inside = np.empty((T, B), dtype=bool)
                    dists = np.empty((T, B), dtype=float)
                    for k, bp in enumerate(unit_bodyparts):
                        pts = bps[bp].to_numpy().astype(np.float64)  # shape (T, 2) as in your current code
                        inside[:, k] = deepof.utils.point_in_polygon_numba(pts, polygon)
                        dists[:, k] = deepof.utils.get_point_polygon_distance_numba(pts, polygon, data_type=coordinates._bit_precision.dtype)
                    valid = inside.all(axis=1) if roi_number is None else ~inside.any(axis=1)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN rows are expected
                        min_dist = np.nanmin(dists, axis=1)
                    min_dist[~valid] = np.nan
                    interaction_full = min_dist * DistanceUnit.parse(unit_distance).factor(coordinates._scales[exp_id][2]/coordinates._scales[exp_id][3])  # shape (T,)

                else:
                    raise NotImplementedError(
                        'The only currently available modes are "distance" and "fov" (field of view)'
                    )  # pragma: no cover

                if not get_raw_data:
                    for bin_id, bin_info in multi_bin_info.items():
                        frames = bin_info[exp_id]              # frame indices for this exp_id and bin
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", category=RuntimeWarning)  # empty / all-NaN bins give NaN
                            value = np.nanmean(interaction_full[frames])
                        rows.append({"time_bin": bin_id, "exp_condition": str(exp_cond), mode: value, "exp_id": exp_id})
                else:
                    raw_cols[f"{exp_id}_{unit_name}" if unit_name else exp_id] = pd.Series(interaction_full)

    if not get_raw_data:
        df = pd.DataFrame.from_records(rows, columns=["time_bin", "exp_condition", mode, "exp_id"])
        if animal_level and len(df) > 0:
            # One value per video, time bin and condition (animals of one video are not independent)
            df = df.groupby(["time_bin", "exp_condition", "exp_id"], as_index=False, sort=False)[mode].mean()
            df = df[["time_bin", "exp_condition", mode, "exp_id"]]
        elif not animal_level:
            # the video id is only needed for animal-level statistics; keep the established output otherwise
            df = df.drop(columns="exp_id")

  
        df, hide_time_bins = postprocess_df_bins(df, bin_lengths, hide_time_bins)  

        mean_values, error_values, binned_effect_sizes_df = process_df(df, error_bars=error_bars)
    
    else:
        df = pd.DataFrame(raw_cols)
        last_valid = df.last_valid_index()
        if last_valid is not None:
            df = df.loc[:last_valid]
        mean_values, error_values, binned_effect_sizes_df, hide_time_bins = None, None, None, None


    return mean_values, error_values, df, binned_effect_sizes_df, hide_time_bins

#####
# Trendline plotting helpers
#####

def process_df(df: pd.DataFrame, error_bars: str = "sem"):
    """
    Process binned behavioral DF independent of number of exp conditions.

    Returns
    -------
    mean_values : dict[str, np.ndarray]
        Mapping condition -> array of mean values per time_bin (sorted by time_bin).
    error_values : dict[str, np.ndarray]
        Mapping condition -> array of error values per time_bin (sorted by time_bin).
    binned_effect_sizes_df : pd.DataFrame
        Pairwise effect sizes (Cohen's d) for all condition pairs per time_bin.
        Columns: ["time_bin","cond_a","cond_b","Absolute_Cohens_d","Effect_Size_Category"]
        Empty if <2 conditions.
    time_bins : np.ndarray
        Sorted unique time_bin values used for the arrays.
    conditions : list[str]
        Sorted unique exp_condition values (keys of the dicts).
    """
    if df.shape[1] < 4:
        raise ValueError("df is expected to have at least 3 columns: time_bin, exp_condition, <value>")  # pragma: no cover

    value_col = df.columns[3]

    # Stable, explicit ordering (important if bins are missing / not contiguous)
    time_bins = np.sort(df["time_bin"].unique())
    conditions = sorted(df["exp_condition"].astype(str).unique().tolist())

    # Group once
    g = df.groupby(["time_bin", "exp_condition"])[value_col]

    means = (
        g.mean()
        .unstack("exp_condition")
        .reindex(index=time_bins, columns=conditions)
    )

    if error_bars == "sem":
        errs = (
            g.sem()
            .unstack("exp_condition")
            .reindex(index=time_bins, columns=conditions)
        )
    elif error_bars == "std":
        errs = (
            g.std()
            .unstack("exp_condition")
            .reindex(index=time_bins, columns=conditions)
        )
    else:
        raise NotImplementedError(
            'error_bars currently only supports standard deviation ("std") '
            'and standard error of the mean ("sem")!'
        )  # pragma: no cover

    # Return as dicts keyed by condition (more robust than positional lists)
    mean_values = {cond: means[cond].to_numpy() for cond in conditions}
    error_values = {cond: errs[cond].to_numpy() for cond in conditions}

    # Pairwise Cohen's d for all condition pairs per bin
    effect_rows = []
    if len(conditions) >= 2:
        for tb in time_bins:
            for cond_a, cond_b in itertools.combinations(conditions, 2):
                array_a = df.loc[
                    (df["exp_condition"].astype(str) == cond_a) & (df["time_bin"] == tb),
                    value_col
                ].to_numpy()
                array_b = df.loc[
                    (df["exp_condition"].astype(str) == cond_b) & (df["time_bin"] == tb),
                    value_col
                ].to_numpy()

                array_a = array_a[~np.isnan(array_a)]
                array_b = array_b[~np.isnan(array_b)]

                if array_a.size == 0 or array_b.size == 0:
                    d = np.nan
                    d_effect_size = np.nan
                else:
                    d = abs(deepof.visuals_utils.cohend(array_a, array_b))
                    d_effect_size = deepof.visuals_utils.cohend_effect_size(d)

                effect_rows.append(
                    {
                        "time_bin": tb,
                        "cond_a": cond_a,
                        "cond_b": cond_b,
                        "Absolute_Cohens_d": d,
                        "Effect_Size_Category": d_effect_size,
                    }
                )

    binned_effect_sizes_df = pd.DataFrame(
        effect_rows,
        columns=["time_bin", "cond_a", "cond_b", "Absolute_Cohens_d", "Effect_Size_Category"],
    )

    return mean_values, error_values, binned_effect_sizes_df



def plot_binned_line(
    ax,
    x,
    y,
    yerr=None,
    hide_time_bins=None,
    color="C0",
    label=None,
    smooth_points_per_interval: int = 10,
    mean_linewidth: float = 3.0,
    mean_alpha: float = 0.8,
    err_linewidth: float = 1.0,
    err_alpha: float = 0.15,
    marker: str = "o",
): # pragma: no cover
    """
    Plot a binned mean line with interpolation + markers + error band, leaving gaps
    for hidden bins and NaNs.

    Parameters
    ----------
    ax : matplotlib axis
    x : array-like, shape (n_bins,)
        X positions (must be strictly increasing).
    y : array-like, shape (n_bins,)
        Mean values per bin.
    yerr : array-like or None, shape (n_bins,)
        Error values per bin (sem/std). If None, no error band is drawn.
    hide_time_bins : array-like of bool or None, shape (n_bins,)
        True bins will be hidden (gaps in line, no marker/error there).
    color : str
    label : str
    smooth_points_per_interval : int
        Number of points per bin-to-bin interval for mean interpolation (>=2).
    """

    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if yerr is not None:
        yerr = np.asarray(yerr, dtype=float).ravel()

    n = len(x)
    if len(y) != n:
        raise ValueError("x and y must have the same length")  # pragma: no cover
    if yerr is not None and len(yerr) != n:
        raise ValueError("yerr must have the same length as x and y")  # pragma: no cover
    if hide_time_bins is None:
        hide = np.zeros(n, dtype=bool)
    else:
        hide = np.asarray(hide_time_bins, dtype=bool).ravel()
        if len(hide) != n:
            raise ValueError("hide_time_bins must have the same length as x and y")  # pragma: no cover

    if smooth_points_per_interval < 2:
        raise ValueError("smooth_points_per_interval must be >= 2")  # pragma: no cover

    # Visible points for means/markers (hidden bins and NaNs are excluded)
    visible_mean = (~hide) & (~np.isnan(y)) & (~np.isnan(x))

    # --- 1) Interpolated mean lines per contiguous visible segment
    first_segment = True
    for sl in contiguous_segments(visible_mean):
        x_seg = x[sl]
        y_seg = y[sl]
        m = len(x_seg)

        # Can't interpolate a single point; marker will handle it.
        if m < 2:
            continue

        kind = "cubic" if m >= 4 else "linear"
        f = interp1d(x_seg, y_seg, kind=kind, assume_sorted=True)

        # smooth grid within segment (no duplicates between intervals)
        n_smooth = (m - 1) * (smooth_points_per_interval - 1) + 1
        x_smooth = np.linspace(x_seg[0], x_seg[-1], n_smooth)
        y_smooth = f(x_smooth)

        ax.plot(
            x_smooth,
            y_smooth,
            color=color,
            alpha=mean_alpha,
            linewidth=mean_linewidth,
            linestyle="-",
            label=label if first_segment else None,  # avoid duplicate legend entries
        )
        first_segment = False

    # --- 2) Markers at original bin centers (hidden bins + NaNs masked)
    point_mask = hide | np.isnan(y) | np.isnan(x)
    marker_handle = ax.plot(
        np.ma.masked_array(x, point_mask),
        np.ma.masked_array(y, point_mask),
        marker=marker,
        linestyle="",
        color=color,
        linewidth=2,
    )[0]

    # --- 3) Errors on original grid (optional), with gaps
    if yerr is not None:
        err_mask = point_mask | np.isnan(yerr)
        x_err = np.ma.masked_array(x, err_mask)
        upper = np.ma.masked_array(y + yerr, err_mask)
        lower = np.ma.masked_array(y - yerr, err_mask)

        ax.plot(x_err, upper, linestyle="--", color=color, alpha=mean_alpha, linewidth=err_linewidth)
        ax.plot(x_err, lower, linestyle="--", color=color, alpha=mean_alpha, linewidth=err_linewidth)
        ax.fill_between(x_err, lower, upper, color=color, alpha=err_alpha)

    return marker_handle



#def get_bin_centers(bin_lengths, as_radians: bool = False):
#    """Compute centers of consecutive bins given their lengths.
#
#    Args:
#        bin_lengths : array-like of positive numbers
#        as_radians : bool, default False, if True return result as fractions of 2 pi
#    """
#    L = np.asarray(bin_lengths, float).ravel()
#    if L.size == 0:
#        return L, L
#    tot = L.sum()
#    if tot <= 0:
#        raise ValueError("sum(bin_lengths) must be > 0")
#
#    starts = np.r_[0.0, np.cumsum(L)[:-1]] / tot
#    centers = starts + 0.5 * (L / tot)
#
#    if as_radians:
#        s = 2 * np.pi
#        return centers * s, starts * s
#    return centers, starts


def ensure_axis(ax=None, polar_depiction=False, figsize=(12, 4)): # pragma: no cover
    """
    If ax is None: create proper axis and return (fig, ax, show=True)
    If ax is given:
      - if polar_depiction=True and ax is not polar, convert it in-place
      - return (ax.figure, ax, show=False)
    """
    if ax is None:
        if polar_depiction:
            fig, ax = plt.subplots(subplot_kw={"projection": "polar"}, figsize=figsize)
        else:
            fig, ax = plt.subplots(figsize=figsize)
        return fig, ax, True

    if polar_depiction and getattr(ax, "name", "") != "polar":
        fig = ax.figure
        position = ax.get_position()
        fig.delaxes(ax)
        new_ax = fig.add_axes(position, projection="polar")

        # in-place swap to preserve outside references
        ax.__dict__.clear()
        ax.__dict__.update(new_ax.__dict__)
        ax.__class__ = new_ax.__class__
        fig.axes[fig.axes.index(new_ax)] = ax
        del new_ax

    return ax.figure, ax, False


def get_binned_geometry(bin_lengths): # pragma: no cover
    """
    Returns a dict with centers/widths/edges in radians (0..2π) + labels "1..N".
    """
    bl = np.asarray(bin_lengths, dtype=float)
    if bl.ndim != 1 or bl.size == 0:
        raise ValueError("bin_lengths must be a 1D non-empty sequence")  # pragma: no cover

    total = float(np.nansum(bl))
    if not np.isfinite(total) or total <= 0:
        widths = np.ones_like(bl) * (2 * np.pi / bl.size)
    else:
        widths = bl / total * (2 * np.pi)

    edges = np.concatenate([[0.0], np.cumsum(widths)])
    centers = edges[:-1] + widths / 2.0
    labels = [str(i) for i in range(1, bl.size + 1)]

    return {"centers": centers, "widths": widths, "edges": edges, "labels": labels}


def format_time_binned_axis(
    ax,
    geom,
    polar_depiction,
    max_value,
    title=None,
    xlabel=None,
    ylabel=None,
): # pragma: no cover
    if title:
        if polar_depiction:
            ax.set_title(title, fontsize=14, pad=35)
        else:
            ax.set_title(title, fontsize=18)

    base = float(max_value) if np.isfinite(max_value) else 0.0
    y_main = (base * 1.5) if base > 0 else 1.0

    # IMPORTANT: do NOT include y_main in the ticks (restores old placement logic)
    step = y_main / 6.0
    y_ticks = np.arange(0, y_main, step)
    ax.set_yticks(y_ticks)
    ax.grid(True)

    if polar_depiction:
        ax.set_xticks(geom["edges"])
        ax.set_xticklabels([])

        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(0)

        hist_bottom = y_main
        ax.set_ylim(ax.get_ylim()[0], max(ax.get_ylim()[1], y_main))

    else:
        ax.set_xlim(0, 2 * np.pi)
        ax.set_xticks(geom["centers"])
        ax.set_xticklabels(geom["labels"])
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=12)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=12)

        hist_bottom = ax.get_ylim()[0]

    return hist_bottom


def add_polar_bin_labels(ax, geom, radius_factor=1.05): # pragma: no cover
    """Call after histogram so rmax is final."""
    r = ax.get_rmax() * radius_factor
    for theta, label in zip(geom["centers"], geom["labels"]):
        ax.text(theta, r, label, ha="center", va="center")


def plot_binned_groups(
    ax,
    x_radians,
    mean_values,
    error_values,
    condition_values,
    hide_time_bins,
    colors,
    plot_binned_line_func,
): # pragma: no cover
    """
    Plots mean +/- error for each condition using your existing plot_binned_line.
    Returns (handles, max_value).
    """
    handles = [None] * len(condition_values)

    for i, cond in enumerate(condition_values):
        cond = str(cond)
        handles[i] = plot_binned_line_func(
            ax=ax,
            x=x_radians,
            y=mean_values[cond],
            yerr=error_values[cond],
            hide_time_bins=hide_time_bins,
            color=colors[i],
            label=cond,
        )

    # nan-robust max
    all_vals = []
    for cond in condition_values:
        arr = np.asarray(mean_values[str(cond)], dtype=float)
        if np.any(~np.isnan(arr)):
            all_vals.append(arr[~np.isnan(arr)])
    max_value = float(np.nanmax(np.concatenate(all_vals))) if all_vals else 0.0

    return handles, max_value


def plot_effectsize_histogram(
    ax,
    geom,
    effect_size_categories,
    hide_time_bins,
    max_value,
    bottom,
    show_histogram=True,
    cmap=("#9370DB", "#6A5ACD", "#4B0082"),
    hidden_color="#C0C0C0",
    alpha=0.8,
): # pragma: no cover
    """
    Draws effect size histogram bars. Returns (legend_handles, stat_text_col).
    """
    stat_text_col = "k"
    if not show_histogram:
        return None, stat_text_col

    cats = np.asarray(effect_size_categories, dtype=float)
    values = cats * (max_value * 0.1 if max_value > 0 else 0.1)

    colors = []
    for cat in cats.astype(int):
        idx = int(np.clip(cat - 1, 0, len(cmap) - 1))
        colors.append(cmap[idx])

    for k in range(min(len(colors), len(hide_time_bins))):
        if hide_time_bins[k]:
            colors[k] = hidden_color
            values[k] = (max_value * 0.1 if max_value > 0 else 0.1)

    bars = ax.bar(geom["centers"], values, width=geom["widths"], bottom=bottom, align="center")

    for c, b in zip(colors, bars):
        b.set_facecolor(c)
        b.set_alpha(alpha)

    stat_text_col = "#FFFF00"

    # expand polar r-limits to include the bars ---
    if getattr(ax, "name", "") == "polar":
        lower = ax.get_ylim()[0]

        ax.set_rlim(lower, ax.get_rmax()+np.diff(ax.get_yticks())[0])

    # effect size legend handles
    legend_labels = ["large", "medium", "small"]
    legend_colors = list(cmap)[::-1]
    bar_handles = [Patch(color=legend_colors[i], label=legend_labels[i]) for i in range(3)]
    return bar_handles, stat_text_col


def annotate_binwise_stats(ax, test_dict, geom, polar_depiction, text_color="k"): # pragma: no cover
    if not test_dict:
        return

    if polar_depiction:
        yt = ax.get_yticks()
        y = yt[-1] + (yt[-1] - yt[-2]) * 1.166 if len(yt) >= 2 else ax.get_rmax()

        for k in test_dict:
            idx = int(k)
            theta = geom["centers"][idx] + 0.02
            ax.text(
                theta,
                y,
                test_dict[k],
                ha="center",
                va="center",
                fontsize="small",
                color=text_color,
                rotation=-(geom["centers"][idx] * 180.0 / np.pi),
            )
    else:
        yt = ax.get_yticks()
        y = ax.get_ylim()[0] + (yt[-1] - yt[-2]) * 0.166 if len(yt) >= 2 else ax.get_ylim()[0]

        for k in test_dict:
            idx = int(k)
            ax.text(
                geom["centers"][idx],
                y,
                test_dict[k],
                ha="center",
                va="center",
                color=text_color,
                fontsize="small",
            )


def add_binned_legends(
    ax,
    condition_handles,
    condition_labels,
    effect_handles=None,
    polar_depiction=False,
    show_histogram=True,
    first_plot=True,
): # pragma: no cover
    """
    Adds condition legend + effect-size legend with consistent placement.
    Only adds legends if first_plot=True.
    """
    if not first_plot:
        return

    # Legend 1: conditions
    if polar_depiction:
        leg1 = ax.legend(
            handles=condition_handles,
            labels=[str(c) for c in condition_labels],
            fontsize=12,
            loc="upper right",
            bbox_to_anchor=(1.0, 1.1),
        )
    else:
        leg1 = ax.legend(
            handles=condition_handles,
            labels=[str(c) for c in condition_labels],
            fontsize=12,
            loc="upper right",
        )
    ax.add_artist(leg1)

    # Legend 2: effect size (optional)
    if show_histogram and effect_handles is not None:
        if polar_depiction:
            leg2 = ax.legend(
                handles=effect_handles,
                title="Effect Size",
                loc="upper left",
                bbox_to_anchor=(0.0, 1.1),
                fontsize=8,
            )
            ax.add_artist(leg2)
        else:
            ax.legend(
                handles=effect_handles,
                title="Effect Size",
                loc="upper left",
                fontsize=8,
            )

def _preprocess_kovarova(
    coordinates: coordinates,
    supervised_annotations: table_dict,
    # ROI functionality
    roi_number: int = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center",
    invert_roi: bool = False,
    # Time selection parameters
    start_marker: str = None,
    bin_size = 2,
    bin_step = 2,
    samples_max = 2000000,
    # Others
    exclude_experiment_ids: list = None,  
    exp_condition: str = None, 
    random_state: int = 0,
):
    
    with tqdm(total=5, desc=f"{'Processing':<{PROGRESS_BAR_FIXED_WIDTH}}", unit="step") as pbar:
        # Get summary dataframe from all experimental data
        pbar.set_postfix(step="Summarizing data")
        df_supervised_summary=_return_supervised_summary(
            coordinates=coordinates,
            supervised_annotations=supervised_annotations,
            # ROI functionality
            roi_number=roi_number,
            animals_in_roi = animals_in_roi,
            roi_mode=roi_mode,
            in_roi_criterion=in_roi_criterion,
            invert_roi=invert_roi,
            # Time selection parameters
            N_time_bins = None,
            start_marker=start_marker,
            custom_time_bins = None,
            hide_time_bins = None,
            bin_size = bin_size,
            bin_step = bin_step,
            samples_max=samples_max,
            binary_units="fraction",
            include_continuous_behaviors = False,
            save_table=False,
        )
        if exp_condition is None:
            exp_condition = coordinates.get_exp_condition_names[0]
        if exclude_experiment_ids is None:
            exclude_experiment_ids = []

        # With animal-level conditions, every animal is a unit of analysis (one row per animal and time bin)
        animal_level = coordinates.get_animal_conditions is not None and any(str(a) != "" for a in coordinates._animal_ids)
        if animal_level:
            df_supervised_summary = df_supervised_summary[~df_supervised_summary["experiment_id"].isin(exclude_experiment_ids)]
            exclude_experiment_ids = []
            df_supervised_summary = deepof.conditions.summary_to_animal_rows(
                df_supervised_summary, coordinates.get_animal_conditions, exp_condition, coordinates._animal_ids,
            )
        pbar.update()
        pbar.set_postfix(step="Imputing data")
        umap_params = dict(
            n_components=2, # for 2D depiction
            n_neighbors=30,
            min_dist=0.1,
            metric='euclidean',
            verbose=False,
            random_state=random_state,
            n_jobs=1,                
            low_memory=False, 
            init='random'
        )
        hdbscan_params= dict(
            min_cluster_size=500,
            min_samples=90,
        )
        df_imp, impute_cols = deepof.visuals_utils.preprocess_kovarova(coordinates=coordinates, df_supervised_summary=df_supervised_summary, exp_condition=exp_condition,  exclude_exp_ids=exclude_experiment_ids, random_state=random_state)#, LAST_INTERVAL,)# BEHAVIOUR_COLS
        pbar.update()
        pbar.set_postfix(step="Running Umap")        
        embedding = deepof.visuals_utils.umap_kovarova(df_imp, impute_cols, umap_params)
        pbar.update()
        pbar.set_postfix(step="Running hdbscan")
        labels, clusterer = deepof.visuals_utils.hdbscan_kovarova(embedding, hdbscan_params)
        df_imp['Cluster'] = labels
        pbar.update()
        pbar.set_postfix(step="Validating")
        validation_metrics = deepof.visuals_utils.validate_kovarova(embedding, labels, clusterer)
        pbar.update()
        # ── 4. Subset non-outlier frames & build colour map ──────────────────────
        df_no_out = df_imp[df_imp['Cluster'] != -1].reset_index(drop=True)
        cluster_ids = sorted(df_no_out['Cluster'].unique())
        cmap = plt.get_cmap('tab10')
        cmap = {c: cmap(i % 10) for i, c in enumerate(cluster_ids)}
        if animal_level:
            p_dict=deepof.visuals_utils.cluster_enrichment_stats_animal_level(df_no_out, exp_condition)
        else:
            p_dict=deepof.visuals_utils.cluster_enrichment_stats(df_no_out, exp_condition)

    return df_no_out, validation_metrics, p_dict, embedding, df_imp, impute_cols, cmap


def preprocess_kovarova(
    coordinates: coordinates,
    df_supervised_summary: pd.DataFrame,
    exp_condition: str,
    exclude_exp_ids: list =[],
    exclude_behaviours: list = [],
    last_bin: int = None,
    random_state: int = 0,
) -> pd.DataFrame:
    """
    Filter out excluded animals / genotypes / late time bins, sort deterministically,
    then apply multiple imputation (IterativeImputer) to behavioural features.

    Returns the imputed DataFrame.
    """
    # Default for last bin is the highest bin that occurs for all included experiments
    if last_bin is None:
        last_bin = np.min(df_supervised_summary.loc[(~df_supervised_summary['experiment_id'].isin(exclude_exp_ids))].groupby('experiment_id')['bin_number'].max().reset_index(),axis=0)[1]

    # Check if selected condition is valid and create 
    exclude_conditions = coordinates.get_exp_condition_names
    if exp_condition not in exclude_conditions:
        raise ValueError(f"The given exp_condition name {exp_condition} does not occur in your experiment conditions!")
    exclude_conditions.remove(exp_condition) 

    cols_to_keep = [c for c in df_supervised_summary.columns if c not in exclude_conditions and c not in exclude_behaviours]
    filtered = (
        df_supervised_summary[cols_to_keep] 
        .loc[
            (~df_supervised_summary['experiment_id'].isin(exclude_exp_ids)) &
            (df_supervised_summary['bin_number'] <= last_bin)
        ]
        .copy()
        .sort_values(['experiment_id', 'bin_number'])
        .reset_index(drop=True)
    )

    # Columns used for imputation (exclude metadata)
    impute_cols = [c for c in filtered.columns
                   if c not in ['experiment_id', 'bin_number', 'video_id', exp_condition]]

    imputer = IterativeImputer(random_state=random_state)
    df_imputed = filtered.copy()
    df_imputed[impute_cols] = imputer.fit_transform(filtered[impute_cols])

    n_missing_before = filtered[impute_cols].isnull().sum().sum()
    #print(f"Imputed {n_missing_before} missing values across {len(impute_cols)} features.")
    return df_imputed, impute_cols

def umap_kovarova(df_imputed: pd.DataFrame, feature_cols: list, umap_params: dict) -> np.ndarray:
    """Scale features and compute UMAP 2D embedding."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_imputed[feature_cols])

    reducer = umap.UMAP(**umap_params)
    embedding = reducer.fit_transform(X_scaled)
    #print(f"UMAP embedding shape: {embedding.shape}")
    return embedding

#"""
def hdbscan_kovarova(embedding: np.ndarray, hdbscan_params: dict) -> tuple[np.ndarray, hdbscan.HDBSCAN]:
    #Cluster the UMAP embedding with HDBSCAN.
    clusterer = hdbscan.HDBSCAN(**hdbscan_params)
    labels = clusterer.fit_predict(embedding)
    unique, counts = np.unique(labels, return_counts=True)
    for lbl, cnt in zip(unique, counts):
        tag = "noise" if lbl == -1 else f"cluster {lbl}"
        #print(f"  {tag}: {cnt:,} frames ({cnt/len(labels):.1%})")
    return labels, clusterer

def validate_kovarova(
    embedding: np.ndarray,
    labels: np.ndarray,
    clusterer: hdbscan.HDBSCAN,
) -> dict:
    
    #Compute standard internal clustering validation metrics.
    #
    #Returns a dict with Silhouette, Davies–Bouldin, Calinski–Harabasz,
    #DBCV, noise proportion, and mean membership probability.
    
    mask = labels != -1
    X_c, y_c = embedding[mask], labels[mask]

    metrics = {}

    # DBCV (HDBSCAN-native)
    metrics['DBCV'] = validity_index(np.asarray(embedding, dtype=np.float64), clusterer.labels_)

    if len(np.unique(y_c)) > 1:
        metrics['Silhouette']         = silhouette_score(X_c, y_c)
        metrics['Davies_Bouldin']     = davies_bouldin_score(X_c, y_c)
        metrics['Calinski_Harabasz']  = calinski_harabasz_score(X_c, y_c)

    metrics['noise_proportion'] = np.mean(labels == -1)
    if hasattr(clusterer, 'probabilities_'):
        metrics['mean_membership_prob'] = np.mean(clusterer.probabilities_)

    #print("\n── Cluster validation ──────────────────────────────")
    #for k, v in metrics.items():
        #print(f"  {k}: {v:.4f}")
    return metrics
#"""

def build_cluster_colour_map(cluster_labels: list) -> dict:
    """Assign a distinct colour to each cluster using the Matplotlib tab10 palette."""
    cmap = plt.get_cmap('tab10')
    return {c: cmap(i % 10) for i, c in enumerate(cluster_labels)}

def plot_umap_embedding(
    ax: any,
    embedding: np.ndarray,
    df_imputed: pd.DataFrame,
    cluster_colour_map: dict,
    exp_condition: str,
    save_path: str = None,
) -> None:
    """Scatter plot of the UMAP embedding coloured by cluster and shaped by genotype."""
    mask = df_imputed['Cluster'] != -1
    emb  = embedding[mask]
    meta = df_imputed[mask].reset_index(drop=True)

    #fig, ax = plt.subplots(figsize=(13, 10))
    sns.set_style("ticks")

    colour_str_map = {str(int(k)): v for k, v in cluster_colour_map.items()}

    sns.scatterplot(
        x=emb[:, 0], y=emb[:, 1],
        hue=meta['Cluster'].astype(str),
        style=meta[exp_condition],
        palette=colour_str_map,
        alpha=0.7, ax=ax,
    )

    ax.set_xlabel('UMAP 1', fontsize=10, weight='bold')
    ax.set_ylabel('UMAP 2', fontsize=10, weight='bold')
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.tick_params(axis='both', labelsize=10)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight('bold')

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_linewidth(2.5)
    ax.spines['left'].set_linewidth(2.5)

    ax.legend(bbox_to_anchor=(1.05, 1), loc=2, fontsize=10,
              title='', frameon=False, markerscale=2.5)
    #plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    #plt.show()


def plot_polar_behavioural_profile(
    ax: any,
    df_no_outliers: pd.DataFrame,
    behaviour_cols_renamed: list,
    cluster_colour_map: dict,
    save_path: str = None,
) -> None:
    """Radar / polar chart of mean behavioural scores per cluster."""
    cluster_summary = df_no_outliers.groupby('Cluster')[behaviour_cols_renamed].mean()

    N      = len(behaviour_cols_renamed)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    #fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))

    for cluster in cluster_summary.index:
        values = cluster_summary.loc[cluster].tolist() + [cluster_summary.loc[cluster].tolist()[0]]
        ax.plot(angles, values, label=f'Cluster {cluster}',
                color=cluster_colour_map[cluster], linewidth=2.5)
        ax.fill(angles, values, color=cluster_colour_map[cluster], alpha=0.10)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(behaviour_cols_renamed, color='black', size=8, weight='bold')

    for label, angle in zip(ax.get_xticklabels(), angles):
        deg = np.degrees(angle)
        label.set_horizontalalignment('left' if (deg >= 270 or deg <= 90) else 'right')
        label.set_rotation(deg)
        label.set_rotation_mode('anchor')

    ax.set_rmax(1.0)
    #plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    #plt.show()


def plot_cluster_heatmap(
    ax: any,
    df_no_outliers: pd.DataFrame,
    behaviour_cols_renamed: list,
    cluster_labels_dict: dict = None,
    save_path: str = None,
) -> None:
    """
    Heatmap of mean behavioural feature values per cluster.

    Parameters
    ----------
    cluster_labels_dict : optional dict mapping cluster int → descriptive string label.
    """
    cluster_summary = df_no_outliers.groupby('Cluster')[behaviour_cols_renamed].mean().round(2)

    #fig, ax = plt.subplots(figsize=(16, 9))
    annotate_heatmap=False
    if len(behaviour_cols_renamed)<10:
        annotate_heatmap=True
    sns.heatmap(cluster_summary, annot=annotate_heatmap, cmap='viridis', ax=ax,
                annot_kws={'size': 8})



    y_labels = (
        [cluster_labels_dict[i] for i in cluster_summary.index]
        if cluster_labels_dict else [str(i) for i in cluster_summary.index]
    )

    ax.set_xticklabels(behaviour_cols_renamed, rotation=40, ha='right',
                        color='black', size=8, weight='bold')
    ax.set_yticklabels(y_labels, rotation=0, color='black', size=8, weight='bold')
    ax.set_title('Cluster Behavioural Profiles', size=12, weight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
    

def plot_cluster_statistics(
    ax,
    df_no_outliers: pd.DataFrame,
    cluster_colour_map: dict,
    behaviour_cols_renamed: list,
    exp_condition: str,
    p_values: dict,
    show_points: bool = True,
    save_path: str = None,
    random_state: int = 0,
):
    """
    Plot cluster composition by experimental condition.

    Bars are coloured according to `cluster_colour_map`, and different
    experimental conditions are distinguished by hatch patterns.
    If `show_points` is True, individual animal data points are overlaid.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    df : pd.DataFrame
        Long‑format data with columns: 'experiment_id', 'Cluster', and `exp_condition`.
    cluster_colour_map : dict
        Mapping cluster_id → colour (used for bar faces).
    behaviour_cols_renamed : list
        Not used here; kept for compatibility.
    exp_condition : str
        Column name of the factor (any number of levels).
    p_values : dict
        Corrected p‑values per cluster (from `cluster_enrichment_stats`).
        Used to annotate statistical significance above each cluster.
    show_points : bool, default True
        Overlay individual animal data points (proportions) for transparency.
    save_path : str, optional
        If given, the figure is saved to this path.
    """
    # Animal‑level proportions
    animal_props = _compute_animal_proportions(df_no_outliers, exp_condition)

    conditions = sorted(animal_props[exp_condition].unique())
    clusters = sorted([col for col in animal_props.columns if col != exp_condition])
    n_clusters = len(clusters)
    n_conditions = len(conditions)

    # Prepare hatch patterns for conditions (cycle if many)
    hatch_list = ['', '//', '\\\\', 'xx', '..', 'oo', '**', '--', '++', 'O']
    hatches = [hatch_list[i % len(hatch_list)] for i in range(n_conditions)]

    # Bar layout
    x = np.arange(n_clusters)          # cluster centres
    width = 0.8 / n_conditions         # width per condition group
    offsets = np.linspace(-0.4 + width/2, 0.4 - width/2, n_conditions)

    # Compute means and SEMs
    means = {}   # (cluster, condition) -> mean
    stds = {}    # (cluster, condition) -> sem
    for cl_idx, cl in enumerate(clusters):
        for cond_idx, cond in enumerate(conditions):
            vals = animal_props.loc[animal_props[exp_condition] == cond, cl]
            means[(cl, cond)] = vals.mean()
            stds[(cl, cond)] = vals.std()

    # Plot bars
    for cond_idx, cond in enumerate(conditions):
        bar_means = [means[(cl, cond)] for cl in clusters]
        bar_sems = [stds[(cl, cond)] for cl in clusters]
        ax.bar(
            x + offsets[cond_idx],
            bar_means,
            width,
            yerr=bar_sems,
            label=str(cond),
            color=[cluster_colour_map[cl] for cl in clusters],
            edgecolor='black',
            linewidth=0.5,
            hatch=hatches[cond_idx],
            capsize=3,
        )

    # Overlay individual animal points
    if show_points:
        with deepof.utils._local_np_seed(random_state):  # reproducible jitter
            for cl_idx, cl in enumerate(clusters):
                for cond_idx, cond in enumerate(conditions):
                    vals = animal_props.loc[animal_props[exp_condition] == cond, cl]
                    jitter = np.random.uniform(-width*0.4, width*0.4, size=len(vals))
                    ax.scatter(
                        x[cl_idx] + offsets[cond_idx] + jitter,
                        vals,
                        color='black', alpha=0.4, s=12,
                        linewidth=0.5, edgecolor='none', zorder=5,
                    )

    # Annotate significance stars above each cluster
    def stars_from_p(p):
        if p < 0.0001:
            return '****'
        elif p < 0.001:
            return '***'
        elif p < 0.01:
            return '**'
        elif p < 0.05:
            return '*'
        else:
            return 'ns'

    # Determine maximum bar height for each cluster (including error bars)
    max_heights = []
    for cl in clusters:
        max_val = max(
            means[(cl, cond)] + stds[(cl, cond)]
            for cond in conditions
        )
        max_heights.append(max_val)

    y_offset = 0.03 * max(max_heights) if max_heights else 0.05

    for cl_idx, cl in enumerate(clusters):
        if cl in p_values:
            p = p_values[cl]
            text = stars_from_p(p)
            ax.text(
                x[cl_idx],
                max_heights[cl_idx] + y_offset,
                text,
                ha='center', va='bottom', fontsize=12,
                color='black',
            )

    # Aesthetics
    ax.set_xticks(x)
    ax.set_xticklabels([f"Cluster {cl}" for cl in clusters])
    ax.set_ylabel("Proportion of time in cluster (per animal)")
    ax.set_title(f"Cluster occupancy by {exp_condition}")
    ax.set_ylim(0, max(max_heights) * 1.2 if max_heights else 1.0)

    # Legend for experimental conditions (hatch patterns)
    handles = [
        plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black',
                      hatch=hatches[i], label=str(cond))
        for i, cond in enumerate(conditions)
    ]
    ax.legend(handles=handles, title=exp_condition, bbox_to_anchor=(1.05, 1), loc='upper left')

    # Clean spines
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    if save_path:
        ax.figure.savefig(save_path, bbox_inches='tight')
    plt.show()


def _compute_animal_proportions(df: pd.DataFrame, exp_condition: str) -> pd.DataFrame:
    """
    Aggregate time‑bin data to animal level:
    For each animal, compute the proportion of time spent in each cluster.
    The returned DataFrame has one row per animal, columns = clusters + exp_condition.
    """
    # Count bins per animal and cluster
    counts = df.groupby(['experiment_id', 'Cluster']).size().unstack(fill_value=0)

    # Convert to proportions (divide by total bins per animal)
    animal_props = counts.div(counts.sum(axis=1), axis=0)

    # Add experimental condition
    meta = df[['experiment_id', exp_condition]].drop_duplicates().set_index('experiment_id')
    animal_props = animal_props.join(meta)

    # Ensure all clusters (even those never visited by any animal) are columns
    all_clusters = sorted(df['Cluster'].unique())
    for cl in all_clusters:
        if cl not in animal_props.columns:
            animal_props[cl] = 0.0

    return animal_props


def cluster_enrichment_stats(
    df: pd.DataFrame,
    exp_condition: str,
    correction: str = 'holm',
    alpha: float = 0.05,
) -> dict:
    """
    Test whether the animal‑level proportion of time in each cluster differs
    across the levels of `exp_condition`.

    Uses Kruskal–Wallis (non‑parametric one‑way ANOVA) per cluster.
    For two conditions this is equivalent to a Mann–Whitney U test.

    Parameters
    ----------
    df : pd.DataFrame
        Long‑format data with columns: 'experiment_id', 'Cluster', and `exp_condition`.
    exp_condition : str
        Column name of the factor to test (e.g. 'genotype').
    correction : str, default 'holm'
        Multiple testing correction method passed to
        `statsmodels.stats.multitest.multipletests`.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    p_dict : dict
        {cluster_id: corrected_p_value}
        Only clusters with at least two groups (conditions) are included.
    """
    # Animal‑level proportions
    animal_props = _compute_animal_proportions(df, exp_condition)

    conditions = animal_props[exp_condition].unique()
    clusters = [col for col in animal_props.columns if col != exp_condition]

    p_raw = {}
    for cl in clusters:
        # Extract proportions for each condition
        groups = [
            animal_props.loc[animal_props[exp_condition] == cond, cl].values
            for cond in conditions
        ]
        # Kruskal‑Wallis requires at least two groups with non‑zero total size
        if all(len(g) > 0 for g in groups):
            _, p = kruskal(*groups)
            p_raw[cl] = p

    if not p_raw:
        raise RuntimeError("No cluster with valid data across conditions.")

    # Correct p‑values across clusters
    tested_clusters = list(p_raw.keys())
    pvals = [p_raw[cl] for cl in tested_clusters]
    _, p_corrected, _, _ = multipletests(pvals, alpha=alpha, method=correction)

    return {cl: p_corr for cl, p_corr in zip(tested_clusters, p_corrected)}


def cluster_enrichment_stats_animal_level(
    df: pd.DataFrame,
    exp_condition: str,
    video_col: str = "video_id",
    correction: str = "holm",
    alpha: float = 0.05,
) -> dict:
    """
    Like cluster_enrichment_stats, for animal rows (see deepof.conditions.summary_to_animal_rows).

    Animals of one video are not independent, so cluster proportions are averaged per video and condition and the
    test follows the design: Wilcoxon signed-rank (two conditions) or Friedman (more) if every video contains every
    condition, Kruskal-Wallis if no video contains more than one. Mixed designs are not tested (warning, empty dict).

    Returns
    -------
    p_dict : dict
        {cluster_id: corrected_p_value}
    """
    animal_props = _compute_animal_proportions(df, exp_condition)
    clusters = [c for c in animal_props.columns if c != exp_condition]
    animal_props[video_col] = df[["experiment_id", video_col]].drop_duplicates().set_index("experiment_id")[video_col]
    per_video = animal_props.groupby([video_col, exp_condition], as_index=False)[clusters].mean()
    conditions = sorted(per_video[exp_condition].astype(str).unique())
    if len(conditions) < 2:
        return {}

    design = deepof.conditions.condition_design(per_video, conditions, key_col=video_col, condition_col=exp_condition)
    if design == "mixed":
        warnings.warn(
            "No cluster statistics: some but not all videos contain several of the compared conditions, "
            "so neither a paired nor an independent test applies."
        )
        return {}

    p_raw = {}
    for cl in clusters:
        if design == "paired":
            wide = per_video.pivot(index=video_col, columns=exp_condition, values=cl)[conditions].dropna()
            samples = [wide[c].to_numpy() for c in conditions]
            if all(np.allclose(samples[0], x) for x in samples[1:]):
                p = 1.0  # identical proportions, nothing to test
            elif len(conditions) == 2:
                p = wilcoxon(samples[0], samples[1]).pvalue
            else:
                p = friedmanchisquare(*samples).pvalue
        else:
            groups = [per_video.loc[per_video[exp_condition].astype(str) == c, cl].to_numpy() for c in conditions]
            p = kruskal(*groups).pvalue
        p_raw[cl] = 1.0 if not np.isfinite(p) else p

    tested_clusters = list(p_raw.keys())
    _, p_corrected, _, _ = multipletests([p_raw[cl] for cl in tested_clusters], alpha=alpha, method=correction)
    return {cl: p_corr for cl, p_corr in zip(tested_clusters, p_corrected)}


def chi_square_cluster_composition(df_no_outliers: pd.DataFrame, factor: str) -> None:  # pragma: no cover (suspected unused, 2026-11)
    """
    Chi-square test + Cramér's V for overall cluster × factor association,
    then per-cluster tests of in-cluster vs. out-of-cluster proportions.
    """
    print(f"\n══ Chi-square: Cluster × {factor} ══════════════════")

    # Overall
    ct = pd.crosstab(df_no_outliers['Cluster'], df_no_outliers[factor])
    chi2, p, dof, _ = chi2_contingency(ct)
    n   = ct.values.sum()
    v   = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
    print(f"  Overall  χ²={chi2:.2f}  p={p:.4g}  Cramér's V={v:.3f}")

    p_dict = {}
    for cluster in sorted(df_no_outliers['Cluster'].unique()):
        mask = df_no_outliers['Cluster'] == cluster
        ct_sub = pd.crosstab(mask, df_no_outliers[factor])
        if ct_sub.shape[0] > 1 and ct_sub.shape[1] > 1:
            chi2_c, p_c, _, _ = chi2_contingency(ct_sub)
            p_dict[cluster] = p_c
    return p_dict

#"""
def permanova_cluster_factor(  # pragma: no cover (suspected unused, 2026-11, its skbio import is commented out)
    df_no_outliers: pd.DataFrame,
    behaviour_cols: list,
    factor: str,
    n_permutations: int = 999,
) -> pd.DataFrame:
    
    #PERMANOVA testing whether behavioural centroid differs by `factor`
    #within each cluster. Returns a results DataFrame with FDR correction.
    
    results = []
    for cid in sorted(df_no_outliers['Cluster'].unique()):
        sub = df_no_outliers[df_no_outliers['Cluster'] == cid].copy()
        sub.index = sub.index.astype(str)
        if sub[factor].nunique() < 2:
            continue
        X   = sub[behaviour_cols].values
        dm  = DistanceMatrix(squareform(pdist(X, 'euclidean')), ids=list(sub.index))
        res = permanova(dm, sub.loc[list(sub.index), factor], permutations=n_permutations)
        results.append({
            'Cluster': cid, 'Factor': factor,
            'pseudo-F': res['test statistic'],
            'p-value': res['p-value'], 'n': len(sub),
        })

    df_res = pd.DataFrame(results)
    if not df_res.empty:
        _, p_fdr, _, _ = multipletests(df_res['p-value'], method='fdr_bh')
        df_res['p-value_FDR'] = p_fdr
        df_res['significant'] = p_fdr < 0.05
    print(f"\n── PERMANOVA ({factor}) ──────────────────────────────")
    print(df_res.to_string(index=False))
    return df_res
#"""

def _return_supervised_summary(
    coordinates: coordinates,
    supervised_annotations: table_dict,
    # ROI functionality
    roi_number: int = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center",
    invert_roi: bool = False,
    # Time selection parameters
    N_time_bins: int = 10,
    start_marker: str = None,
    custom_time_bins: List[List[Union[int, str]]] = None,
    hide_time_bins: List[bool] = None,
    bin_size: Union[int, str] = None,
    bin_step: Union[int, str] = None,
    samples_max=200000,
    unit_time: str = "s",
    unit_distance: str = "m",
    binary_units: str = "time",  # "time" | "fraction"
    include_continuous_behaviors: bool = True,
    save_table=True,
):
    """
    Returns summary of supervised information

    Args:
    N_time_bins (int): Number of time bins for data separation. Defaults to 24.
    custom_time_bins (List[List[Union[int,str]]]): Custom time bins array consisting of pairs of start- and stop positions given as integers or time strings. Overrides N_time_bins and bin_size/bin_step if provided.
    bin_size (Union[int,str]): If provided and custom_time_bins is None, creates bins with a fixed size. Integer inputs are interpreted as seconds, strings as 'HH:MM:SS(.ssss)'.
    bin_step (Union[int,str]): Step size between successive bins. If None and bin_size is provided, defaults to bin_size (non-overlapping fixed-size bins). If bin_step < bin_size, bins overlap.
    binary_units (str): "time" to return absolute time occupied per bin, "fraction" to return fraction-of-frames occupied per bin (denominator is always the full time bin length).
    unit_time (str): Time unit (frames, seconds, minutes, hours) to display the result in the given unit (only relevant if binary_units="time").
    unit_distance (str): Distance unit (millimeters, centimeters, meters) to display the result in the given unit
    """

    _check_enum_inputs(
        coordinates,
        start_markers=start_marker,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode=roi_mode,
        in_roi_bodyparts=in_roi_criterion,
    )

    if binary_units not in ["time", "fraction"]:
        raise ValueError('binary_units needs to be either "time" or "fraction"!')  # pragma: no cover

    latest_start = 0
    if start_marker is not None:
        start_positions_dict = coordinates.get_start_marker_values(start_marker)
        latest_start = int(max(start_positions_dict[key] for key in start_positions_dict.keys()))

    L_shortest = min(
        get_dt(supervised_annotations, key, only_metainfo=True)["num_rows"] - latest_start for key in supervised_annotations.keys()
    )

    # Prepare bin info
    custom_time_bins, hide_time_bins = deepof.visuals_utils.build_valid_multibins(
        coordinates,
        N_time_bins,
        L_shortest,
        custom_time_bins,
        hide_time_bins,
        min_bins_required=1,
        start_marker=start_marker,
        bin_size=bin_size, 
        bin_step=bin_step,
    )

    multi_bin_info = {}
    # Create bin_info objects for each custom time bin
    warned = set()
    start_times = coordinates.get_start_times(start_marker=start_marker)
    table_lengths = coordinates.get_table_lengths(tab_dict_for_binning=supervised_annotations)
    frame_weights = {}  # original frames per kept frame of each bin and experiment
    for j, (bin_start, bin_end) in enumerate(custom_time_bins):

        # create full time bins covering entire signal
        bin_info_time = _preprocess_time_bins(
            coordinates,
            bin_index=bin_start,
            bin_size=bin_end - bin_start + 1,
            start_marker=start_marker,
            samples_max=int(samples_max / len(custom_time_bins)),
            tab_dict_for_binning=supervised_annotations,
            given_in_frames=True,
            warned=warned,
            start_times=start_times,
            table_lengths=table_lengths,
            frame_weights=frame_weights.setdefault(j, {}),
        )

        # Create ROI bins
        roi_bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)
        multi_bin_info[j] = roi_bin_info

    animal_ids = coordinates._animal_ids
    frame_rate = coordinates._frame_rate

    experiment_ids = list(supervised_annotations.keys())

    for i, exp_id in enumerate(experiment_ids):

        supervised_exp = get_dt(supervised_annotations, exp_id)
        for bin in multi_bin_info.keys():

            exp_conditions = coordinates.get_exp_conditions
            if exp_conditions is not None and exp_id in exp_conditions and exp_conditions[exp_id] is not None:
                conditions = exp_conditions[exp_id].copy()
                frame_row_info = conditions.reset_index(drop=True)
            else:
                frame_row_info = pd.DataFrame(index=[0])
            frame_row_info.insert(0, "experiment_id", exp_id)
            if len(multi_bin_info) > 1:
                frame_row_info.insert(0, "bin_number", bin)

            supervised_binned = supervised_exp.iloc[multi_bin_info[bin][exp_id]["time"]]

            if roi_number is not None:
                supervised_binned = deepof.utils.get_supervised_behaviors_in_roi(
                    supervised_binned, multi_bin_info[bin][exp_id], animals_in_roi, roi_mode
                )

            supervised_binary, _ = generate_behavior_combinations(
                animal_ids, True, True, True, False, custom_behaviors=coordinates._custom_behaviors
            )

            # --- Binary behaviors: time OR fraction-of-frames in bin ---
            # NaNs (e.g. from ROI filtering) are treated as 0 occurrences.
            X_bin = supervised_binned[supervised_binary].to_numpy()
            X_bin = np.nan_to_num(X_bin, nan=0.0)
            n_true = X_bin.sum(axis=0)

            bin_len = len(supervised_binned)
            bin_len = max(bin_len, 1)  # safeguard against zero-length bins

            if binary_units == "time":
                # behaviors in requested time unit
                values = n_true * frame_weights[bin][exp_id] * TimeUnit.parse(unit_time).factor(frame_rate)
                frame_row_behavior_1 = (
                    pd.Series(values, index=supervised_binary)
                    .to_frame()
                    .T.add_suffix(f" [{unit_time}]")
                )
            else:  # binary_units == "fraction"
                # fraction-of-frames in bin (denominator is ALWAYS bin length)
                values = n_true / bin_len
                frame_row_behavior_1 = (
                    pd.Series(values, index=supervised_binary)
                    .to_frame().T
                )

            df_row = [frame_row_info, frame_row_behavior_1]

            if include_continuous_behaviors:
                if coordinates._custom_behaviors is not None:
                    all_cont_beh = CONTINUOUS_BEHAVIORS + [
                        # re-collect custom continous names to ensure nothing got misaligned
                        custom_behavior.name
                        for custom_behavior in coordinates._custom_behaviors
                        if custom_behavior.output_type
                        == deepof.annotation_utils.Behavior_output.CONTINUOUS
                    ]
                    all_cont_units = CONTINUOUS_UNITS + [
                        # collect custom continous units
                        custom_behavior.unit
                        for custom_behavior in coordinates._custom_behaviors
                        if custom_behavior.output_type
                        == deepof.annotation_utils.Behavior_output.CONTINUOUS
                    ]
                else:
                    all_cont_beh = CONTINUOUS_BEHAVIORS
                    all_cont_units = CONTINUOUS_UNITS

                for behavior, unit in zip(all_cont_beh, all_cont_units):
                    supervised_behavior, _ = deepof.visuals_utils.generate_behavior_combinations(
                        animal_ids,
                        False,
                        False,
                        False,
                        [behavior],
                        custom_behaviors=None,
                    )

                    continuous_mean, converted_unit = deepof.visuals_utils.scale_units(
                        coordinates,
                        exp_id,
                        supervised_binned[supervised_behavior].mean(),
                        unit,
                        unit_distance,
                        unit_time,
                    )
                    continuous_mean = (
                        continuous_mean.to_frame()
                        .T.add_suffix("_mean " + f"[{converted_unit}]")
                    )

                    continuous_std, converted_unit = deepof.visuals_utils.scale_units(
                        coordinates,
                        exp_id,
                        supervised_binned[supervised_behavior].std(),
                        unit,
                        unit_distance,
                        unit_time,
                    )
                    continuous_std = (
                        continuous_std.to_frame()
                        .T.add_suffix("_std " + f"[{converted_unit}]")
                    )

                    df_row = df_row + [continuous_mean, continuous_std]

            df_row = pd.concat(df_row, axis=1)

            if bin == 0 and i == 0:
                df = df_row
            else:
                df = pd.concat([df, df_row], ignore_index=True)

    if save_table:
        out_path = os.path.join(
            coordinates._project_path, coordinates._project_name, "./Out_tables"
        )
        if not os.path.exists(out_path):
            os.mkdir(out_path)
        df.to_csv(
            # time-stamped, so that previous summaries are kept
            path_or_buf=os.path.join(out_path, f"supervised_summary_{calendar.timegm(time.gmtime())}.csv"),
            sep=",",
            na_rep="",
        )
    return df


def _animal_level_condition_tests(
    enrichment: pd.DataFrame,
    test: str,
    behaviors: list,
    x_col: str = "cluster",
    key_col: str = "exp_id",
    condition_col: str = "exp condition",
    value_col: str = "time on cluster",
):
    """Pairs and raw p-values for enrichment data with animal-level conditions.

    Animals of one video are not independent, so the test depends on how two condition groups relate: a paired
    Wilcoxon signed-rank test (paired by video) if both groups come from the same videos, the given test if they come
    from different videos. Partly shared groups fit neither test and are skipped with a warning.

    Args:
        enrichment (pd.DataFrame): Long table with x_col, key_col, condition_col and value_col.
        test (str): statannotations test for independent groups.
        behaviors (list): Values of x_col to test (behaviors, or time bins).

    Returns:
        pairs (list): [((behavior, condition_a), (behavior, condition_b)), ...] as used by statannotations.
        pvalues (list): raw p-values, one per pair.
    """
    from statannotations.stats.test import apply_test

    pairs, pvalues, skipped = [], [], []
    for behavior in behaviors:
        sub = enrichment[enrichment[x_col] == behavior].dropna(subset=[condition_col, value_col])
        conditions = sorted(sub[condition_col].astype(str).unique())
        for cond_a, cond_b in itertools.combinations(conditions, 2):
            group_a = sub[sub[condition_col].astype(str) == cond_a].set_index(key_col)[value_col]
            group_b = sub[sub[condition_col].astype(str) == cond_b].set_index(key_col)[value_col]
            design = deepof.conditions.comparison_design(sub.astype({condition_col: str}), cond_a, cond_b, key_col, condition_col)
            if design == "paired":
                group_b = group_b.reindex(group_a.index)
                if np.allclose(group_a.values, group_b.values):
                    pvalue = 1.0  # identical by construction (e.g. pair_policy="both"), nothing to test
                else:
                    pvalue = apply_test(group_a.values, group_b.values, "Wilcoxon").pvalue
            elif design == "independent":
                pvalue = apply_test(group_a.values, group_b.values, test).pvalue
            else:
                skipped.append(f"{behavior}: {cond_a} vs {cond_b}")
                continue
            pairs.append(((behavior, cond_a), (behavior, cond_b)))
            pvalues.append(pvalue)

    if skipped:
        warnings.warn(
            "No statistics for comparisons in which some but not all videos contain both conditions (neither a paired "
            "nor an independent test applies): " + "; ".join(skipped)
        )
    return pairs, pvalues
