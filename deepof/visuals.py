"""General plotting functions for the deepof package."""
# @author lucasmiranda42 and NoCreativeIdeaForGoodUsername
# encoding: utf-8
# module deepof

import calendar
import copy
import os
import re
import time
import warnings
from collections import defaultdict
from collections.abc import Sequence
from itertools import chain, combinations, product
from typing import Any, List, NewType, Union, Optional
from tqdm import tqdm

import matplotlib.lines
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from natsort import os_sorted
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.signal import savgol_filter
from sklearn.metrics import confusion_matrix
from statannotations.Annotator import Annotator

import deepof.conditions
import deepof.export_video
import deepof.post_hoc
import deepof.utils
from deepof.data_loading import get_dt, _suppress_warning
from deepof.config import ROI_COLORS, ARENA_COLOR, CONTINUOUS_BEHAVIORS, CONTINUOUS_UNITS, DistanceUnit, TimeUnit, PROGRESS_BAR_FIXED_WIDTH
from deepof.export_video import (
    VideoExportConfig,   
    output_annotated_video,
    output_videos_per_cluster, 
)
from deepof.utils import (
    get_supervised_behaviors_in_roi,
    get_unsupervised_behaviors_in_roi,
    get_behavior_frames_in_roi,
    seconds_to_time,
    time_to_seconds,
)
from deepof.visuals_utils import (
    _check_enum_inputs,
    plot_arena,
    heatmap,
    _preprocess_time_bins,
    _filter_embeddings,
    _process_animation_data,
    _get_polygon_coords,
    _scatter_embeddings,
    get_behavior_colors,
    _apply_rois_to_bin_info,
    BGR_to_hex,
    _preprocess_transitions,
    calculate_FSTTC,
    calculate_simple_association,
)
import deepof.visuals_utils

# DEFINE CUSTOM ANNOTATED TYPES #
project = NewType("deepof_project", Any)
coordinates = NewType("deepof_coordinates", Any)
table_dict = NewType("deepof_table_dict", Any)

# activate warnings
warnings.simplefilter("always", UserWarning)

# PLOTTING FUNCTIONS #


# noinspection PyTypeChecker
def plot_heatmaps(
    coordinates: coordinates,
    bodyparts: list,
    center: str = "arena",
    align: str = None,
    exp_condition: str = None,
    condition_value: str = None,
    experiment_id: int = "average",
    # Time selection paramaters
    bin_size: Union[int, str] = None,
    bin_index: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max: int = 20000,
    # ROI functionality
    roi_number: Union[int, List[int]] = None,
    animals_in_roi: list = None,
    display_rois: bool = True,
    in_roi_criterion: str = "Center",
    invert_roi: bool = False,
    # Others
    display_arena: bool = True,
    xlim: float = None,
    ylim: float = None,
    extrapolate_heatmap: bool = True,
    save: bool = False,
    dpi: int = 100,
    ax: Any = None,
    show: bool = True,
    **kwargs,
) -> plt.figure:  # pragma: no cover
    """Plot heatmaps of the specified body parts (bodyparts) of the specified animal (i).

    Args:
        coordinates (coordinates): deepof Coordinates object.
        bodyparts (list): list of body parts to plot.
        center (str): Name of the body part to which the positions will be centered. If false, the raw data is returned; if 'arena' (default), coordinates are centered in the pitch.
        align (str): Selects the body part to which later processes will align the frames with (see preprocess in table_dict documentation).
        exp_condition (str): Experimental condition to plot base filters on.
        condition_value (str): Experimental condition value to plot. If available, it filters the experiments to keep only those whose condition value matches the given string in the provided exp_condition. With animal-level conditions, only the animals with this value are kept, and body parts can be given without animal prefix ("Center") to pool them over these animals.
        experiment_id (str): Name of the experiment to display. When given as "average" positiosn of all animals are averaged.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored. Note: providing precomputed bins with gaps will result in an incorrect time vector depiction.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse                  
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
        display_rois (bool): Display the active ROI, if a ROI was selected. Defaults to True.              
        display_arena (bool): whether to plot a dashed line with an overlying arena perimeter. Defaults to True.
        xlim (float): x-axis limits.
        ylim (float): y-axis limits.
        extrapolate_heatmap (bool): show full heatmap including extrapolated parts (default=True)
        save (str):  if provided, the figure is saved to the specified path.
        dpi (int): resolution of the figure.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, a new figure will be created.
        show (bool): whether to show the created figure. If False, returns al axes.
        kwargs: additional arguments to pass to the seaborn kdeplot function.

    Returns:
        heatmaps (plt.figure): figure with the specified characteristics

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        origin="plot_heatmaps",
        bodyparts=bodyparts,
        center=center,
        animals_in_roi=animals_in_roi,
        experiment_ids=experiment_id,
        start_markers=start_marker,
        exp_condition=exp_condition,
        condition_values=[condition_value],
        roi_number=roi_number,
    )
    if isinstance(bodyparts,str):
        bodyparts=[bodyparts]

    coords = coordinates.get_coords(center=center, align=align, return_path=False, roi_number=roi_number, in_roi_criterion=in_roi_criterion, invert_roi=invert_roi, animals_in_roi=animals_in_roi)

    # With animal-level conditions, keep the animals (not videos) with the requested condition value
    matching_animals = None
    if (
        exp_condition is not None and condition_value is not None
        and coordinates.get_animal_conditions is not None
        and condition_value in coordinates.get_condition_values(exp_condition, level="animal")
    ):
        matching_animals = deepof.conditions.animals_with_condition(
            coordinates.get_animal_conditions, exp_condition, condition_value
        )
        coords = coords.filter_videos([k for k in coords.keys() if k in matching_animals])
    #only keep requested experiment conditions
    elif exp_condition is not None and condition_value is not None:
        coords = coords.filter_videos(
            [
                k
                for k, v in coordinates.get_exp_conditions.items()
                if v[exp_condition].values.astype(str) == condition_value
            ]
        )

    # preprocess information given for time binning
    e_id=None
    if not experiment_id=="average":
        e_id=experiment_id
    bin_info_time = _preprocess_time_bins(
        coordinates, bin_size, bin_index, experiment_id=e_id, precomputed_bins=precomputed_bins, start_marker=start_marker, samples_max=samples_max
    )

    if not center:  # pragma: no cover
        warnings.warn(
            "\033[38;5;208mWarning! Heatmaps look better if you center the data\033[0m"
        )

    # Add experimental conditions to title, if provided
    title_suffix = experiment_id
    if coordinates.get_exp_conditions is not None and exp_condition is None:
        title_suffix += f" - all"

    elif exp_condition is not None:
        title_suffix += f" - {condition_value}"

    if experiment_id != "average":
        coords = coords.filter_videos([experiment_id])

    # for all tables in coords:
    # read tables one by one
    # and cut them in shape according to time bins
    sampled_tabs = []
    for key in coords.keys():

        #load table if not already loaded
        tab = get_dt(coords, key)  
        
        #cut slice from table
        tab=tab.iloc[bin_info_time[key]]
        if matching_animals is not None:
            # only the animals with the condition value; unprefixed body parts are pooled over them
            tab = deepof.conditions.select_animal_rows(tab, bodyparts, matching_animals[key], coordinates._animal_ids)

        #append table
        sampled_tabs.append(tab)

    #concatenate table samples into one table for processing
    coords = pd.concat([val for val in sampled_tabs], axis=0).reset_index(
        drop=True
    )

    heatmaps = heatmap(
        coords,
        bodyparts,
        xlim=xlim,
        ylim=ylim,
        title=title_suffix,
        extrapolate_heatmap=extrapolate_heatmap,
        save=save,
        dpi=dpi,
        ax=ax,
        **kwargs,
    )
    
    if display_arena:
        for hmap in heatmaps.ravel():
            plot_arena(coordinates, center, "#ec5628", hmap, experiment_id)

    if coordinates._roi_dicts is not None and roi_number is not None and display_rois:
        roi_numbers = roi_number if isinstance(roi_number, (list, tuple)) else [roi_number]
        for hmap in heatmaps.ravel():
            for r in roi_numbers:
                color = BGR_to_hex(ROI_COLORS[(r - 1) % len(ROI_COLORS)])
                plot_arena(coordinates, center, color, hmap, experiment_id, r)

    if not ax:
        plt.gca().invert_yaxis()
    else:
        ax.invert_yaxis()

    if show:
        plt.show()
    else:
        return heatmaps


def plot_gantt(
    coordinates: project,
    instance_id: str,
    supervised_annotations: table_dict = None,
    soft_counts: table_dict = None,
    # Time selection parameters
    bin_index: Union[int, str] = None,
    bin_size: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max=20000,
    # ROI functionality
    roi_number: Union[int, List[int]] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center",
    # Visualization parameters
    additional_checkpoints: pd.DataFrame = None,
    signal_overlay: pd.Series = None,
    instances_to_plot: list = None,
    ax: Any = None,
    save: bool = False,
):
    """Return a scatter plot of the passed projection. Allows for temporal and quality filtering, animal aggregation, and changepoint detection size visualization.

    Args:
        coordinates (project): deepOF project where the data is stored.
        instance_id (str): Name of the instance to display (can either be an experiment or a behavior).
        supervised_annotations (table_dict): table dict with supervised annotations per video. new figure will be created.      
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        bin_size (Union[int,str]): bin size for time filtering.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored. Note: providing precomputed bins with gaps will result in an incorrect time vector depiction.
        start_marker (str): name of start marker to be used for binning. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse                  
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI)
        additional_checkpoints (pd.DataFrame): table with additional checkpoints to plot.
        signal_overlay (pd.Series): overlays a continuous signal with all selected behaviors. None by default.
        instances_to_plot (list): list of either behaviors or experiments to plot. If instance_id is an experiment this needs to be a list of behaviors and vice versa. If None, all options are plotted.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """

    #Check if inputs correspond to behavior or experiment subtypes, then call respective gantt function
    if instance_id in list(coordinates._tables.keys()):

        _plot_experiment_gantt(
        coordinates=coordinates,
        experiment_id=instance_id,
        # Time selection parameters
        bin_index=bin_index,
        bin_size=bin_size,
        precomputed_bins=precomputed_bins,
        start_marker=start_marker,
        samples_max=samples_max,
        # Visualization parameters
        soft_counts=soft_counts,
        supervised_annotations=supervised_annotations,
        roi_number=roi_number,
        in_roi_criterion = in_roi_criterion,
        additional_checkpoints=additional_checkpoints,
        signal_overlay=signal_overlay,
        behaviors_to_plot=instances_to_plot,
        animals_in_roi = animals_in_roi,
        roi_mode = roi_mode,
        ax=ax,
        save=save)

    else:

        _plot_behavior_gantt(
        coordinates=coordinates,
        behavior_id=instance_id,
        # Time selection parameters
        bin_index=bin_index,
        bin_size=bin_size,
        precomputed_bins=precomputed_bins,
        start_marker=start_marker,
        samples_max=samples_max,
        # Visualization parameters
        soft_counts=soft_counts,
        supervised_annotations=supervised_annotations,
        roi_number=roi_number,
        in_roi_criterion = in_roi_criterion,
        additional_checkpoints=additional_checkpoints,
        signal_overlay=signal_overlay,
        experiments_to_plot=instances_to_plot,
        animals_in_roi = animals_in_roi,
        roi_mode = roi_mode,
        ax=ax,
        save=save)



def _plot_experiment_gantt(
    coordinates: project,
    experiment_id: str,
    # Time selection parameters
    bin_index: Union[int, str] = None,
    bin_size: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max=20000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Visualization parameters
    soft_counts: table_dict = None,
    supervised_annotations: table_dict = None,
    additional_checkpoints: pd.DataFrame = None,
    signal_overlay: pd.Series = None,
    behaviors_to_plot: list = None,
    ax: Any = None,
    save: bool = False,
):
    """Return a scatter plot of the passed projection. Allows for temporal and quality filtering, animal aggregation, and changepoint detection size visualization.

    Args:
        coordinates (project): deepOF project where the data is stored.
        experiment_id (str): Either name of the experiment to display or of a behavior.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        bin_size (Union[int,str]): bin size for time filtering.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored. Note: providing precomputed bins with gaps will result in an incorrect time vector depiction.
        start_marker (str): name of start marker to be used for binning. Defaults to None, which leads to all signals starting at the actual 0.       
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI)
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse           
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        supervised_annotations (table_dict): table dict with supervised annotations per video. new figure will be created.
        additional_checkpoints (pd.DataFrame): table with additional checkpoints to plot.
        signal_overlay (pd.Series): overlays a continuous signal with all selected behaviors. None by default.
        behaviors_to_plot (list): list of behaviors to plot.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        experiment_ids=experiment_id,
        start_markers=start_marker,
        behaviors=behaviors_to_plot,
        animals_in_roi = animals_in_roi,
        roi_number=roi_number,
        roi_mode = roi_mode,
        in_roi_bodyparts=in_roi_criterion,
    )
    if isinstance(behaviors_to_plot, str):
        behaviors_to_plot=[behaviors_to_plot]
    if  behaviors_to_plot is not None and all([behavior_to_plot in coordinates._animal_ids for behavior_to_plot in behaviors_to_plot]) and len(np.unique(behaviors_to_plot))==len(behaviors_to_plot):
        behaviors_to_plot, _ = deepof.visuals_utils.generate_behavior_combinations(behaviors_to_plot, custom_behaviors=coordinates._custom_behaviors)


    if animals_in_roi is None or roi_mode == "behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animals_in_roi is only relevant if a ROI was selected!\033[0m'
        )


    # set active axes if provided
    if ax:
        plt.sca(ax)

    # Determine plot type and length of the whole dataset
    if soft_counts is None and supervised_annotations is not None:
        plot_type = "supervised"
        #get entire supervised behavior data or only the data from a specific ROI
        data_frame=get_dt(supervised_annotations,experiment_id)
       
        # preprocess information given for time binning
        bin_info_time = _preprocess_time_bins(
        coordinates, 
        bin_size, 
        bin_index, 
        precomputed_bins=precomputed_bins, 
        experiment_id=experiment_id, 
        start_marker=start_marker,
        tab_dict_for_binning=supervised_annotations, 
        samples_max=samples_max,
        )
    elif soft_counts is not None and supervised_annotations is None:
        plot_type = "unsupervised"

        data_frame=get_dt(soft_counts,experiment_id)

        # preprocess information given for time binning
        bin_info_time = _preprocess_time_bins(
        coordinates, 
        bin_size, 
        bin_index, 
        precomputed_bins=precomputed_bins, 
        experiment_id=experiment_id, 
        start_marker=start_marker,
        tab_dict_for_binning=soft_counts, 
        samples_max=samples_max,
        )
    else:
        plot_type = "mixed"
        raise NotImplementedError(
            "This function currently only accepts either supervised or unsupervised annotations as inputs, not both at the same time!"
        )
    
    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)

    # get indices to be plotted
    bin_indices=bin_info[experiment_id]["time"]

    # set behavior ids
    if plot_type == "unsupervised":
        hard_counts = np.array([row.argmax() if not np.isnan(row).any() else -1 for row in data_frame])
        behavior_ids = [f"Cluster {str(k)}" for k in range(0, hard_counts.max() + 1)]
    elif plot_type == "supervised":
        behavior_ids = [
            col
            for col in data_frame.columns
            if not col.endswith(tuple(CONTINUOUS_BEHAVIORS+coordinates._custom_continuous_behavior_names))
        ]

    # only keep valid ids
    if behaviors_to_plot is not None:
        behaviors_to_plot = np.unique(behaviors_to_plot)
        behaviors_to_plot = [
            behaviors_to_plot[k]
            for k in range(0, len(behaviors_to_plot))
            if behaviors_to_plot[k] in behavior_ids
        ]
        # sort behaviors_to_plot to occur in the same order as in behavior_indices
        behavior_indices = {b: i for i, b in enumerate(behavior_ids)}
        behaviors_to_plot = sorted(
            behaviors_to_plot, key=lambda b: behavior_indices.get(b, float("inf"))
        )
    else:
        behaviors_to_plot = behavior_ids

    # set gantt matrix
    n_base_features = len(behavior_ids)
    n_features = len(behaviors_to_plot)
    gantt = np.zeros([len(behaviors_to_plot), len(bin_indices)])

    # If available, add additional checkpoints to the Gantt matrix
    if additional_checkpoints is not None:
        additional_checkpoints = additional_checkpoints.iloc[:, bin_indices]
        if roi_number is not None:
            # ROI filter wit hgeneral approach
            additional_checkpoints = get_unsupervised_behaviors_in_roi(additional_checkpoints.transpose(), bin_info[experiment_id], animals_in_roi).transpose()
        if behaviors_to_plot is not None:
            gantt = np.concatenate([gantt, additional_checkpoints], axis=0)

    # set colors with number of available features to keep color consitent if only a subset is selected
    colors = get_behavior_colors(behaviors_to_plot, coordinates._animal_ids, coordinates._custom_behaviors)

    # apply time and roi bins to data 
    if plot_type == "unsupervised":
        time_binned = hard_counts[bin_indices]
        if roi_number is not None:
            time_binned = get_unsupervised_behaviors_in_roi(time_binned, bin_info[experiment_id], animals_in_roi)
            #reset function warning
            get_unsupervised_behaviors_in_roi._warning_issued = False

    
    elif plot_type == "supervised":
        supervised_binned = data_frame.iloc[bin_indices]
        if roi_number is not None:
            supervised_binned=get_supervised_behaviors_in_roi(supervised_binned, bin_info[experiment_id], animals_in_roi, roi_mode)


    # Iterate over features and plot
    rows = 0
    for feature in range(n_base_features):

        # skip if feature is not selected for plotting
        if behavior_ids[feature] not in behaviors_to_plot:
            continue

        # fill gantt row
        if plot_type == "unsupervised":
            gantt[rows] = time_binned == feature
        elif plot_type == "supervised":
            gantt[rows] = supervised_binned[behavior_ids[feature]]

        gantt[rows][gantt[rows]>0]+=rows

        rows+=1

    gantt_plotter(
        coordinates=coordinates,
        gantt_matrix=gantt,
        plot_type=plot_type,
        instance_id=experiment_id,
        n_available_instances=n_base_features,
        instances_to_plot=behaviors_to_plot,
        colors=colors,
        behavior_mode=False,
        bin_info=bin_info,
        bin_indices=bin_indices,
        additional_checkpoints=additional_checkpoints,
        signal_overlay=signal_overlay,
        ax=ax,
        save=save,
    )


def _plot_behavior_gantt(
    coordinates: project,
    behavior_id: str,
    # Time selection parameters
    bin_index: Union[int, str] = None,
    bin_size: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max=20000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Visualization parameters
    soft_counts: table_dict = None,
    supervised_annotations: table_dict = None,
    additional_checkpoints: pd.DataFrame = None,
    signal_overlay: pd.Series = None,
    experiments_to_plot: list = None,
    ax: Any = None,
    save: bool = False,
):
    """Return a scatter plot of the passed projection. Allows for temporal and quality filtering, animal aggregation, and changepoint detection size visualization.

    Args:
        coordinates (project): deepOF project where the data is stored.
        behavior_id (str): Name of the behavior to display.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        bin_size (Union[int,str]): bin size for time filtering.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored. Note: providing precomputed bins with gaps will result in an incorrect time vector depiction.
        start_marker (str): name of start marker to be used for binning. Defaults to None, which leads to all signals starting at the actual 0.       
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded 
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)        
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse          
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        supervised_annotations (table_dict): table dict with supervised annotations per video. new figure will be created.
        additional_checkpoints (pd.DataFrame): table with additional checkpoints to plot.
        signal_overlay (pd.Series): overlays a continuous signal with all selected behaviors. None by default.
        experiments_to_plot (list): list of experiments to plot. If None, all experiments are plotted.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """

    # extra check for special situation
    if any([behavior_to_plot in coordinates._animal_ids for behavior_to_plot in [behavior_id]]):
        raise ValueError(
            f'Invalid value "{behavior_id}". The Gantt plot can only compare one behavior accross conditions in behavior mode!'
        )
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        behaviors=behavior_id,
        experiment_ids=experiments_to_plot,
        start_markers=start_marker,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode = roi_mode,
        in_roi_bodyparts=in_roi_criterion,
    )

    if animals_in_roi is None or roi_mode == "behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animals_in_roi is only relevant if a ROI was selected!\033[0m'
        )

    # set active axes if provided
    if ax:
        plt.sca(ax)

    # Determine plot type and length of the whole dataset
    if soft_counts is None and supervised_annotations is not None:
        plot_type = "supervised"
        all_experiments=list(supervised_annotations.keys())
        
        # preprocess information given for time binning
        bin_info_time = _preprocess_time_bins(
        coordinates, 
        bin_size, 
        bin_index, 
        start_marker=start_marker,
        precomputed_bins=precomputed_bins, 
        tab_dict_for_binning=supervised_annotations, 
        samples_max=samples_max,
        )
    elif soft_counts is not None and supervised_annotations is None:
        plot_type = "unsupervised"
        all_experiments=list(soft_counts.keys())

        # preprocess information given for time binning
        bin_info_time = _preprocess_time_bins(
        coordinates, 
        bin_size, 
        bin_index, 
        start_marker=start_marker,
        precomputed_bins=precomputed_bins, 
        tab_dict_for_binning=soft_counts, 
        samples_max=samples_max,
        )
    else:
        plot_type = "mixed"
        raise NotImplementedError(
            "This function currently only accepts either supervised or unsupervised annotations as inputs, not both at the same time!"
        )

    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)

    # only keep valid experiments
    if experiments_to_plot is not None:
        experiments_to_plot = np.unique(experiments_to_plot)
        experiments_to_plot = [
            experiments_to_plot[k]
            for k in range(0, len(experiments_to_plot))
            if experiments_to_plot[k] in all_experiments
        ]
    else:
        experiments_to_plot = all_experiments

    # get bin_indices for plot visualization. 0 is either at true 0 or, if a start_marker is given, at the start_marker
    first_key=list(bin_info.keys())[0]
    start_frame=0
    if start_marker is not None:
        start_frame=(np.round(time_to_seconds(coordinates.get_start_markers[first_key][start_marker].iloc[0])*coordinates._frame_rate)).astype(int)
    bin_indices=bin_info[first_key]['time']-start_frame 

    # set gantt matrix
    n_available_experiments = len(all_experiments)
    gantt = np.zeros([len(experiments_to_plot), len(bin_indices)])

    # If available, add additional checkpoints to the Gantt matrix
    if additional_checkpoints is not None:
        additional_checkpoints = additional_checkpoints.iloc[:, bin_indices]
        if roi_number is not None:
            # ROI filter wit hgeneral approach
            additional_checkpoints = get_unsupervised_behaviors_in_roi(additional_checkpoints.transpose(), bin_info[all_experiments[0]], animals_in_roi).transpose()
        if experiments_to_plot is not None:
            gantt = np.concatenate([gantt, additional_checkpoints], axis=0)

    # set colors with number of available features to keep color consitent if only a subset is selected
    colors = list(
        np.tile(
            list(sns.color_palette("tab20").as_hex()),
            int(np.ceil(n_available_experiments / 20)),
        )
    )

    # Iterate over experiments and plot
    rows = 0
    for exp_id in range(n_available_experiments):

        exp_key=all_experiments[exp_id]
        # skip if feature is not selected for plotting
        if exp_key not in experiments_to_plot:
            continue

        # fill gantt row
        if plot_type == "unsupervised":

            hard_counts = get_dt(soft_counts,exp_key).argmax(axis=1)
            cluster_no = int(re.search(r'\d+', behavior_id).group()) if re.search(r'\d+', behavior_id) else None
            time_binned = hard_counts[bin_info[exp_key]['time']]
            if roi_number is not None:
                time_binned = get_unsupervised_behaviors_in_roi(time_binned, bin_info[exp_key], animals_in_roi)
            gantt[rows] = time_binned == cluster_no

        elif plot_type == "supervised":

            supervised_binned = pd.DataFrame(get_dt(supervised_annotations,exp_key)[behavior_id].iloc[bin_info[exp_key]['time']])
            if roi_number is not None:
                supervised_binned=get_supervised_behaviors_in_roi(supervised_binned, bin_info[exp_key], animals_in_roi, roi_mode)
            gantt[rows] = supervised_binned[behavior_id]

        gantt[rows][gantt[rows]>0]+=rows
        
        rows += 1
    
    #reset function warning
    get_unsupervised_behaviors_in_roi._warning_issued = False

    gantt_plotter(
        coordinates=coordinates,
        gantt_matrix=gantt,
        plot_type=plot_type,
        instance_id=behavior_id,
        n_available_instances=n_available_experiments,
        instances_to_plot=experiments_to_plot,
        colors=colors,
        behavior_mode=True,
        bin_info=bin_info,
        bin_indices=bin_indices,
        additional_checkpoints=additional_checkpoints,
        signal_overlay=signal_overlay,
        ax=ax,
        save=save,
    )

    
def gantt_plotter(
    coordinates: project,
    gantt_matrix: np.ndarray,
    plot_type: str,
    instance_id: str,
    n_available_instances: int, 
    instances_to_plot: list,
    colors: list,
    behavior_mode: bool,
    # Time selection parameters
    bin_info: dict,
    bin_indices: (np.ndarray),
    additional_checkpoints: pd.DataFrame = None,
    signal_overlay: pd.Series = None,
    ax: Any = None,
    save: bool = False,
):
    """Draw a Gantt chart of behavior occurrences over time, for one experiment (one row per behavior) or one behavior (one row per experiment).

    Args:
        coordinates (project): deepOF project where the data is stored.
        gantt_matrix (np.ndarray): 2D integer matrix denoting time sections with present or absent behavior
        plot_type (str): type of plot, either "supervised" or "unsupervised"
        instance_id (str): Name of the experiment or behavior to display.
        n_available_instances (int): number of all possibly available instances (may be behaviors or experiments)
        instances_to_plot (list): selected instances for plotting as a list (may be behaviors or experiments)
        colors (list): list of color hexcodes for plotting
        behavior_mode (bool): True if one behavior is shown across experiments (one row per experiment), False if one experiment is shown with one row per behavior.
        bin_info (dict): A dictionary containing start and end positions or indices of all sections for given embeddings and ROIs
        bin_indices (np.ndarray): indices to plot
        additional_checkpoints (pd.DataFrame): table with additional checkpoints to plot.
        signal_overlay (pd.Series): overlays a continuous signal with all selected behaviors. None by default.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """ 

    #only add "white" as base color if there are frames with no behaviors
    gantt_matrix[np.isnan(gantt_matrix)] = 0
    if (gantt_matrix==0).any():
        colors=colors=['#FFFFFF'] + colors
    
    colors = [color for color in colors if color is not None]

    N_colors=0
    if np.isnan(gantt_matrix).all():
        warning_message = (
                "\033[38;5;208m\n"  # Set text color to orange
                f"Warning! Your selected section for Gantt plotting contains only NaNs!\n"
                f"This can happen if you select a ROI that no mouse entered in the given time interval.\n"
                f"\"Missing\" behavior is not defined for ROIs since it only denotes if a mouse was tracked."
                "\033[0m"  # Reset text color
            )
        warnings.warn(warning_message)
    else:
        N_colors=int(np.nanmax(gantt_matrix))
    #col_indices=col_indices[np.invert(np.isnan(col_indices))].astype(int)
    #N_colors=len(col_indices)
    
    sns.heatmap(
        data=gantt_matrix,
        cbar=False,
        cmap=ListedColormap(colors[0:N_colors+1], name="deepof", N=N_colors+1),
        ax=ax,
    )

    n_instances=len(instances_to_plot)

    rows = 0
    for exp_id, color in zip(range(n_available_instances), colors):

        # overlay lineplot with normalized signal
        if signal_overlay is not None:
            standard_signal = (signal_overlay - signal_overlay.min()) / (
                signal_overlay.max() - signal_overlay.min()
            )
            # mirror on x axis as it get's mirrored again during plotting
            standard_signal=-(standard_signal-1)
            # if behaviors are plotted, that means the experiment ids are in the rows, so signals have to be cut individually per row based on the bin
            if behavior_mode:
                plt.plot(
                    signal_overlay.index[0 : len(bin_info[instances_to_plot[exp_id]]['time'])],
                    standard_signal[bin_info[instances_to_plot[exp_id]]['time']] + rows,
                    color="black",
                )
            # if experiments are plotted, behaviors are the rows, so the entire plot is from the same experiment.
            else:
                plt.plot(
                    signal_overlay.index[0 : len(bin_info[instance_id]['time'])],
                    standard_signal[bin_info[instance_id]['time']] + rows,
                    color="black",
                )



        rows += 1
    
    for k in range(gantt_matrix.shape[0]):
        # plot line for axis to separate between features
        plt.axhline(y=k, color="k", linewidth=0.5)


    # Iterate over additional checkpoints and plot
    if additional_checkpoints is not None:
        gantt_cp = gantt_matrix.copy()
        gantt_cp[
            [i for i in range(gantt_matrix.shape[0]) if i < n_instances]
        ] = np.nan
        if (gantt_cp>1).any():
            warning_message = (
                "\033[38;5;208m\n"  # Set text color to orange
                "Warning! \"additional_checkpoints\" assumes binary data, your input data exceeds values of 1 and was capped at it (<=0.001 = 0, >0.001=1)!"
                "\033[0m"  # Reset text color
            )
            warnings.warn(warning_message)

        gantt_cp[gantt_cp>0.001]=1
        gantt_cp[gantt_cp<=0.001]=0
        for checkpoint in range(additional_checkpoints.shape[0]):
            plt.axhline(y=n_instances + checkpoint, color="k", linewidth=0.5)

        sns.heatmap(
            data=gantt_cp,
            cbar=False,
            cmap=LinearSegmentedColormap.from_list(
                "deepof", ["white", "black"], N=2
            ),
            ax=ax,
        )

    # set x-ticks
    plt.xticks([])
    if coordinates._frame_rate is not None:
        N_x_ticks = int(plt.gcf().get_size_inches()[1] * 1.25)
        if ax:
            bbox = ax.get_window_extent().transformed(
                plt.gcf().dpi_scale_trans.inverted()
            )
            N_x_ticks = int(bbox.width * 1.25)
        plt.xticks(
            np.linspace(0, len(bin_indices), N_x_ticks),
            [
                seconds_to_time(t)
                for t in np.round(
                    np.linspace(
                        np.min(bin_indices) / coordinates._frame_rate,
                        np.max(bin_indices) / coordinates._frame_rate,
                        N_x_ticks,
                    )
                )
            ],
            rotation=0,
        )
        if np.max(np.diff(bin_indices))>1:
            warning_message = (
                "\033[38;5;208m\n"  # Set text color to orange
                "Warning! Since the provided time bins contain gaps, the time range below may be incorrectly displayed!"
                "\033[0m"  # Reset text color
            )
            warnings.warn(warning_message)

    # set y-ticks
    # set y-ticks
    plt.yticks(
        np.array(range(gantt_matrix.shape[0])) + 0.5,
        # Concatenate cluster IDs and checkpoint names if they exist
        np.concatenate(
            [
                instances_to_plot,
                np.array(additional_checkpoints.index)
                if additional_checkpoints is not None
                else [],
            ]
        ),
        rotation=0,
        fontsize=10,
    )

    # plot stuff
    plt.axhline(y=0, color="k", linewidth=1)
    plt.axhline(y=gantt_matrix.shape[0], color="k", linewidth=2)
    plt.axvline(x=0, color="k", linewidth=1)
    plt.axvline(x=gantt_matrix.shape[1], color="k", linewidth=2)
    plt.xlabel("Time", fontsize=10)
    if coordinates._frame_rate is not None:
        plt.xlabel("Time in HH:MM:SS", fontsize=10)
    plt.ylabel(("Cluster" if plot_type == "unsupervised" else ""), fontsize=10)

    # save figure
    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_gantt{}_type={}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    plot_type,
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    title = "deepOF - Gantt chart of {} behaviors - {}".format(plot_type, instance_id)
    if ax is not None:
        ax.set_title(title, fontsize=8)
    else:
        plt.title(title, fontsize=8)
        plt.tight_layout()
        plt.show()


def plot_enrichment(
    coordinates: coordinates,
    embeddings: table_dict = None,
    soft_counts: table_dict = None,
    supervised_annotations: table_dict = None,
    # Time selection parameters
    bin_index: Union[int, str] = None,
    bin_size: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max: int =100000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise", 
    in_roi_criterion: str = "Center",
    invert_roi: bool = False, 
    # Visualization parameters
    behaviors: list = None,
    polar_depiction: bool = False,
    plot_speed: bool = False,
    add_stats: str = "Mann-Whitney",
    hide_nonsignificant: bool = False,
    exp_condition: str = None,
    exp_condition_order: list = None,
    pair_policy: str = "composition",
    normalize: bool = False,
    verbose: bool = False,
    unit_time: str = "s",
    unit_distance: str = "m",
    ax: Any = None,
    save: bool = False,
):
    """Violin plots per cluster per condition.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        embeddings (table_dict): table dict with neural embeddings per animal experiment across time.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        supervised_annotations (table_dict): table dict with supervised annotations per animal experiment across time.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        bin_size (Union[int,str]): bin size for time filtering.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.     
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded        
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse          
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        behaviors (list): Behaviors to plot. If none is given, all are plotted. Note that only plotted behaviors will be included in the statistics.
        polar_depiction (bool): if True, display as polar plot.
        plot_speed (bool): if supervised annotations are provided, display only speed. Useful to visualize speed.
        add_stats (str): test to use. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.        
        hide_nonsignificant (bool): If True, only significant comparisons (after the multiple testing correction) are labeled. Defaults to False.
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.
        exp_condition_order (list): Order in which to plot experimental conditions. If None (default), the order is determined by the order of the keys in the table dict.
        pair_policy (str): Only for supervised annotations with animal-level conditions, where every behavior is attributed to the condition of the animal(s) involved. Sets how undirected pair behaviors (e.g. nose2nose) are handled: "composition" (default, the pair's combination of conditions, e.g. "control+stressed"), "both" (counted for each animal; identical values, so no statistics) or "exclude_mixed" (only pairs sharing a condition). Directed pair behaviors always count for the actor.
        normalize (bool): whether to represent time fractions or actual time in seconds on the y axis.
        verbose (bool): if True, prints test results and p-value cutoffs. False by default.
        unit_time (str): Time unit (frames, seconds, minutes, hours) to display the result in the given unit
        unit_distance (str): Distance unit (millimeters, centimeters, meters) to display the result in the given unit
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        exp_condition=exp_condition,
        exp_condition_order=exp_condition_order,
        start_markers=start_marker,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode = roi_mode,
        in_roi_bodyparts=in_roi_criterion,
        behaviors=behaviors,
    )
    if animals_in_roi is None or roi_mode == "behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animal_id is only relevant if a ROI was selected!\033[0m'
        )
    if normalize and plot_speed:
        print(
            '\033[33mInfo! When plotting speed the normalization option "normalize" is ignored!\033[0m'
        )
    # Checks to throw errors or warn about conflicting inputs
    if supervised_annotations is not None and any(
        [embeddings is not None, 
         soft_counts is not None]
    ):
        raise ValueError(
            "This function only accepts either supervised or unsupervised annotations as inputs, not both at the same time!"
        )

    # Get requested experimental condition. If none is provided, default to the first one available.
    if exp_condition is None:
        exp_conditions = {
            key: str(val.iloc[:, 0].values[0])
            for key, val in coordinates.get_exp_conditions.items()
        }
    else:
        exp_conditions = {
            key: str(val.loc[:, exp_condition].values[0])
            for key, val in coordinates.get_exp_conditions.items()
        }

    # With animal-level conditions, supervised behaviors are attributed to the condition of the animal(s) involved
    animal_level = supervised_annotations is not None and coordinates.get_animal_conditions is not None

    # Set default exp_condition_order if none isprovided
    if exp_condition_order is None and not animal_level:
        exp_condition_order = np.unique(list(exp_conditions.values())).astype(str)


    frame_weights = {}  # original frames per kept frame of each experiment
    # Preprocess information given for time binning
    if supervised_annotations is not None:
        bin_info_time = _preprocess_time_bins(
            coordinates, bin_size, bin_index, precomputed_bins, 
            tab_dict_for_binning=supervised_annotations, start_marker=start_marker, samples_max=samples_max,
            frame_weights=frame_weights,
        )
    else:
        tab_dict_for_binning = soft_counts
        if soft_counts is None:
            tab_dict_for_binning = embeddings
        
        bin_info_time = _preprocess_time_bins(
            coordinates, bin_size, bin_index, precomputed_bins, 
            tab_dict_for_binning=tab_dict_for_binning, start_marker=start_marker, samples_max=samples_max,
            frame_weights=frame_weights,
        )
    
    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)

    # Get cluster enrichment across conditions for the desired settings (still in default unit)
    enrichment = deepof.post_hoc.enrichment_across_conditions(
        soft_counts = soft_counts,
        supervised_annotations = supervised_annotations,
        exp_conditions = exp_conditions,
        plot_speed = plot_speed,
        bin_info = bin_info,
        roi_number = roi_number,
        animals_in_roi = animals_in_roi,
        normalize = normalize,
        roi_mode=roi_mode,
        custom_continuous_behavior_names=coordinates._custom_continuous_behavior_names,
        behaviors=behaviors,
        animal_conditions=coordinates.get_animal_conditions if animal_level else None,
        exp_condition=exp_condition if exp_condition is not None else coordinates.get_exp_condition_names[0],
        animal_ids=coordinates._animal_ids,
        pair_policy=pair_policy,
    )
    if exp_condition_order is None:
        exp_condition_order = np.unique(enrichment["exp condition"]).astype(str)
    #extract unique behavior names
    indices=np.unique(enrichment["cluster"], return_index=True)[1]
    behavior_names = [enrichment["cluster"][idx] for idx in sorted(indices)]
    # Sort experiment conditions
    enrichment["exp condition"] = pd.Categorical(
        enrichment["exp condition"], exp_condition_order
    )
    if supervised_annotations is not None and not plot_speed:
        # this assumes that all entries in supervised_annotations always have the same keys
        enrichment["cluster"] = pd.Categorical(
            enrichment["cluster"], categories=behavior_names
        )
    enrichment.sort_values(by=["exp condition", "cluster"], inplace=True)
    enrichment["cluster"] = enrichment["cluster"].astype(str)
    bar_order=enrichment["cluster"].unique().tolist()
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(12, 6))

    # Adjust label and y-axis scaling to meaningful units
    if plot_speed and supervised_annotations is not None:
        y_axis_label = f"average speed [{unit_distance}/{unit_time}]"
        # speed is saved as mm/s, to apply Enums first convert to mm/frames
        enrichment["time on cluster"] = enrichment["time on cluster"]/coordinates._frame_rate

        mm_to_pix = enrichment["exp_id"].map(
            lambda exp_id: coordinates._scales[exp_id][2] / coordinates._scales[exp_id][3]
        ).to_numpy()

        fps = coordinates._frame_rate
        tu = TimeUnit.parse(unit_time)
        du = DistanceUnit.parse(unit_distance)

        enrichment["time on cluster"] = (
            enrichment["time on cluster"].to_numpy()
            / tu.factor(fps)                 # mm/frame -> mm/<time unit>
            * du.factor(mm_to_pix)           # mm -> chosen distance unit (scalar or per-row for px)
        )

    elif normalize:
        y_axis_label = "time on cluster in %"
        enrichment["time on cluster"] = enrichment["time on cluster"] * 100
    else:
        y_axis_label = f"time on cluster [{unit_time}]"
        enrichment["time on cluster"] = (
            enrichment["time on cluster"]
            * enrichment["exp_id"].map(frame_weights)
            * TimeUnit.parse(unit_time).factor(coordinates._frame_rate)
        )

    
    # More inits
    all_exp_conditions = np.unique(enrichment["exp condition"])
    num_exp_conds = len(all_exp_conditions)
    # Additional plot modifications for polar depiction
    if polar_depiction:

        # Yes, all of this is necessary to switch out the input axes object with a polar axis without actually deleting
        # the axis as it is later used outside of the function in the tutorial. Low hanging fruit my ass.
        fig = ax.figure
        position = ax.get_position()
        # Remove the existing axis
        fig.delaxes(ax)
        # Create a new polar axis
        new_ax = fig.add_axes(position, projection="polar")
        # Update the original ax reference to point to the new axis
        ax.__dict__.clear()
        ax.__dict__.update(new_ax.__dict__)
        ax.__class__ = new_ax.__class__
        # Replace the new_ax with ax in the figure's axes list
        fig.axes[fig.axes.index(new_ax)] = ax
        # fig.axes returns a copy, so the figure keeps drawing new_ax; ax shares its internals, but attributes that are
        # reassigned later (such as the legend) have to be set on the drawn axis
        polar_ax = new_ax
        del new_ax

        # Get x labels from cluster names
        unique_indices = np.unique(enrichment["cluster"], return_index=True)
        x_bin_labels = enrichment["cluster"].values[np.sort(unique_indices[1])]
        num_bins = len(x_bin_labels)
        # Get means and std for error
        rich_bin_means = (
            enrichment.groupby(["cluster", "exp condition"])
            .mean(numeric_only=True)
            .reset_index()
        )
        rich_bin_err = (
            enrichment.groupby(["cluster", "exp condition"])
            .std(numeric_only=True)
            .reset_index()
        )

        # Define the angles and mid_angles (angle in the middle of two angles) for each bin
        angles = np.linspace(0, 2 * np.pi, num_bins, endpoint=False)
        # Ensure that no angle exceeds 2 pi
        angles = np.mod(angles, 2 * np.pi)
        mid_angles = np.mod(
            angles + np.diff(np.concatenate((angles, [angles[0] + 2 * np.pi]))) / 2,
            2 * np.pi,
        )
        # add first value to end of array for full closed circle plot
        angles = np.concatenate([angles, [angles[0]]])
        mid_angles = np.concatenate([mid_angles, [mid_angles[0]]])

        # Collect means and errors for all experiment conditions
        mean_values, err_values, plot_means, plot_errs = {}, {}, {}, {}
        for k in range(num_exp_conds):
            # Get dictionaries of means and errors for all experiment conditions containing array of all cluster values
            m_slice = rich_bin_means[
                rich_bin_means["exp condition"] == all_exp_conditions[k]
            ][["cluster", "time on cluster"]]
            mean_values[all_exp_conditions[k]] = m_slice.set_index("cluster")[
                "time on cluster"
            ].to_dict()
            s_slice = rich_bin_err[
                rich_bin_err["exp condition"] == all_exp_conditions[k]
            ][["cluster", "time on cluster"]]
            err_values[all_exp_conditions[k]] = s_slice.set_index("cluster")[
                "time on cluster"
            ].to_dict()

            # Get extended version of these dictionaries for circular plot
            plot_means[all_exp_conditions[k]] = np.array(
                [mean_values[all_exp_conditions[k]][key] for key in x_bin_labels]
                + [
                    mean_values[all_exp_conditions[k]][x_bin_labels[0]]
                ]  # Add first value to the end of the list
            )
            plot_errs[all_exp_conditions[k]] = np.array(
                [err_values[all_exp_conditions[k]][key] for key in x_bin_labels]
                + [err_values[all_exp_conditions[k]][x_bin_labels[0]]]
            )

        # Use midpoints but drop the duplicated closing point
        theta = np.unwrap(mid_angles[:-1])  # unwrap to make angles strictly increasing
        eps = 1e-8  # small positive floor for log scale

        # Fixed colors per condition (don't rely on the property cycle being in sync)
        palette = plt.rcParams['axes.prop_cycle'].by_key().get('color', None)
        if not palette:
            palette = ['C0','C1','C2','C3','C4','C5','C6','C7','C8','C9']
        cond_to_color = {cond: palette[i % len(palette)] for i, cond in enumerate(all_exp_conditions)}

        # get smallest non-zero average
        # (conditions may lack positive values, e.g. compositions that only exist for a few behaviors)
        positive_means = [plot_means[k][plot_means[k] > 0] for k in plot_means.keys()]
        positive_means = [p for p in positive_means if p.size > 0]
        mu_min = np.min([np.min(p) for p in positive_means]) if positive_means else 1.0
        lower_bound = np.min([mu_min/10,0.01]) # calculate lower bound for plot
        
        # Plot means, markers, error lines and shaded bands, split at NaNs/gaps
        for k in all_exp_conditions:
            mu = np.asarray(plot_means[k][:-1], dtype=float)
            sd = np.asarray(plot_errs[k][:-1], dtype=float)

            upper = mu + sd
            lower = mu - sd

            # valid where finite and positive (log scale)
            valid = np.isfinite(mu) & np.isfinite(upper) & np.isfinite(lower)
            valid &= (mu > eps) & (upper > eps) 

            color = cond_to_color[k]
            first = True
            for sl in deepof.visuals_utils.contiguous_segments(valid):
                th = theta[sl]
                mu_seg = mu[sl]
                up = upper[sl]
                lo = np.clip(lower[sl], lower_bound, None)

                # mean line + markers (label only once per condition)
                ax.plot(th, mu_seg, linewidth=3, color=color, alpha=0.8, label=k if first else None)
                ax.plot(th, mu_seg, marker="o", linestyle="", color=color, linewidth=2)

                # error lines
                ax.plot(th, up, linestyle="--", color=color, alpha=0.6, linewidth=1)
                ax.plot(th, lo, linestyle="--", color=color, alpha=0.6, linewidth=1)

                # shaded std band
                ax.fill_between(th, lo, up, color=color, alpha=0.15)

                first = False

    else:
        # Plot a barchart grouped per experimental conditions
        with deepof.utils._local_np_seed(42):
            # Ensure outlier points are always jittered reproducibly without resetting global RNG
            sns.barplot(
                data=enrichment,
                x="cluster",
                y="time on cluster",
                order=bar_order,
                hue="exp condition",
                hue_order=all_exp_conditions,
                ax=ax,
            )
            sns.stripplot(
                data=enrichment,
                x="cluster",
                y="time on cluster",
                order=bar_order,
                hue="exp condition",
                hue_order=all_exp_conditions,
                color="black",
                ax=ax,
                dodge=True,
            )

        ax.set_ylabel(y_axis_label)
    if not polar_depiction:
        handles, labels = ax.get_legend_handles_labels()
        start_entry=int(len(handles)/2)
        ax.legend(
            handles[start_entry:], labels[start_entry:], bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.0
        )

    if add_stats and animal_level:
        # Test per comparison: paired if both conditions come from the same videos, independent otherwise
        pairs, pvalues = deepof.visuals_utils._animal_level_condition_tests(enrichment, add_stats, behavior_names)
        test_dict = {}
        if pairs:
            annotator = Annotator(
                ax,
                pairs=pairs,
                data=enrichment,
                x="cluster",
                y="time on cluster",
                hue="exp condition",
            )
            annotator.configure(
                hide_non_significant=hide_nonsignificant,
                test=None,
                text_format="star",
                loc="inside",
                comparisons_correction="fdr_bh",
                verbose=verbose,
            )
            annotator.set_pvalues(pvalues)
            if polar_depiction:
                for annotation in annotator.annotations:
                    if not (hide_nonsignificant and not getattr(annotation.data, 'is_significant', True)):
                        test_dict[annotation.structs[0]["group"][0]] = annotation.text
            else:
                annotator.annotate()

    elif add_stats and len(set(exp_conditions.values())) < 2:
        warnings.warn(
            "\033[33mInfo! Only one value of the experimental condition, no statistics are added.\033[0m"
        )
    elif add_stats:
        # creating pairs containing information about which data gets compared
        pairs = list(
            product(
                set(
                    behavior_names,
                ),
                set(exp_conditions.values()),
            )
        )
        pairs = [
            [list(i) for i in list(combinations(list(map(tuple, p)), 2))]
            for p in np.array(pairs)
            .reshape([-1, len(set(exp_conditions.values())), 2])
            .tolist()
        ]
        pairs = [item for sublist in pairs for item in sublist]

        # Remove elements from pairs if clusters are not present in the enrichment data frame
        pairs = [
            p
            for p in pairs
            if p[0][0] in enrichment["cluster"].values
            and p[1][0] in enrichment["cluster"].values
        ]

        # do actual testing with annotator package
        annotator = Annotator(
            ax,
            pairs=pairs,
            data=enrichment,
            x="cluster",
            y="time on cluster",
            hue="exp condition",
        )
        annotator.configure(
            hide_non_significant=hide_nonsignificant,
            test=add_stats,
            text_format="star",
            loc="inside",
            comparisons_correction="fdr_bh",
            verbose=verbose,
        )
        # Automatic annotiation to plots does not work with polar plots
        test_dict = {}
        if polar_depiction:
            anni = annotator.apply_test()
            # Create dictionary containing test results
            for annotation in anni.annotations:
                if not (hide_nonsignificant and not getattr(annotation.data, 'is_significant', True)):
                    test_dict[annotation.structs[0]["group"][0]] = annotation.text
        # Just annotate values for non-polar plot
        else:
            annotator.apply_and_annotate()


    # Adjustments for the polar plot
    if polar_depiction:
        # Set the the 0 angle to be at the top
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)  # Change to clockwise

        # Set custom ticks and hide labels for x axes
        ax.set_xticks(angles[0:-1])
        ax.set_xticklabels([])
        ax.set_rscale("log")  # Rescale to log for better visualization

        # Get overall max value in plot
        max_value = np.nanmax([np.nanmax(arr) for arr in plot_means.values()])  # conditions may miss behaviors (NaN)
        # Customize y-axis ticks
        max_tick = np.ceil(np.max([np.log10(max_value),0])) + 0.5
        y_ticks = np.logspace(0, max_tick, num=int(max_tick * 2) + 1)
        ax.set_yticks(y_ticks)
        ax.set_rlabel_position(0)  # Set y-axis to top

        # Add labels manually at good positions
        z = 0
        for midangle, label in zip(mid_angles[0:-1], x_bin_labels):

            # Use different offset for every second x-axis label to avoid overlaps
            if np.mod(z, 2) == 0:
                offset = 1.5
            else:
                offset = 3.162
            # Add x-axis labels (cluster names)
            ax.text(
                midangle,
                ax.get_yticks()[-1] * offset,
                label,
                ha="center",
                va="center",
                fontsize="x-small",
                rotation=-np.flip(midangle * 180 / np.pi),
            )
            # Add stats annotations
            if add_stats:
                ax.text(
                    midangle,
                    np.sqrt(ax.get_yticks()[-1] * ax.get_yticks()[-2]),
                    test_dict.get(label, ""),  # behaviors without a comparison have no entry
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    rotation=-np.flip(midangle * 180 / np.pi),
                )
            z += 1
        # Set R limits ( / Y limits)
        title = ""
        lower_lim = ax.get_ylim()[0]
        ax.set_rlim(lower_lim, ax.get_yticks()[-1])

        # legend on the axis the figure actually draws
        # one entry per condition, placed outside the circle so it does not cover the plot
        legend_handles = [
            matplotlib.lines.Line2D([0], [0], color=cond_to_color[c], lw=3, marker="o") for c in all_exp_conditions
        ]
        polar_ax.legend(
            legend_handles, [str(c) for c in all_exp_conditions], bbox_to_anchor=(1.12, 1), loc="upper left", borderaxespad=0.0
        )

    else:
        # set x-ticks
        if ax:
            bbox = ax.get_window_extent().transformed(
                plt.gcf().dpi_scale_trans.inverted()
            )
            X_size = bbox.width
            N_X_ticks = len(ax.xaxis.get_ticklabels())
            rotation_angle = int(np.clip((N_X_ticks / X_size - 1) * 30, 0, 90))
            ha = 'right' if rotation_angle != 0 else 'center'
            ax.set_xticks(
                ax.get_xticks(), 
                ax.get_xticklabels(), 
                rotation=rotation_angle, 
                ha=ha
            )
        else:
            X_size = plt.gcf().get_size_inches()[1]
            N_X_ticks = len(plt.xticks()[0])
            plt.xticks(
                rotation=int(
                    np.max([np.min([90.0, (N_X_ticks / X_size - 1) * 30]), 0.0])
                )
            )
        title = "deepOF - cluster enrichment"

    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_enrichment{}_bin_size={}_bin_index={}_test={}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    bin_size,
                    bin_index,
                    add_stats,
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    if ax is not None:
        ax.set_title(title, fontsize=15)
    else:
        plt.title(title, fontsize=15)
        plt.tight_layout()
        plt.show()


def return_transitions(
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
    roi_number: Union[int, List[int]] = None,
    animals_in_roi: list = None,
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Selection parameters
    exp_condition: str = None,
    condition_source: str = "composition",
    delta_T: float = 0.0,
    silence_diagonal: bool = False,
    diagonal_behavior_counting: str = "Transitions",
    normalize:bool = True,
    # Visualization parameters
    visualization="networks",

):
    """Return the transition data of plot_transitions without plotting.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded)
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse.
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.
        condition_source (str): Only relevant with animal-level conditions: which condition a video gets. "composition" (default; the shared value, or e.g. "control+stressed" for mixed videos), "exclude_mixed" (leave out videos whose animals have different values) or an animal id (e.g. "B"; the condition of that animal).
        delta_T (float): Time in seconds after the offset of one behavior during which the onset of the next behavior counts as a transition.
        silence_diagonal (bool): If True, diagonals are set to zero.
        diagonal_behavior_counting (str): How to count diagonals (self-transitions). Options:
            - "Frames": Total frames where behavior is active (after extension)
            - "Time": Total time where behavior is active
            - "Events": number of instances of the behavior occurring
            - "Transitions": number of frame-wise internal behavior transitions e.g. A behavior of 4 frames in length would have 3 transitions.
        normalize (bool): Row-normalizes transition probabilities if True. Default=True.
        visualization (str): visualization mode. Can be either 'networks', or 'heatmaps'.

    Returns:
        count_df (pd.DataFrame): One row per condition (if exp_condition is given) or experiment, with the flattened
            transition matrix (row-major, one column per pair of behaviors / clusters) as columns.
    """

    grouped_transitions, _, combined_columns, _, _ = _preprocess_transitions(
        coordinates=coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        bin_size=bin_size,
        bin_index=bin_index,
        precomputed_bins=precomputed_bins,
        start_marker=start_marker,
        samples_max=samples_max,
        roi_number=roi_number,
        animals_in_roi=animals_in_roi,    
        in_roi_criterion=in_roi_criterion,
        invert_roi=invert_roi,   
        exp_condition=exp_condition,
        condition_source=condition_source,
        delta_T=delta_T,        
        silence_diagonal=silence_diagonal,
        diagonal_behavior_counting=diagonal_behavior_counting,
        normalize=normalize,
        visualization=visualization,
    )

    results={}
    for key in grouped_transitions.keys():

        results[key]=grouped_transitions[key].ravel()  # Flatten the matrix into a 1D array in row-major order  
    count_df = pd.DataFrame.from_dict(results, orient='index', columns=combined_columns)
    
    return count_df      


def plot_transitions(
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
    roi_number: Union[int, List[int]] = None,
    animals_in_roi: list = None,
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Selection parameters
    exp_condition: str = None,
    condition_source: str = "composition",
    delta_T: float = 0.0,
    silence_diagonal: bool = False,
    diagonal_behavior_counting: str = "Transitions",
    normalize:bool = True,
    # Visualization parameters
    visualization="networks",
    ax: list = None,
    save: bool = False,
    **kwargs,
):
    """Compute and plots transition matrices for all data or per condition. Plots can be heatmaps or networks.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                      
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse.
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.
        condition_source (str): Only relevant with animal-level conditions: which condition a video gets. "composition" (default; the shared value, or e.g. "control+stressed" for mixed videos), "exclude_mixed" (leave out videos whose animals have different values) or an animal id (e.g. "B"; the condition of that animal).
        delta_T (float): Time in seconds after the offset of one behavior during which the onset of the next behavior counts as a transition.      
        silence_diagonal (bool): If True, diagonals are set to zero.
        diagonal_behavior_counting (str): How to count diagonals (self-transitions). Options: 
            - "Frames": Total frames where behavior is active (after extension)
            - "Time": Total time where behavior is active
            - "Events": number of instances of the behavior occurring 
            - "Transitions": number of frame-wise internal behavior transitions e.g. A behavior of 4 frames in length would have 3 transitions.      
        normalize (bool): Row-normalizes transition probabilities if True. Default=True.
        visualization (str): visualization mode. Can be either 'networks', or 'heatmaps'.
        ax (list): axes where to plot the current figure. If not provided, a new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.
        kwargs: additional arguments passed to networkx.draw (visualization="networks") or seaborn.heatmap (visualization="heatmaps").

    """
    grouped_transitions, columns, _, exp_conditions, normalize = _preprocess_transitions(
        coordinates=coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        bin_size=bin_size,
        bin_index=bin_index,
        precomputed_bins=precomputed_bins,
        start_marker=start_marker,
        samples_max=samples_max,
        roi_number=roi_number,
        animals_in_roi=animals_in_roi,  
        in_roi_criterion=in_roi_criterion,
        invert_roi=invert_roi,    
        exp_condition=exp_condition,
        condition_source=condition_source,
        delta_T=delta_T,        
        silence_diagonal=silence_diagonal,
        diagonal_behavior_counting=diagonal_behavior_counting,
        normalize=normalize,
        visualization=visualization,
    )

    if exp_conditions is None:
        grouped_transitions = np.mean(
            np.concatenate(
                [np.expand_dims(i, axis=0) for i in grouped_transitions.values()]
            ),
            axis=0,
        )

    # Use seaborn to plot heatmaps across both conditions
    created_ax = (ax is None)
    if created_ax:
        fig, ax = plt.subplots(
            1,
            (len(set(exp_conditions.values())) if exp_conditions is not None else 1),
            figsize=(16, 8),
        )

    if not isinstance(ax, np.ndarray) and not isinstance(ax, Sequence):
        ax = [ax]

    if exp_conditions is not None:
        iters = zip(set(exp_conditions.values()), ax)
    else:
        iters = zip([None], ax)

    if visualization == "networks":

        for exp_condition, cur_ax in iters:

            if isinstance(grouped_transitions, dict):
                G = nx.DiGraph(grouped_transitions[exp_condition])
            else:
                G = nx.DiGraph(grouped_transitions)
            weights = [G[u][v]["weight"] * 10 for u, v in G.edges()]
            max_w = max(weights, default=0.0)
            if max_w > 10.0:
                weights = [w * (10.0 / max_w) for w in weights]

            pos = nx.spring_layout(G, scale=1, center=None, dim=2, seed=0)

            nx.draw(
                G,
                ax=cur_ax,
                arrows=True,
                with_labels=True,
                node_size=500,
                node_color=[plt.cm.tab20(i) for i in range(len(G.nodes))],
                font_size=18,
                font_weight="bold",
                width=weights,
                alpha=0.6,
                pos=pos,
                **kwargs,
            )
            cur_ax.set_title(exp_condition)

    elif visualization == "heatmaps":

        if normalize:
            vmax=0.5 
        else:
            vmax=None
        for exp_condition, cur_ax in iters:

            if isinstance(grouped_transitions, dict):
                clustered_transitions = grouped_transitions[exp_condition]
            else:
                clustered_transitions = grouped_transitions
            if soft_counts is not None:
                # Cluster rows and columns and reorder
                row_link = linkage(
                    clustered_transitions, method="average", metric="euclidean"
                )  # computing the linkage
                row_order = dendrogram(row_link, no_plot=True)["leaves"]
                clustered_transitions = pd.DataFrame(clustered_transitions).iloc[
                    row_order, row_order
                ]
                reordered_columns = np.array(columns)[row_order]
            else:
                reordered_columns = np.array(columns)

            sns.heatmap(
                clustered_transitions,
                cmap="coolwarm",
                vmin=0,
                vmax=vmax,
                ax=cur_ax,
                **kwargs,
            )
            cur_ax.set_title(exp_condition)
            ticks = np.arange(len(reordered_columns)) + 0.5
            cur_ax.set_xticks(ticks)
            cur_ax.set_xticklabels(reordered_columns, rotation=90)
            cur_ax.set_yticks(ticks)
            cur_ax.set_yticklabels(reordered_columns, rotation=0)

    if created_ax:

        plt.tight_layout()

        if save:
            plt.savefig(
                os.path.join(
                    coordinates._project_path,
                    coordinates._project_name,
                    "Figures",
                    "deepof_transitions{}_viz={}_bin_size={}_bin_index={}_{}.pdf".format(
                        (f"_{save}" if isinstance(save, str) else ""),
                        visualization,
                        bin_size,
                        bin_index,
                        calendar.timegm(time.gmtime()),
                    ),
                )
            )

        plt.show()


def count_all_events(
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
    # Others
    counting_mode = "Events",
):
    """Counts all events in supervised or soft_counts dataset and returns a data table.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                      
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse         
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        counting_mode (str): How to count behaviors. Options: 
            - "Frames": Total frames where behavior is active (after extension)
            - "Time": Total time where behavior is active
            - "Events": number of instances of the behavior occurring 
            - "Transitions": number of frame-wise internal behavior transitions e.g. A behavior of 4 frames in length would have 3 transitions.     

    """
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        start_markers=start_marker,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        in_roi_bodyparts=in_roi_criterion,
    )
    Counting_mode_options=["Frames","Time","Events","Transitions"]  
    if counting_mode not in Counting_mode_options:
        raise ValueError(
            '"diagonal_behavior_counting" needs to be one of the following: {}'.format(
                str(Counting_mode_options)[1:-1]
            )
        )
    if (supervised_annotations is None and soft_counts is None) or (supervised_annotations is not None and soft_counts is not None):
        raise ValueError(
            "Need either supervised_annotations or soft_counts, not both or neither!"
        )
    elif supervised_annotations is not None:
        tab_dict=supervised_annotations
    else:
        tab_dict=soft_counts

    # preprocess information given for time binning
    bin_info_time = _preprocess_time_bins(
        coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker, tab_dict_for_binning=tab_dict, samples_max=samples_max, down_sample=False,
    )
    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)

    # create tabdict dictionary to iterate over options
    load_range = None
            
    results={}
    for key in tab_dict.keys():

        # for each tab, first cut tab in requested shape based on bin_info
        if bin_info is not None:
            load_range = bin_info[key]["time"]
            if len(bin_info[key]) > 1:
                load_range=get_behavior_frames_in_roi(None,bin_info[key],animals_in_roi)
        tab = get_dt(tab_dict,key,load_range=load_range)
        
        # in case tab is a numpy array (soft_counts), transform numpy array in analogous pandas datatable
        if isinstance(tab,np.ndarray):
            max_indices = tab.argmax(axis=1)
            tab_soft = np.zeros_like(tab, dtype=int)
            tab_soft[np.arange(tab.shape[0]), max_indices] = 1 # set maximum column to 1 for each row
            columns = [f"Cluster_{i}" for i in range(tab_soft.shape[1])] #create useful column names
            tab=pd.DataFrame(tab_soft, columns=columns)
        
        # count events in all columns
        column_counts={}
        for col in tab.columns:
            series = tab[col]
            series=series.fillna(0)
            # skip non-binary columns (e.g. speed column)
            if (series > 1.0001).any():
                continue
            column_counts[col]=deepof.utils.count_events(series, counting_mode=counting_mode, frame_rate=coordinates._frame_rate)   

        results[key] = pd.Series(column_counts)
    
    count_df = pd.DataFrame.from_dict(results, orient='index')
    
    return count_df

"""
def plot_associations(
    coordinates: coordinates,
    supervised_annotations: table_dict = None,
    soft_counts: table_dict = None,
    # Time selection parameters
    bin_size: Union[int, str] = None,
    bin_index: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    samples_max: int=20000,
    # ROI functionality
    roi_number: Union[int, List[int]] = None,
    animals_in_roi: list = None,
    # Visualization parameters
    exp_condition: str = None,
    condition_values: list = None,
    experiment_id: str = None,
    behaviors: list = None,
    exclude_given_behaviors: bool = False,
    delta_T: float = 0.5,
    association_metric:str = "FSTTC",
    return_values = False,
    ax: list = None,
    save: bool = False,
    **kwargs,
):
    Compute and plots transition matrices for all data or per condition. Plots can be heatmaps or networks.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations per video. new figure will be created.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                      
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.        
        condition_values (list): Experimental condition values to plot. If available, it filters the experiments to keep only those whose condition value matches the given string in the provided exp_condition. If two condition values are given as a list, the difference between both sets of corresponding experiments is plotted
        experiment_id (str): Name of the experiment to display. When given as "average" positiosn of all animals are averaged.
        behaviors (list): List of behaviors to include in the plot. Should be given as "[Cluster_0, Cluster_1..." in case of soft_counts.
        exclude_given_behaviors (bool): If True, will instead of only including given behaviors in the plot exclude these behaviors and plot all other behaviors. Defaults to False.
        delta_T (float): Maximum time delay after the end of any behavior instance during which following behaviors are still counted as associated. 
        association_metric (str): Association metric that should be used to determine if two behaviors are associated. Options are "odds_ratio" and "FSTTC". Defaults to FSTTC.
        get_values (bool): Determines if the plotted matrix should also be returned as an 2D array. Defaults to False.
        ax (list): axes where to plot the current figure. If not provided, a new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    
    if isinstance(condition_values,str):
        condition_values=[condition_values]  
    
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        behaviors=behaviors,
        experiment_ids=experiment_id,
        exp_condition=exp_condition,
        condition_values = condition_values,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
    )

    if animals_in_roi is None:
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animals_in_roi is only relevant if a ROI was selected!\033[0m'
        )
    
    # set active axes if provided
    if ax:
        plt.sca(ax)

    # Determine plot type and length of the whole dataset
    if soft_counts is None and supervised_annotations is not None:
        plot_type = "supervised"
        tab_dict = supervised_annotations
        # Extract the first key from the tab dictionary
        first_experiment_key = list(tab_dict.keys())[0]
        available_behaviors=get_dt(tab_dict,first_experiment_key,only_metainfo=True)["columns"]
  
        # preprocess information given for time binning
        bin_info_time = _preprocess_time_bins(
        coordinates, 
        bin_size, 
        bin_index, 
        precomputed_bins=precomputed_bins, 
        tab_dict_for_binning=supervised_annotations, 
        samples_max=samples_max,
        )
    elif soft_counts is not None and supervised_annotations is None:
        plot_type = "unsupervised"
        tab_dict = soft_counts
        # Extract the first key from the tab dictionary
        first_experiment_key = list(tab_dict.keys())[0]
        num_cols=get_dt(tab_dict,first_experiment_key,only_metainfo=True)["num_cols"]
        available_behaviors = ["Cluster_" + k for k in range(0,num_cols)]

        # preprocess information given for time binning
        bin_info_time = _preprocess_time_bins(
        coordinates, 
        bin_size, 
        bin_index, 
        precomputed_bins=precomputed_bins, 
        tab_dict_for_binning=soft_counts, 
        samples_max=samples_max,
        )
    else:
        plot_type = "mixed"
        raise NotImplementedError(
            "This function only accepts either supervised or unsupervised annotations as inputs, not both at the same time!"
        )

    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time)

    if behaviors is None:
        behaviors=[]
    # invert behavior list to contain only excluded behaviors if non-exclusion was chosen
    elif not exclude_given_behaviors:
        behaviors = list(set(available_behaviors)-set(behaviors))
    # Always exclude
    always_exclude=CONTINUOUS_BEHAVIORS
    if coordinates._animal_ids is not None:
        for con_behavior in CONTINUOUS_BEHAVIORS:
            always_exclude = [id + "_" + con_behavior for id in coordinates._animal_ids]
    behaviors = behaviors + always_exclude

    if experiment_id is not None:
        # Filter to only the specified experiment ID
        tab_dicts = [{experiment_id: get_dt(tab_dict, experiment_id)}]
        
        if exp_condition is not None:
            # Warn about ignored exp_condition parameters
            warning_message = (
                "\033[38;5;208m\nWarning! Both exp_condition and experiment_id were provided. "
                "exp_condition related inputs will be ignored!\n\033[0m"
            )
            warnings.warn(warning_message)

    elif exp_condition is not None:

        if condition_values is None:
            condition_df = tab_dict.get_exp_conditions[first_experiment_key]
            condition_values = [condition_df.iloc[0, 0]]
            
            print(
                f"\033[33mInfo! Automatically set condition_value to {condition_values[0]} "
                f"as only exp_condition was provided!\033[0m"
            )
        elif len(condition_values) > 2:
            condition_values = [condition_values[0]]
            
            print(
                f"\033[33mInfo! Automatically set condition_value to {condition_values[0]} "
                f"as too many condition_values (max 2) were provided!\033[0m"
            )

        if condition_values is not None and (len(condition_values)==1 or len(condition_values)==2):
            # Filter experiments based on condition value
            filtered_experiments = [
                experiment_key
                for experiment_key, conditions in coordinates.get_exp_conditions.items()
                if conditions[exp_condition].values.astype(str) == condition_values[0]
            ]
            tab_dicts = [tab_dict.filter_videos(filtered_experiments)]
            if len(condition_values)==2: 
                filtered_experiments = [
                    experiment_key
                    for experiment_key, conditions in coordinates.get_exp_conditions.items()
                    if conditions[exp_condition].values.astype(str) == condition_values[1]
                ]
                tab_dicts.append(tab_dict.filter_videos(filtered_experiments))

    else:
        tab_dicts = [tab_dict]

    #collect transitions for all experiments
    first_key=list(tab_dicts[0].keys())[0]
    num_behaviors=get_dt(tab_dicts[0],first_key,only_metainfo=True)['num_cols']
    if behaviors is not None:
        num_behaviors=num_behaviors-len(np.unique(behaviors))

    for z, tab_dict in enumerate(tab_dicts): 
        associations = np.zeros([num_behaviors,num_behaviors])    
        for key in tab_dict.keys():
            load_range = bin_info[key]["time"]
            if roi_number is not None:
                load_range=deepof.visuals_utils.get_behavior_frames_in_roi(None,bin_info[key],animals_in_roi)
            tab = copy.deepcopy(get_dt(tab_dict,key,load_range=load_range))
            #reformat tab in unsupervised case
            if plot_type=="unsupervised":
                pass
            #remove excluded behaviors
            if behaviors is not None:
                tab=tab.drop(columns=behaviors)
            #save behavior order
            if key == first_key:
                included_behaviors=tab.columns
            if association_metric=="FSTTC":
                tab_numpy=np.nan_to_num(tab.to_numpy().T)
                extended_behaviors=deepof.utils.extend_behaviors_numba(tab_numpy,delta_T,coordinates._frame_rate)

            for i in range(0,tab.shape[1]):
                for j in range(0, tab.shape[1]):
                    if i==j:
                        association_ij=np.NaN
                    else: 
                        if association_metric=="FSTTC":
                            preceding_behavior=extended_behaviors[i,:]
                            proximate_behavior=extended_behaviors[j,:]
                            association_ij=calculate_FSTTC(
                                preceding_behavior,
                                proximate_behavior,
                                coordinates._frame_rate,
                                delta_T
                                )
                        elif association_metric=="odds_ratio":
                            preceding_behavior=tab.iloc[:,i]
                            proximate_behavior=tab.iloc[:,j]
                            association_ij=calculate_simple_association(
                                np.nan_to_num(preceding_behavior.to_numpy()).astype(bool),
                                np.nan_to_num(proximate_behavior.to_numpy()).astype(bool),
                                coordinates._frame_rate,
                                )
                        else:
                            raise NotImplementedError(
                            "currently, only FSTTC is implemented as a valid association metric!"
                        )
                    #skip cases in which nans are returned (treat them as zeros i.e. no association)
                    if not np.isnan(association_ij):
                        associations[i,j]+=association_ij

        associations=associations/len(tab_dict)
        if z==0:
            associations_prev=copy.copy(associations)
        else:
            associations=associations_prev-associations

    # Use seaborn to plot heatmaps across both conditions
    created_ax = (ax is None)
    if created_ax:
        fig, ax = plt.subplots(
            1,
            1,
            figsize=(16, 8),
        )

    sns.heatmap(
        associations,
        cmap=sns.diverging_palette(145, 20, as_cmap=True),
        vmin=-1.0,
        vmax=1.0,
        ax=ax,
        **kwargs,
    )
    if experiment_id is not None:
        ax.set_title(experiment_id)
    elif exp_condition is not None and len(condition_values)==1:
        ax.set_title(condition_values[0])
    elif exp_condition is not None and len(condition_values)==2:
        ax.set_title(condition_values[0]+ " - "+ condition_values[1])
    else:
        ax.set_title("all")
    ticks = np.arange(len(included_behaviors)) + 0.5
    ax.set_xticks(ticks)
    ax.set_xticklabels(included_behaviors, rotation=90)
    ax.set_yticks(ticks)
    ax.set_yticklabels(included_behaviors, rotation=0)


    if created_ax:

        plt.tight_layout()

        if save:
            plt.savefig(
                os.path.join(
                    coordinates._project_path,
                    coordinates._project_name,
                    "Figures",
                    "deepof_associations{}_bin_size={}_bin_index={}_{}.pdf".format(
                        (f"_{save}" if isinstance(save, str) else ""),
                        bin_size,
                        bin_index,
                        calendar.timegm(time.gmtime()),
                    ),
                )
            )

        plt.show() 

        if return_values:
            return associations
        else:
            return None
"""                                

def plot_stationary_entropy(
    coordinates: coordinates,
    embeddings: table_dict,
    soft_counts: table_dict,
    # Time selection parameters
    bin_size: Union[int, str] = None,
    bin_index: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max=20000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Visualization parameters
    add_stats: str = "Mann-Whitney",
    hide_nonsignificant: bool = False,
    exp_condition: str = None,
    condition_source: str = "composition",
    verbose: bool = False,
    ax: Any = None,
    save: bool = False,
):
    """Compute and plots transition stationary distribution entropy per condition.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        embeddings (table_dict): table dict with neural embeddings per animal experiment across time.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                           
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse          
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        add_stats (str): test to use. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.        
        hide_nonsignificant (bool): If True, only significant comparisons (after the multiple testing correction) are labeled. Defaults to False.
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.        
        condition_source (str): Only relevant with animal-level conditions: which condition a video gets. "composition" (default; the shared value, or e.g. "control+stressed" for mixed videos), "exclude_mixed" (leave out videos whose animals have different values) or an animal id (e.g. "B"; the condition of that animal).
        verbose (bool): if True, prints test results and p-value cutoffs. False by default.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        exp_condition=exp_condition,
        start_markers=start_marker,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        in_roi_bodyparts=in_roi_criterion,
    )
    if animals_in_roi is None:
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animal_id is only relevant if a ROI was selected!\033[0m'
        )


    # Get requested experimental condition. If none is provided, default to the first one available.
    exp_conditions = deepof.conditions.video_conditions(coordinates.get_exp_conditions, exp_condition, coordinates.get_animal_conditions, condition_source)
    # videos left out by condition_source (e.g. "exclude_mixed") are removed from the data as well
    embeddings = deepof.visuals_utils._keep_videos(embeddings, exp_conditions.keys())

    soft_counts = soft_counts.filter_videos(embeddings.keys())

    # preprocess information given for time binning
    bin_info_time = _preprocess_time_bins(
        coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker, tab_dict_for_binning=embeddings, samples_max=samples_max, down_sample=False,
    )
    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)

    if (any([np.sum(bin_info[key]["time"]) < 2 for key in bin_info.keys()])):
        raise ValueError("precomputed_bins or bin_size need to be > 1")

    # Get ungrouped entropy scores for the full videos
    ungrouped_transitions = deepof.post_hoc.compute_transition_matrix_per_condition(
        soft_counts,
        exp_conditions,
        bin_info=bin_info,
        roi_number=roi_number,
        animals_in_roi=animals_in_roi,
        aggregate=False,
        normalize=True,
    )
    ungrouped_entropy_scores = deepof.post_hoc.compute_steady_state(
        ungrouped_transitions, return_entropy=True, n_iters=10000
    )

    ungrouped_entropy_scores = pd.DataFrame(ungrouped_entropy_scores, index=[0]).melt(
        value_name="entropy"
    )
    ungrouped_entropy_scores["exp condition"] = ungrouped_entropy_scores.variable.map(
        exp_conditions
    )
    if ax is None:
        fig, ax = plt.subplots(1, 1)

    # sort for uniform plotting
    ungrouped_entropy_scores.sort_values(
        by=ungrouped_entropy_scores.columns[2], inplace=True
    )
    # Draw violin/strip plots with full-video entropy
    with deepof.utils._local_np_seed(42):
        sns.violinplot(
            data=ungrouped_entropy_scores,
            y="exp condition",
            x="entropy",
            ax=ax,
            linewidth=2,
        )
        sns.stripplot(
            data=ungrouped_entropy_scores,
            y="exp condition",
            x="entropy",
            ax=ax,
            color="black",
        )
    plt.ylabel("experimental condition")

    if add_stats and len(set(exp_conditions.values())) < 2:
        warnings.warn(
            "\033[33mInfo! Only one value of the experimental condition, no statistics are added.\033[0m"
        )
    elif add_stats:
        pairs = list(combinations(set(exp_conditions.values()), 2))

        annotator = Annotator(
            ax,
            pairs=pairs,
            data=ungrouped_entropy_scores,
            x="entropy",
            y="exp condition",
            orient="h",
        )
        annotator.configure(
            hide_non_significant=hide_nonsignificant,
            test=add_stats,
            text_format="star",
            loc="inside",
            comparisons_correction="fdr_bh",
            verbose=verbose,
        )
        annotator.apply_and_annotate()

    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_entropy{}_bin_size={}_bin_index={}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    bin_size,
                    bin_index,
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    if ax is None:
        plt.show()


def plot_normative_log_likelihood(
    embeddings: table_dict,
    exp_condition: str,
    embedding_dataset: pd.DataFrame,
    normative_model: str,
    ax: Any,
    add_stats: str,
    verbose: bool,
    hide_nonsignificant: bool = False,
):
    """Plot a bar chart with normative log likelihoods per experimental condition, and compute statistics.

    Args:
        embeddings (table_dict): table dictionary containing supervised annotations or unsupervised embeddings per animal.
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.
        embedding_dataset (pd.DataFrame): global animal embeddings, alongside their respective experimental conditions
        normative_model (str): Name of the cohort to use as controls. If provided, fits a Gaussian density to the control global animal embeddings, and reports the difference in likelihood across all instances of the provided experimental condition. Statistical parameters can be controlled via **kwargs (see full documentation for details).
        ax (plt.AxesSubplot): matplotlib axes where to render the plot
        add_stats (str): test to use. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.
        verbose (bool): if True, prints test results and p-value cutoffs. False by default.
        hide_nonsignificant (bool): If True, only significant comparisons (after the multiple testing correction) are labeled. Defaults to False.

    Returns:
        embedding_dataset (pd.DataFrame): embedding data frame with added normative scores per sample

    """
    available = sorted(embedding_dataset["experimental condition"].astype(str).unique())
    if str(normative_model) not in available:
        raise ValueError(
            f'normative_model "{normative_model}" is not a condition of the compared videos; available: {available}. '
            "Each video has one condition here; with animal-level conditions, condition_source sets which one "
            '(e.g. condition_source="B" for the condition of animal B).'
        )

    # Fit normative model to animals belonging to the control cohort
    norm_density = deepof.post_hoc.fit_normative_global_model(
        embedding_dataset.loc[
            embedding_dataset["experimental condition"] == normative_model,
            ["PCA-1", "PCA-2"],
        ]
    )

    # Add normative log likelihood to the dataset
    embedding_dataset["norm_scores"] = norm_density.score_samples(
        embedding_dataset.loc[:, ["PCA-1", "PCA-2"]].values
    )

    # Center log likelihood values around the control mean
    embedding_dataset["norm_scores"] -= embedding_dataset.loc[
        embedding_dataset["experimental condition"] == normative_model,
        "norm_scores",
    ].mean()

    # Add a second axis to the right of the main plot, and show the corresponding bar charts
    if ax is None:
        fig, (ax, ax2) = plt.subplots(
            1, 2, figsize=(12, 6), gridspec_kw={"width_ratios": [3, 1]}
        )

    elif isinstance(ax, list):
        ax, ax2 = ax

    else:
        raise ValueError(
            "Passing normative_model produces two plots: a scatterplot with a PCA of the embeddings"
            "themselves, and a barplot depicting the normative likelihood per condition. Instead of"
            "a single ax, pass a list with two."
        )
    with deepof.utils._local_np_seed(42):
        sns.boxplot(
            data=embedding_dataset.sort_values(
                "experimental condition",
                key=lambda x: x == normative_model,
                ascending=False,
            ),
            x="experimental condition",
            y="norm_scores",
            ax=ax2,
        )
        sns.stripplot(
            data=embedding_dataset.sort_values(
                "experimental condition",
                key=lambda x: x == normative_model,
                ascending=False,
            ),
            x="experimental condition",
            y="norm_scores",
            dodge=True,
            color="black",
            ax=ax2,
        )

    ax2.set_xlabel("")
    ax2.set_ylabel("centered normative log likelihood")

    # Add statistics
    # conditions as resolved by the caller (e.g. with condition_source in plot_embeddings)
    condition_values = set(embedding_dataset["experimental condition"].astype(str))

    #embedding_dataset.index = embeddings._exp_conditions.keys()
    embedding_dataset.sort_values(
        "experimental condition",
        key=lambda x: x == normative_model,
        ascending=False,
        inplace=True,
    )

    pairs = [
        pair
        for pair in list(combinations(condition_values, 2))
        if normative_model in pair
    ]

    if add_stats and not pairs:
        warnings.warn(
            f'No statistics: there is no other condition to compare with the normative model "{normative_model}".'
        )
    elif add_stats:
        annotator = Annotator(
            pairs=pairs,
            data=embedding_dataset,
            x="experimental condition",
            y="norm_scores",
            ax=ax2,
        )
        annotator.configure(
            hide_non_significant=hide_nonsignificant,
            test=add_stats,
            verbose=verbose,
        )
        annotator.apply_and_annotate()

    return embedding_dataset, False, ax


def plot_embeddings(
    coordinates: coordinates,
    embeddings: table_dict = None,
    soft_counts: table_dict = None,
    supervised_annotations: table_dict = None,
    # Time selection parameters
    bin_size: Union[int, str] = None,
    bin_index: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max=20000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: Union[str,list] = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center",
    invert_roi: bool = False, 
    # Quality selection parameters
    min_confidence: float = 0.0,
    # Normative modelling
    normative_model: str = None,
    add_stats: str = "Mann-Whitney",
    hide_nonsignificant: bool = False,
    verbose: bool = False,
    # Visualization design and data parameters
    exp_condition: str = None,
    condition_source: str = "composition",
    aggregate_experiments: str = None,
    samples: int = 500,
    show_aggregated_density: bool = True,
    colour_by: str = "cluster",
    umap_random_state: int = 0,
    ax: Any = None,
    save: bool = False,
):
    """Return a scatter plot of the passed projection. Allows for temporal and quality filtering, animal aggregation, and changepoint detection size visualization.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        embeddings (table_dict): table dict with neural embeddings per animal experiment across time.
        soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
        supervised_annotations (table_dict): table dict with supervised annotations per experiment.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded) 
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                                          
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse          
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        min_confidence (float): minimum confidence in cluster assignments used for quality control filtering.                
        normative_model (str): Name of the cohort to use as controls. If provided, fits a Gaussian density to the control global animal embeddings, and reports the difference in likelihood across all instances of the provided experimental condition. Statistical parameters can be controlled via **kwargs (see full documentation for details).
        add_stats (str): test to use. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.
        hide_nonsignificant (bool): If True, only significant comparisons (after the multiple testing correction) are labeled. Defaults to False.
        verbose (bool): if True, prints test results and p-value cutoffs. False by default.
        exp_condition (str): Name of the experimental condition to use when plotting. If None (default) the first one available is used.    
        condition_source (str): Only relevant with animal-level conditions: which condition a video gets. "composition" (default; the shared value, or e.g. "control+stressed" for mixed videos), "exclude_mixed" (leave out videos whose animals have different values) or an animal id (e.g. "B"; the condition of that animal).
        aggregate_experiments (str): Whether to aggregate embeddings by experiment (by time on cluster, mean, or median) or not (default).
        samples (int): Number of samples to take from the time embeddings. None leads to plotting all time-points, which may hurt performance.
        show_aggregated_density (bool): if True, a density plot is added to the aggregated embeddings.
        colour_by (str): hue by which to colour the embeddings. Can be one of 'cluster' (default), 'exp_condition', 'exp_id' or, if supervised behaviors are given, also any supervised behavior.
        umap_random_state (int): Random state of Umap and sampled samples for Umap plot, default 0. If None, no fixed random state is selected (different U-map representation every time)
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.
        save (bool): Saves a time-stamped vectorized version of the figure if True.

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        normative_model=normative_model,
        exp_condition=exp_condition,
        start_markers=start_marker,
        aggregate_experiments=aggregate_experiments,
        colour_by=colour_by,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode=roi_mode,
        in_roi_bodyparts=in_roi_criterion,
    )
    if type(colour_by)==str:
        colour_by=[colour_by]
    if supervised_annotations is not None and roi_number is not None and animals_in_roi is not None:
        raise ValueError(
            '"No animal_id can be selected when supeprvised_annotations are analyzed with a ROI as this would result in empty aggregations!"'
        )
    if animals_in_roi is None or roi_mode == "behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animal_id is only relevant if a ROI was selected!\033[0m'
        )
    if type(animals_in_roi)==str:
        animals_in_roi=[animals_in_roi]

    # prevents crash due to axis issues
    if (
        not aggregate_experiments
        and embeddings is not None
        and normative_model
        or not aggregate_experiments
        and embeddings is not None
        and type(ax) == list
    ):
        raise ValueError(
            '"normative_model" cannot be used without "aggregate_experiments", hence "ax" cannot be a list'
        )
    # Checks to throw errors or warn about conflicting inputs
    if supervised_annotations is not None and any(
        [embeddings is not None, soft_counts is not None]
    ):
        pass
        #raise ValueError(
        #    "This function only accepts either supervised or unsupervised annotations as inputs, not both at the same time!"
        #)      

    # preprocess information given for time binning, 
    # default to embeddings as embeddings are always the length of supervised_annotations or shorter
    if embeddings is not None:
        bin_info_time = _preprocess_time_bins(
            coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker,
            tab_dict_for_binning=embeddings, samples_max=samples_max,
        )
    else:
        bin_info_time = _preprocess_time_bins(
            coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker,
            tab_dict_for_binning=supervised_annotations, samples_max=samples_max,
        )

    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)
    hue_order=None
    

    # Filter embeddings, soft_counts and supervised_annotations based on the provided keys and experimental condition
    (
        emb_to_plot,
        counts_to_plot,
        sup_annots_to_plot,
        concat_hue,
    ) = _filter_embeddings(
        coordinates,
        copy.deepcopy(embeddings),
        copy.deepcopy(soft_counts),
        copy.deepcopy(supervised_annotations),
        exp_condition,
        condition_source,
    )
    show = True

    palette=None
    if colour_by[0]=="cluster" and aggregate_experiments is None and emb_to_plot is not None:
        palette="tab20"
    elif colour_by[0]=="exp_id" and aggregate_experiments is None and emb_to_plot is not None:
        palette="viridis"
        
    # Plot unravelled temporal embeddings
    if not aggregate_experiments and emb_to_plot is not None:

        samples_dict={}

        #set samples to a maximum of samples_max
        if samples is None:
            samples=samples_max

        # make sure that not more samples are drawn than are available
        shortest = samples
        for key in bin_info.keys():
            for aid in bin_info[key].keys():

                if aid == "time":
                    num_rows=len(bin_info[key]["time"])
                elif roi_number is not None and aid in animals_in_roi:
                    num_rows=np.sum(bin_info[key][aid])

                if num_rows < shortest:
                    shortest = num_rows
        if samples > shortest:
            assert shortest > 0, "Selected time bin and / or ROI are too restrictive, cannot draw enough samples for all experiments!" 
            samples = shortest
            print(
                "\033[33mInfo! Set samples to {} to not exceed data length!\033[0m".format(
                    samples
                )
            )

        # Sample per animal, to avoid alignment issues
        valid_samples={}
        for key in emb_to_plot.keys():

            #get correct section of current embedding 
            current_emb=get_dt(emb_to_plot,key)
            if roi_number is not None:
                valid_samples[key]=get_behavior_frames_in_roi(behavior=None,local_bin_info=bin_info[key],animal_ids=animals_in_roi)
            else:
                valid_samples[key]=bin_info[key]["time"]
            current_emb=current_emb[valid_samples[key]]

            sample_ids = np.random.default_rng(umap_random_state).choice(
                range(current_emb.shape[0]), samples, replace=False,
            )
            samples_dict[key] = sample_ids
            #reduced section is kept in memory
            emb_to_plot[key] = current_emb[sample_ids]

            # If given, prepare supervised annotations analogously to embeddings (same sample positions)
            if sup_annots_to_plot is not None:
                current_sup = get_dt(sup_annots_to_plot,key)
                current_sup = current_sup.iloc[valid_samples[key]]
                sup_annots_to_plot[key] = current_sup.iloc[sample_ids]

        get_behavior_frames_in_roi._warning_issued = False
               

        # Concatenate experiments and align experimental conditions
        concat_embeddings = np.concatenate(
            [get_dt(emb_to_plot,key) 
                for key in emb_to_plot],
            axis=0
        )

        # Get cluster assignments from soft counts
        cluster_assignments = np.argmax(
            np.concatenate(
                [get_dt(counts_to_plot,key)[valid_samples[key]][samples_dict[key]]
                for key in counts_to_plot], 
                axis=0
            ), 
            axis=1
        )

        # Compute confidence in assigned clusters
        confidence = np.concatenate(
            [
                np.max(get_dt(counts_to_plot,key)[valid_samples[key]][samples_dict[key]], axis=1)
                for key in counts_to_plot
            ]
        )

        behavior_labels=np.zeros(cluster_assignments.shape)
        behavior_names="None"
        behavior_labels_fin=pd.Series(range(0,len(cluster_assignments)))
        behavior_labels_fin[:]=''
        if sup_annots_to_plot is not None and colour_by[0] not in ["cluster","exp_condition","exp_id"]:
            # Concatenate experiments and align experimental conditions
            behavior_names = colour_by
            behavior_colors=deepof.visuals_utils.get_behavior_colors(
                behavior_names, animal_ids=coordinates._animal_ids, custom_behaviors=coordinates._custom_behaviors
            )
            for name, color in zip(behavior_names,behavior_colors):
                assert color is not None, f"Error! For behavior {name} no corresponding color could be found! Check spelling!"
            for k in range(len(behavior_names)):
                
                behavior_labels = np.concatenate(
                    [get_dt(sup_annots_to_plot,key)[behavior_names[k]] 
                        for key in sup_annots_to_plot],
                    axis=0
                )
                behavior_labels[np.isnan(behavior_labels)]=0 #set possible nans to zero
                behavior_labels_fin[behavior_labels.astype(bool)==True]=behavior_names[k]
            
            colour_by="behaviors"


            palette = dict(zip(behavior_names, behavior_colors))
            palette[''] = "white"
            hue_order = [''] + behavior_names
        else:
            colour_by=colour_by[0]

        # Reduce the dimensionality of the embeddings using UMAP. Set n_neighbors to a large
        # value to see a more global picture
        reduced_embeddings = deepof.post_hoc.compute_UMAP(concat_embeddings, cluster_assignments, umap_random_state)
        #reduced_embeddings = reducers[1].fit_transform(
        #    reducers[0].fit_transform(concat_embeddings)
        #)

        # Generate unifier dataset using the reduced embeddings, experimental conditions
        # and the corresponding break lengths and cluster assignments

        
        lens = np.zeros(len(emb_to_plot), dtype=int)
        for i, key in enumerate(emb_to_plot.keys()):
            lens[i] = len(emb_to_plot[key])

        embedding_dataset = pd.DataFrame(
            {
                "UMAP-1": reduced_embeddings[:, 0],
                "UMAP-2": reduced_embeddings[:, 1],
                "exp_id": np.repeat(list(range(len(emb_to_plot))), lens),
                "confidence": confidence,
                "cluster": cluster_assignments,
                "experimental condition": np.repeat(concat_hue, lens),
                "behaviors": behavior_labels_fin
            }
        )

        # Filter values with low confidence
        embedding_dataset = embedding_dataset.loc[
            embedding_dataset.confidence > min_confidence
        ]

    else:

        # set aggregate_experiments default based on type of plot
        if (
            not aggregate_experiments or aggregate_experiments == "time on cluster"
        ) and sup_annots_to_plot is not None:
            aggregate_experiments = "mean"  # makes more sense to capture 0-1 behaviors
            print(
                f"\033[33mInfo! Set aggregate_experiments to -mean- since supervised annotations were given!\033[0m"
            )

        # Aggregate experiments by time on cluster
        if aggregate_experiments == "time on cluster":
            aggregated_embeddings = deepof.post_hoc.get_time_on_cluster(
                counts_to_plot, reduce_dim=True, bin_info=bin_info, roi_number=roi_number, animals_in_roi=animals_in_roi,
            )

        else:
            if emb_to_plot is not None:
                aggregated_embeddings = deepof.post_hoc.get_aggregated_embedding(
                    emb_to_plot, agg=aggregate_experiments, reduce_dim=True, bin_info=bin_info, roi_number=roi_number, animals_in_roi=animals_in_roi, roi_mode=roi_mode,
                )
            else:
                aggregated_embeddings = deepof.post_hoc.get_aggregated_embedding(
                    sup_annots_to_plot, agg=aggregate_experiments, reduce_dim=True, bin_info=bin_info, roi_number=roi_number, animals_in_roi=animals_in_roi, roi_mode=roi_mode,
                )

        # Generate unifier dataset using the reduced aggregated embeddings and experimental conditions
        embedding_dataset = pd.DataFrame(
            {
                "PCA-1": aggregated_embeddings[0],
                "PCA-2": aggregated_embeddings[1],
                "experimental condition": concat_hue,
            }
        )
        embedding_dataset=embedding_dataset.dropna()
        embedding_dataset.sort_values(by=embedding_dataset.columns[2], inplace=True)

        if normative_model:
            embedding_dataset, show, ax = plot_normative_log_likelihood(
                (embeddings if embeddings is not None else supervised_annotations),
                exp_condition,
                embedding_dataset,
                normative_model,
                ax,
                add_stats,
                verbose,
                hide_nonsignificant=hide_nonsignificant,
            )

    # set hue for plot
    if colour_by != "exp_condition" and aggregate_experiments:
        colour_by = "exp_condition"
        print(
            "\033[33mInfo! Set colour_by to {} as aggregate_experiments were given!\033[0m".format(
                colour_by
            )
        )
        hue = "experimental condition"
    elif aggregate_experiments or colour_by == "exp_condition":
        hue = "experimental condition"
    else:
        hue = colour_by

    # resort
    embedding_dataset.sort_values(by=embedding_dataset.columns[2], inplace=True)
    # Plot selected embeddings using the specified settings
    sns.scatterplot(
        data=embedding_dataset,
        x="{}-1".format("PCA" if aggregate_experiments else "UMAP"),
        y="{}-2".format("PCA" if aggregate_experiments else "UMAP"),
        ax=ax,
        hue=hue,
        hue_order=hue_order,
        size=None,
        s=(50 if not aggregate_experiments else 100),
        edgecolor="black",
        palette=palette,
    )

    if aggregate_experiments and show_aggregated_density:
        # group dataset according to all experiment condition combinations
        grouped = embedding_dataset.groupby("experimental condition", group_keys=True)
        # check colinearit for each condition combination
        is_colinear = False
        for key in grouped.groups.keys():
            data = np.array(grouped.get_group(key)[["PCA-1", "PCA-2"]])
            data -= data[0]
            if np.linalg.matrix_rank(data, tol=0.00001) < 2:
                is_colinear = True
                break
        # if no colinearity was detected, plot kdeplot
        if not (is_colinear):
            sns.kdeplot(
                data=embedding_dataset,
                x="PCA-1",
                y="PCA-2",
                hue="experimental condition",
                zorder=0,
                ax=ax,
            )
        else:
            warning_message = (
                "\033[38;5;208m\n"  # Set text color to orange
                "Warning! Failed to plot continuous probability density curve!\n"
                "Some Experimental condition combinations do not span at least two dimensions!\n"
                "This Error may happen due to an insufficient amount of data."
                "\033[0m"  # Reset text color
            )
            warnings.warn(warning_message)

    if not aggregate_experiments and colour_by in ["cluster"]:
        if ax is None:
            plt.legend("", frameon=False)
        else:
            ax.get_legend().remove()

    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_embeddings{}_colour={}_agg={}_min_conf={}_bin_size={}_bin_index={}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    colour_by,
                    aggregate_experiments,
                    min_confidence,
                    bin_size,
                    bin_index,
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    title = "deepOF - {}supervised {}embedding".format(
        ("un" if sup_annots_to_plot is None else ""),
        ("aggregated " if aggregate_experiments else ""),
    )
    if ax is not None or not show:
        ax.set_title(title, fontsize=15)

    else:
        plt.title(title, fontsize=15)
        plt.tight_layout()
        plt.show()



def return_embedding_evaluation(
    coordinates: "coordinates",
    embeddings: "table_dict",
    supervised_annotations: "table_dict",
    include_behaviors: list = None,
    window_size: int = None,
    alignment_mode: str = "any",
    minimum_number_of_positives: int = 200,
    normalize: bool = True,
    random_state: int = 0,
) -> "pd.DataFrame":
    """Return embedding-quality metrics for all detected binary behaviors.

    Computes compactness, logistic-regression separability (AP), and kNN
    label agreement for each binary behavior column found in
    *supervised_annotations*.

    Args:
        coordinates (coordinates): deepOF project.
        embeddings (table_dict): Experiment ID → embedding array (T, D).
        supervised_annotations (table_dict): Experiment ID → annotation DataFrame.
        include_behaviors (list): list of behaviors to include in evaluation. If None (default), a standard set is used: moving, stat-active, stat-passive, stat-lookaround, sniff-arena and climb-arena of every animal, plus nose2nose, sidebyside and following.
        window_size (int): window size used for the model. If None, size get'S estmated from difference in size of embeddings and supervised annotations.
        alignment_mode (str): How embedding windows and supervised detections should be aligned. Can be "center" (embedding window is labled as the behavior that occurs in its central frame) or "any" (embedding window is labled as the behavior(s) that occur in an of its frames). 
        minimum_number_of_positives (int): minimum number of frame-wise occurences of a behavior to perform analysis.
        normalize (bool): Normalizes ap and knn based on positive rate. 
        random_state (int): random state used for computations for reproducibility. Default is 0

    Returns:
        pd.DataFrame: One row per behavior with metric columns.
    """
    return deepof.visuals_utils._preprocess_embedding_evaluation(
        coordinates=coordinates,
        embeddings=embeddings,
        supervised_annotations=supervised_annotations,
        include_behaviors=include_behaviors,
        alignment_mode=alignment_mode,
        window_size=window_size,
        minimum_number_of_positives=minimum_number_of_positives,
        normalize=normalize,
        random_state=random_state,
    )


def plot_embedding_evaluation(
    coordinates: "coordinates",
    embeddings: "table_dict",
    supervised_annotations: "table_dict",
    include_behaviors: list = None,
    window_size: int = None,
    alignment_mode: str = "any",
    minimum_number_of_positives: int = 200,
    normalize: bool = True,
    random_state: int = 0,
    save: bool = False,
) -> plt.Figure:
    """Plot embedding-quality scores for all detected binary behaviors.

    Creates a grid of bar plots (one per behavior) showing compactness,
    average precision, and kNN agreement, all normalised to [0, 1].

    Args:
        coordinates (coordinates): deepOF project.
        embeddings (table_dict): Experiment ID → embedding array (T, D).
        supervised_annotations (table_dict): Experiment ID → annotation DataFrame.
        include_behaviors (list): list of behaviors to include in evaluation. If None (default), a standard set is used: moving, stat-active, stat-passive, stat-lookaround, sniff-arena and climb-arena of every animal, plus nose2nose, sidebyside and following.
        window_size(int): window size used for the model. If None, size get'S estmated from difference in size of embeddings and supervised annotations.
        alignment_mode (str): How embedding windows and supervised detections should be aligned. Can be "center" (embedding window is labled as the behavior that occurs in its central frame) or "any" (embedding window is labled as the behavior(s) that occur in an of its frames).         
        minimum_number_of_positives (int): minimum number of frame-wise occurences of a behavior to perform analysis.
        normalize (bool): Normalizes ap and knn based on positive rate. 
        random_state (int): random state used for computations for reproducibility. Default is 0
        save (bool): Saves a time-stamped vectorized version of the figure if True.


    Returns:
        matplotlib.figure.Figure: The figure containing the plots.
    """
    df = deepof.visuals_utils._preprocess_embedding_evaluation(
        coordinates=coordinates,
        embeddings=embeddings,
        supervised_annotations=supervised_annotations,
        include_behaviors=include_behaviors,
        window_size=window_size,
        alignment_mode=alignment_mode,
        minimum_number_of_positives=minimum_number_of_positives,
        normalize=normalize,
        random_state=random_state,
    )

    n_beh = len(df)
    if n_beh == 0:
        return None

    # Aim for a roughly square grid
    nrows,ncols=deepof.visuals_utils.get_square_shape_for_gridlike_plot(n_beh)

    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.8 * nrows))
    axes = np.atleast_2d(axes).ravel()

    colors =  ['#A52A2A', '#3A5A40','#A3B18A']
    labels = ["compact", "AP", "kNN"]

    for i, (_, row) in enumerate(df.iterrows()):
        ax = axes[i]
        beh = row["behavior"]

        # Compactness: lower → better; invert via 1/(1+x)
        comp_norm = row.get("trace_cov_pos_norm_global", np.nan)
        compact_good = (1.0 / (1.0 + comp_norm)) if np.isfinite(comp_norm) else np.nan

        ap = row.get("ap_mean", np.nan)
        knn_agree = row.get("pos_knn_agree_mean", np.nan)
 
        vals = np.array([compact_good, ap, knn_agree], dtype=float)

        ax.bar(np.arange(3), np.nan_to_num(vals, nan=0.0),
               color=colors, width=0.65, edgecolor="black", linewidth=0.8)

        for j, v in enumerate(vals):
            txt = "nan" if not np.isfinite(v) else f"{v:.2f}"
            ax.text(j, 0.02 + (0.0 if not np.isfinite(v) else v), txt,
                    ha="center", va="bottom", fontsize=9)

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("score (0–1)")
        ax.grid(axis="y", alpha=0.25)

        # Set title
        ax.set_title(beh)

    # Hide unused subplots
    for i in range(n_beh, len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_embedding_evaluation{}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    calendar.timegm(time.gmtime()),
                ),
            )
        )


def plot_cluster_number_selection(
    selection: pd.DataFrame,
    coordinates: coordinates = None,
    ax: Any = None,
    save: bool = False,
):
    """Plot the criteria of deepof.post_hoc.cluster_number_selection over the number of clusters, on top of each other.

    Every criterion is min-max normalized (its raw range is given in the legend); dotted vertical lines mark the K
    suggested by each criterion. For "combined", the final number of clusters after the split is shown on the top axis.

    Args:
        selection (pd.DataFrame): Output of deepof.post_hoc.cluster_number_selection.
        coordinates (coordinates): deepof.Coordinates object, only needed for saving.
        ax (plt.AxesSubplot): Axes to plot on; a new figure is created if None.
        save (bool): Saves the figure in the project's Figures folder (needs coordinates); a string is added to the
            file name.

    Returns:
        plt.AxesSubplot: The axes of the plot.
    """
    from matplotlib.ticker import MaxNLocator

    if save and coordinates is None:
        raise ValueError("Saving the plot needs the coordinates of the project.")
    show = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 5))

    k = selection["K"].to_numpy(dtype=float)
    suggested = selection.attrs.get("suggested", {})
    criteria = [
        ("explained_dispersion", "explained dispersion (knee)", "tab:blue", "-"),
        ("metastability", "metastability (knee)", "tab:orange", "-"),
        ("stability", "stability, ARI (maximum)", "tab:green", "-"),
        ("timescale_gap", "timescale gap (maximum)", "tab:purple", "-"),
        ("max_share", "largest cluster share", "tab:grey", "--"),
    ]
    for column, label, color, style in criteria:
        y = selection[column].to_numpy(dtype=float)
        ok = np.isfinite(y)
        if not ok.any():
            continue
        lo, hi = np.nanmin(y), np.nanmax(y)
        y_norm = (y - lo) / (hi - lo) if hi > lo else np.full_like(y, 0.5)
        ax.plot(k[ok], y_norm[ok], style, marker="o", markersize=3, color=color,
                label=f"{label} [{lo:.3g}, {hi:.3g}]")
        if column == "stability" and selection["stability_std"].notna().any() and hi > lo:
            std = selection["stability_std"].to_numpy(dtype=float) / (hi - lo)
            ax.fill_between(k[ok], np.clip(y_norm - std, 0, 1)[ok], np.clip(y_norm + std, 0, 1)[ok], color=color,
                            alpha=0.15, linewidth=0)
        if suggested.get(column) is not None:
            ax.axvline(suggested[column], color=color, linestyle=":", linewidth=1.5)

    method = selection.attrs.get("method", "")
    ax.set_xlabel("number of PCCA states before the split" if method == "combined" else "number of clusters")
    ax.set_ylabel("criterion (min-max normalized)")
    ax.set_title(f"Cluster number selection ({method}); dotted: suggestion per criterion")
    ax.set_ylim(-0.05, 1.05)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    if method == "combined" and (selection["n_clusters"] != selection["K"]).any():
        top = ax.secondary_xaxis("top")
        top.set_xticks(k)
        top.set_xticklabels([str(int(n)) if np.isfinite(n) else "" for n in selection["n_clusters"]], fontsize=7)
        top.set_xlabel("final number of clusters")

    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_cluster_number_selection{}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""), calendar.timegm(time.gmtime())
                ),
            )
        )
    if show:
        plt.show()
    return ax


def plot_training_metrics(log_summary: dict) -> dict:
    """Plot training curves from a log_summary dict.

    Plots model dependent metrics

    Args:
        log_summary (dict): log info dictionary output from model fitting.

    """
    plt.style.use("seaborn-v0_8-darkgrid")

    model_type = str(log_summary.get("model_type", "unknown"))
    figs = {}

    # ---------- Plot 1: alignment metrics ----------
    conf = np.asarray(log_summary.get("val", {}).get("conf_norm", []), dtype=float)
    bal = np.asarray(log_summary.get("val", {}).get("bal_norm", []), dtype=float)
    score = np.asarray(log_summary.get("val", {}).get("alignment_score", []), dtype=float)

    if score.size > 0 and np.isfinite(score).any():
        epochs = np.arange(1, score.size + 1)
        fig, ax = plt.subplots(figsize=(10, 4.6))

        ax.plot(epochs, conf, label="Confidence", color="#1f77b4", linewidth=2)
        ax.plot(epochs, bal, label="Balance", color="#ff7f0e", linewidth=2)
        ax.plot(epochs, score, label="Score (Alignment)", color="#2ca02c", linewidth=2)

        # Mark best score
        best_ep = int(np.nanargmax(score) + 1)
        best_val = float(np.nanmax(score))
        ax.scatter(best_ep, best_val, color="#2ca02c", s=80, zorder=5,
                   label=f"Best score = {best_val:.3f} @ Epoch {best_ep}")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Metric value")
        ax.set_title(f"Alignment metrics ({model_type})")
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        figs["alignment"] = fig


    # ---------- Plot 2: pos/neg similarities (contrastive only) ----------
    if model_type == "contrastive":
        tr_pos = np.asarray(log_summary.get("train", {}).get("pos_similarity", []), dtype=float)
        tr_neg = np.asarray(log_summary.get("train", {}).get("neg_similarity", []), dtype=float)
        va_pos = np.asarray(log_summary.get("val", {}).get("pos_similarity", []), dtype=float)
        va_neg = np.asarray(log_summary.get("val", {}).get("neg_similarity", []), dtype=float)

        n = max(tr_pos.size, tr_neg.size, va_pos.size, va_neg.size)
        if n > 0:
            fig, ax = plt.subplots(figsize=(10, 4.8))

            if tr_pos.size:
                ax.plot(np.arange(1, tr_pos.size + 1), tr_pos, label="Train +sim", color="#2ca02c", linewidth=2)
            if tr_neg.size:
                ax.plot(np.arange(1, tr_neg.size + 1), tr_neg, label="Train -sim", color="#d62728", linewidth=2)
            if va_pos.size:
                ax.plot(np.arange(1, va_pos.size + 1), va_pos, label="Val +sim", color="#2ca02c", linewidth=2, linestyle="--")
            if va_neg.size:
                ax.plot(np.arange(1, va_neg.size + 1), va_neg, label="Val -sim", color="#d62728", linewidth=2, linestyle="--")
            # Third view (time-shifted or negative augmentation): to its anchor, and among each other
            for phase, style in (("train", "-"), ("val", "--")):
                for key, label, color in (("v3_similarity", "view3 sim", "#ff7f0e"),
                                          ("v3v3_similarity", "view3-view3 sim", "#9467bd")):
                    values = np.asarray(log_summary.get(phase, {}).get(key, []), dtype=float)
                    if values.size and np.isfinite(values).any():
                        ax.plot(np.arange(1, values.size + 1), values, label=f"{phase.capitalize()} {label}",
                                color=color, linewidth=1.5, linestyle=style)

            # Mark best train separation (pos - neg)
            m = min(tr_pos.size, tr_neg.size)
            if m > 0 and np.isfinite(tr_pos[:m]).any() and np.isfinite(tr_neg[:m]).any():
                sep = tr_pos[:m] - tr_neg[:m]
                best_ep = int(np.nanargmax(sep) + 1)
                ax.vlines(best_ep, tr_neg[best_ep - 1], tr_pos[best_ep - 1],
                          colors="gray", linestyles=":", linewidth=2,
                          label=f"Best sep = {sep[best_ep - 1]:.3f} @ Epoch {best_ep}")

            ax.set_xlabel("Epoch")
            ax.set_ylabel("Similarity")
            ax.set_title("Positive vs negative similarities (train & val)")
            ax.legend(loc="best", frameon=True)
            fig.tight_layout()
            figs["similarities"] = fig

    # ---------- Plot 3: train vs validation loss ----------
    train_total = np.asarray(log_summary.get("train", {}).get("total_loss", []), dtype=float)
    val_total = np.asarray(log_summary.get("val", {}).get("total_loss", []), dtype=float)

    if train_total.size > 0 or val_total.size > 0:
        fig, ax = plt.subplots(figsize=(10, 4.8))
        if train_total.size > 0:
            ep_tr = np.arange(1, train_total.size + 1)
            ax.plot(ep_tr, train_total, label="Train loss", color="#1f77b4", linewidth=2)
        if val_total.size > 0:
            ep_va = np.arange(1, val_total.size + 1)
            ax.plot(ep_va, val_total, label="Validation loss", color="#ff7f0e", linewidth=2)

            # Mark best val loss
            if np.isfinite(val_total).any():
                best_ep = int(np.nanargmin(val_total) + 1)
                best_val = float(np.nanmin(val_total))
                ax.scatter(best_ep, best_val, color="#ff7f0e", s=80, zorder=5,
                           label=f"Best val loss = {best_val:.3f} @ Epoch {best_ep}")

        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"Train vs validation loss ({model_type})")
        ax.legend(loc="best", frameon=True)
        fig.tight_layout()
        figs["loss"] = fig


    return figs


# noinspection PyTypeChecker
def animate_skeleton(
    coordinates: coordinates,
    experiment_id: str,
    embeddings: table_dict = None,
    soft_counts: table_dict = None,
    # Time selection parameters
    bin_size: Union[int, str, None] = None,
    bin_index: Union[int, str, None] = None,
    precomputed_bins: Optional[np.ndarray] = None,
    start_marker: str = None,
    samples_max: int = 20000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: Optional[Union[str, Sequence[str]]] = None,
    in_roi_criterion: Union[str, Sequence[str]] = "Center",
    invert_roi: bool = False,
    # other parameters
    animal_id: Optional[Union[str, Sequence[str]]] = None,
    center: Union[str, bool] = "arena",
    align: Optional[str] = None,
    sampling_rate: Optional[float] = None,
    min_confidence: float = 0.0,
    min_bout_duration: Optional[int] = None,
    selected_cluster: Optional[np.ndarray] = None,
    display_arena: bool = True,
    legend: bool = True,
    umap_random_state: int = 0,
    save: Optional[Union[bool, str]] = None,
    dpi: int = 100,
):
    """Render a FuncAnimation object with embeddings and/or motion trajectories over time.

    Args:
        coordinates (coordinates): deepof Coordinates object.
        experiment_id (str): Name of the experiment to display.
        embeddings (table_dict): UMAP or latent embedding for each experiment. If not None, a second animation shows the embedding, colored by cluster if available.
        soft_counts (table_dict): soft cluster assignments for all instances in data. If provided together with selected_cluster, only instances of the specified
        bin_size (Union[int,str]): bin size for time filtering.
        component are rendered. Defaults to None. bin_size (Union[int, str, None]): bin size for time filtering.
        bin_index (Union[int, str, None]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray, optional): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.
        roi_number (int, optional): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded).
        animals_in_roi (str or list of str, optional): IDs of animals that need to be inside the active ROI. All frames in which any of the given animals are not inside the ROI get excluded.
        in_roi_criterion (str or list of str): Criterion for in-roi check: a single bodypart, a list of bodyparts or "all" bodyparts of a mouse.
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        animal_id (str or list of str, optional): ID list of animals to display. If None (default) it shows all animals.
        center (str or bool): Name of the body part to which the positions will be centered. If False, the raw data is returned; if 'arena' (default), coordinates are centered in the pitch.
        align (str, optional): Body part to which later processes will align the frames.
        sampling_rate (float, optional): Sampling rate for the video. If None is given, the same one as in the video recordings will be used.
        min_confidence (float): Minimum confidence threshold to render a cluster assignment bout.
        min_bout_duration (int, optional): Minimum number of frames to render a cluster assignment bout.
        selected_cluster (np.ndarray, optional): Cluster to filter.
        display_arena (bool): Whether to plot a dashed line with an overlying arena perimeter.
        legend (bool): Whether to add a color-coded legend to multi-animal plots.
        umap_random_state (int): Random state of Umap, default 0. If None, no fixed random state is selected (different U-map representation every time)
        save (bool or str, optional): If not None, save the animation. If a string is provided, it is added as a suffix in the auto-generated file name.
        dpi (int): Dots per inch of the figure to create.

    """
    # ----------------------------------------------------------------------
    # Initial check if enum-like inputs were given correctly
    # ----------------------------------------------------------------------
    _check_enum_inputs(
        coordinates,
        experiment_ids=experiment_id,
        start_markers=start_marker,
        animal_id=animal_id,
        center=center,
        roi_number=roi_number,
        in_roi_bodyparts=in_roi_criterion,
    )

    if selected_cluster is not None and embeddings is not None and soft_counts is None:
        raise ValueError("selected_cluster needs soft_counts.")

    # Small helper to normalize animal id arguments to a list of strings
    def _normalize_id_list(ids, default):
        if ids is None:
            return list(default)
        if isinstance(ids, str):
            return [ids]
        return list(ids)

    # Normalize animal ids
    if hasattr(coordinates, "_animal_ids"):
        all_animals = list(coordinates._animal_ids)
    else:
        all_animals = []

    animal_id = _normalize_id_list(animal_id, all_animals)
    animals_in_roi = _normalize_id_list(animals_in_roi, all_animals)

    # ----------------------------------------------------------------------
    # Time binning and ROI filtering
    # ----------------------------------------------------------------------
    tab_dict_for_binning = embeddings if embeddings is not None else None

    bin_info_time = _preprocess_time_bins(
        coordinates,
        bin_size,
        bin_index,
        precomputed_bins,
        start_marker=start_marker,
        samples_max=samples_max,
        tab_dict_for_binning=tab_dict_for_binning,
    )
    bin_info = _apply_rois_to_bin_info(
        coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi
    )

    # Get available frames to display based on binning
    if roi_number is None:
        frames = bin_info[experiment_id]["time"]
    else:
        # A pseudo behavior is constructed from the animal ids that contains all
        # ids intended to be inside the ROI.
        frames = get_behavior_frames_in_roi(
            "_".join(animals_in_roi) + "_",
            bin_info[experiment_id],
            animal_ids=animals_in_roi,
        )
        get_behavior_frames_in_roi._warning_issued = False

    # Convert frames to an integer numpy array for consistent indexing
    frames = np.asarray(frames, dtype=int)

    assert len(frames)>0, "The chosen combination of bins and ROIS did not yield any relevant frames to plot!"

    # ----------------------------------------------------------------------
    # Sampling rate & embedding data for the requested experiment
    # ----------------------------------------------------------------------
    if sampling_rate is None:
        sampling_rate = coordinates._frame_rate

    if embeddings is not None:
        cur_embeddings = get_dt(embeddings, experiment_id)
        # Without soft counts all frames form one cluster (embedding not colored by cluster; failed until 0.9.1)
        cur_soft_counts = (get_dt(soft_counts, experiment_id) if soft_counts is not None
                           else np.ones((cur_embeddings.shape[0], 1), dtype=np.float32))
    else:
        cur_embeddings = None
        cur_soft_counts = None

    # ----------------------------------------------------------------------
    # Coordinates preprocessing (centering, alignment, selection of animals)
    # ----------------------------------------------------------------------
    coords = coordinates.get_coords_at_key(
        center=center,
        align=align,
        scale=coordinates._scales[experiment_id],
        key=experiment_id,
        animals_in_roi=animal_id,
    )

    # If we also have embeddings, align coords length to embeddings length
    if cur_embeddings is not None:
        win_size = coords.shape[0] - cur_embeddings.shape[0]
        # Keep the center section
        coords = coords.iloc[win_size // 2 : -win_size // 2]

        # Apply frame selection to embeddings/soft_counts
        cur_embeddings = cur_embeddings[frames, :]
        cur_soft_counts = cur_soft_counts[frames, :]

    # Slice coords according to selected frame range
    coords = coords.iloc[frames, :]

    # ----------------------------------------------------------------------
    # Get output scale (use coords before possible cluster filtering)
    # ----------------------------------------------------------------------
    # Select x and y coordinates by MultiIndex level (level 1: 'x'/'y')
    coords_x_for_scale = coords.xs("x", level=1, axis=1).to_numpy()
    coords_y_for_scale = coords.xs("y", level=1, axis=1).to_numpy()

    x_dv = float(np.max(np.abs(coords_x_for_scale))) if coords_x_for_scale.size else 1.0
    y_dv = float(np.max(np.abs(coords_y_for_scale))) if coords_y_for_scale.size else 1.0

    # ----------------------------------------------------------------------
    # Embedding post-processing (UMAP etc.)
    # ----------------------------------------------------------------------
    if embeddings is not None:
        (
            coords,
            cur_embeddings,
            cluster_embedding,
            concat_embedding,
            hard_counts,
        ) = _process_animation_data(
            coords,
            cur_embeddings,
            cur_soft_counts,
            min_confidence,
            min_bout_duration,
            selected_cluster,
            umap_random_state=umap_random_state,
        )

    # After _process_animation_data, recompute the x/y arrays used for animation
    coords_x_df = coords.xs("x", level=1, axis=1)
    coords_y_df = coords.xs("y", level=1, axis=1)
    coords_x = coords_x_df.to_numpy()
    coords_y = coords_y_df.to_numpy()

    n_frames = coords.shape[0]

    # ----------------------------------------------------------------------
    # Define canvas
    # ----------------------------------------------------------------------
    fig = plt.figure(
        figsize=((16 if embeddings is not None else 8), 8),
        dpi=dpi,
    )

    # ----------------------------------------------------------------------
    # Embedding subplot (if provided)
    # ----------------------------------------------------------------------
    if embeddings is not None:
        ax1 = fig.add_subplot(121)

        # Background scatter of all valid embeddings
        _scatter_embeddings(concat_embedding, hard_counts, ax1, show=False)

        # Plot current position(s) as large markers
        umap_scatter = {}
        for i, emb in enumerate(cur_embeddings):
            # cur_embeddings is a list of arrays, each (n_frames, 2)
            umap_scatter[i] = ax1.scatter(
                emb[0, 0],
                emb[0, 1],
                color=(
                    "red"
                    if len(cur_embeddings) == 1
                    else list(sns.color_palette("tab10"))[i]
                ),
                s=200,
                linewidths=2,
                edgecolors="black",
            )

        ax1.set_title("UMAP projection of time embedding", fontsize=15)
        ax1.set_xlabel("UMAP-1")
        ax1.set_ylabel("UMAP-2")

    # ----------------------------------------------------------------------
    # Skeleton subplot
    # ----------------------------------------------------------------------
    ax2 = fig.add_subplot((122 if embeddings is not None else 111))

    # Plot initialization: first frame
    init_x = coords_x[0]
    init_y = coords_y[0]

    # If there are more than one animal in the representation, display each in a different color
    cmap_all = ListedColormap(
        sns.color_palette("tab10", len(coordinates._animal_ids))
    )
    positions = [coordinates._animal_ids.index(a) for a in animal_id]
    # Select colors for the requested animals in a stable way
    colors_all = list(cmap_all.colors)
    selected_colors = [colors_all[pos] for pos in positions]
    cmap = ListedColormap(selected_colors)

    # Compute hue: one value per point (bodypart) based on the animal id prefix
    x_columns = coords_x_df.columns.to_list()  # level-0 labels, e.g. 'B_Nose', 'W_Nose'
    hue = np.zeros(len(x_columns), dtype=int)
    for idx, aid in enumerate(animal_id):
        prefix = aid if aid.endswith("_") else f"{aid}_"
        mask = np.array([col.startswith(prefix) for col in x_columns], dtype=bool)
        hue[mask] = idx

    # Polygons per animal
    polygons = [_get_polygon_coords(coords, aid) for aid in animal_id]

    # Create legend only once, using the selected colors
    if legend:
        custom_labels = [
            ax2.scatter([], [], color=selected_colors[i], lw=3)
            for i in range(len(animal_id))
        ]
        ax2.legend(custom_labels, animal_id, loc="upper right")

    # Main scatter for bodyparts
    skeleton_scatter = ax2.scatter(
        x=init_x,
        y=init_y,
        cmap=cmap,
        c=hue,
        label="Original",
    )

    # Create polygon patches and tail lines, and keep explicit handles
    head_patches = []
    body_patches = []
    tail_lines = []

    for p, poly in enumerate(polygons):
        head = poly[0][0, :].reshape(-1, 2)
        body = poly[1][0, :].reshape(-1, 2)
        tail = poly[2][0, :].reshape(-1, 2)

        head_patch = patches.Polygon(
            head,
            closed=True,
            fc=selected_colors[p],
            ec=selected_colors[p],
            alpha=0.5,
        )
        body_patch = patches.Polygon(
            body,
            closed=True,
            fc=selected_colors[p],
            ec=selected_colors[p],
            alpha=0.5,
        )
        ax2.add_patch(head_patch)
        ax2.add_patch(body_patch)

        (tail_line,) = ax2.plot(
            tail[:, 0],
            tail[:, 1],
            color=selected_colors[p],
        )

        head_patches.append(head_patch)
        body_patches.append(body_patch)
        tail_lines.append(tail_line)

    if display_arena and center in [False, "arena"] and align is None:
        plot_arena(coordinates, center, "black", ax2, key=experiment_id)

    # ----------------------------------------------------------------------
    # Animation update function
    # ----------------------------------------------------------------------
    def animation_frame(i):
        # Update UMAP scatter(s) if present
        if embeddings is not None:
            for j, scatter in umap_scatter.items():
                umap_x = cluster_embedding[j][i, 0]
                umap_y = cluster_embedding[j][i, 1]
                scatter.set_offsets(np.c_[umap_x, umap_y])

        # Update skeleton scatter plot
        x = coords_x[i]
        y = coords_y[i]
        skeleton_scatter.set_offsets(np.c_[x, y])

        # Update polygons and tails
        for p, poly in enumerate(polygons):
            head = poly[0][i, :].reshape(-1, 2)
            body = poly[1][i, :].reshape(-1, 2)
            tail = poly[2][i, :].reshape(-1, 2)

            head_patches[p].set_xy(head)
            body_patches[p].set_xy(body)
            tail_lines[p].set_data(tail[:, 0], tail[:, 1])

        if embeddings is not None:
            # Return artists for completeness; FuncAnimation does not use them
            return tuple(umap_scatter.values()) + (skeleton_scatter,)
        return (skeleton_scatter,)

    # ----------------------------------------------------------------------
    # Build animation
    # ----------------------------------------------------------------------
    animation = FuncAnimation(
        fig,
        func=animation_frame,
        frames=n_frames,
        interval=int(round(1000.0 / sampling_rate)),
    )

    ax2.set_title(
        f"deepOF animation - {(f'{str(animal_id)} - ')}{experiment_id}",
        fontsize=15,
    )
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")

    if center not in [False, "arena"]:
        ax2.set_xlim(-1.5 * x_dv, 1.5 * x_dv)
        ax2.set_ylim(-1.5 * y_dv, 1.5 * y_dv)

    ax2.invert_yaxis()
    plt.tight_layout()

    # ----------------------------------------------------------------------
    # Ensure matplotlib can locate ffmpeg (fall back to bundled imageio-ffmpeg)
    # ----------------------------------------------------------------------
    import shutil
    ffmpeg_path = plt.rcParams.get("animation.ffmpeg_path", "ffmpeg")
    if not os.path.isabs(ffmpeg_path):
        found = shutil.which(ffmpeg_path)
        if found:
            plt.rcParams["animation.ffmpeg_path"] = os.path.abspath(found)
        else:
            try:
                import imageio_ffmpeg
                plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                pass

    # ----------------------------------------------------------------------
    # Optional saving
    # ----------------------------------------------------------------------
    if save is not None:
        save_path = os.path.join(
            coordinates._project_path,
            coordinates._project_name,
            "Out_videos",
            "deepof_embedding_animation{}_{}_start{}-duration{}_{}.mp4".format(
                (f"_{save}" if isinstance(save, str) else ""),
                (
                    f"cluster={selected_cluster}"
                    if selected_cluster is not None
                    else experiment_id
                ),
                str(bin_index) if bin_index is not None else "",
                str(bin_size) if bin_size is not None else "",
                calendar.timegm(time.gmtime()),
            ),
        )

        writer = FFMpegWriter(fps=int(round(sampling_rate)))
        animation.save(save_path, writer=writer)

    return animation.to_html5_video()


@_suppress_warning(
    [
        "iteritems is deprecated and will be removed in a future version. Use .items instead."
    ]
)
def plot_cluster_detection_performance(
    coordinates: coordinates,
    chunk_stats: pd.DataFrame,
    cluster_gbm_performance: dict,
    hard_counts: np.ndarray,
    groups: list,
    save: bool = False,
    visualization: str = "confusion_matrix",
    ax: plt.Axes = None,
):
    """Plot either a confusion matrix or a bar chart with balanced accuracy for cluster detection cross validated models.

    Designed to be run after deepof.post_hoc.train_supervised_cluster_detectors (see documentation for details).

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        chunk_stats (pd.DataFrame): table with descriptive statistics for a series of sequences ('chunks').
        cluster_gbm_performance (dict): cross-validated dictionary containing trained estimators and performance metrics.
        hard_counts (np.ndarray): cluster assignments for the corresponding 'chunk_stats' table.
        groups (list): cross-validation indices. Data from the same animal are never shared between train and test sets.
        save (bool): name of the file where to save the produced figure.
        visualization (str): plot to render. Must be one of 'confusion_matrix', or 'balanced_accuracy'.
        ax (plt.Axes): axis where to plot the figure. If None, a new figure is created.

    """
    _check_enum_inputs(
        coordinates,
        origin="plot_cluster_detection_performance",
        visualization=visualization,
    )

    n_clusters = len(np.unique(hard_counts))
    confusion_matrices = []

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 10))

    for clf, fold in zip(cluster_gbm_performance["estimator"], groups):
        cm = confusion_matrix(
            hard_counts.values[fold[1]],
            clf.predict(chunk_stats.values[fold[1]]),
            labels=np.unique(hard_counts),
        )

        confusion_matrices.append(cm)

    cluster_names = ["cluster {}".format(i) for i in sorted(list(set(hard_counts)))]

    if visualization == "confusion_matrix":

        cm = np.stack(confusion_matrices).sum(axis=0)
        cm = cm / cm.sum(axis=1)[:, np.newaxis]
        cm = pd.DataFrame(cm, index=cluster_names, columns=cluster_names)

        # Cluster rows and columns and reorder to put closer similar clusters
        row_link = linkage(
            cm, method="average", metric="euclidean"
        )  # computing the linkage
        row_order = dendrogram(row_link, no_plot=True)["leaves"]
        cm = cm.iloc[row_order, row_order]

        ax.set_title("Confusion matrix for multiclass state prediction")
        sns.heatmap(cm, annot=True, cmap="Blues", ax=ax)
        ax.set_yticks(ax.get_yticks(), ax.get_yticklabels(), rotation=0)

    elif visualization == "balanced_accuracy":

        def compute_balanced_accuracy(cm, cluster_index):
            """

            Compute balanced accuracy for a specific cluster given a confusion matrix.

            Formula: ((( TP / (TP+FN) + (TN/(TN+FP))) / 2

            """
            TP = cm[cluster_index, cluster_index]
            FP = cm[:, cluster_index].sum() - TP
            FN = cm[cluster_index, :].sum() - TP
            TN = cm.sum() - TP - FP - FN

            return ((TP / (TP + FN)) + (TN / (TN + FP))) / 2

        dataset = defaultdict(list)

        for cluster in range(n_clusters):
            for cm in confusion_matrices:
                ba = compute_balanced_accuracy(cm, cluster)
                dataset[cluster].append(ba)

        dataset = pd.DataFrame(dataset)

        ax.set_title("Supervised cluster mapping performance")
        xticklabels = [str(column) for column in dataset.columns]

        # both throw iteritems deprecation warning
        with deepof.utils._local_np_seed(42):
            sns.barplot(
                data=dataset, ci=95, color=sns.color_palette("Blues").as_hex()[-3], ax=ax
            )
            sns.stripplot(data=dataset, color="black", ax=ax)

        ax.axhline(1 / n_clusters, linestyle="--", color="black")
        ax.set_ylim(0, 1)

        ax.set_xlabel("Cluster")
        ax.set_xticklabels(xticklabels)
        ax.set_ylabel("Balanced accuracy")

    else:
        raise ValueError(
            "Invalid plot selected. Visualization should be one of 'confusion_matrix' or 'balanced_accuracy'. See documentation for details."
        )

    if ax is None:
        plt.tight_layout()

    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_supervised_cluster_detection_type={}{}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    visualization,
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    if ax is None:
        plt.show()


@_suppress_warning(
    [
        "No data for colormapping provided via 'c'. Parameters 'vmin', 'vmax' will be ignored"
    ]
)
def plot_shap_swarm_per_cluster(
    coordinates: coordinates,
    data_to_explain: pd.DataFrame,
    shap_values: list,
    cluster: Union[str, int] = "all",
    max_display: int = 10,
    save: str = False,
    show: bool = True,
    random_state: Optional[int] = 42,
):
    """Plot a swarm plot of the SHAP values for a given cluster.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        data_to_explain (pd.DataFrame): table with descriptive statistics for a series of sequences ('chunks').
        shap_values (list): shap_values per cluster.
        cluster (int): cluster to plot. If "all" (default) global feature importance across all clusters is depicted in a bar chart.
        max_display (int): maximum number of features to display.
        save (str): if provided, saves the figure to the specified file.
        show (bool): if True, shows the figure.
        random_state (int, optional): random seed used for SHAP swarm jitter. Defaults to 42.

    """
    shap_vals = copy.deepcopy(shap_values)

    if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
        shap_vals = [shap_vals[:, :, k] for k in range(shap_vals.shape[2])]

    if cluster != "all":
        shap_vals = shap_vals[cluster]

    if cluster == "all" and isinstance(shap_vals, list) and len(shap_vals) > 1:
        # Ordered multi-class bar chart with a 0..K-1 cluster color axis (avoids SHAP legend overflow)
        n_classes = len(shap_vals)
        mean_abs = np.vstack([np.mean(np.abs(np.asarray(sv)), axis=0) for sv in shap_vals])
        total_imp = mean_abs.sum(axis=0)
        n_show = min(max_display, mean_abs.shape[1])
        order = np.argsort(total_imp)[-n_show:]
        labels = [str(col) for col in data_to_explain.columns[order]]

        colors = plt.get_cmap("turbo")(np.linspace(0.05, 0.95, n_classes))
        cmap = ListedColormap(colors)

        fig, ax = plt.subplots(figsize=(8.0, max(3.5, 0.45 * n_show + 1.2)))
        y_pos = np.arange(n_show)
        left = np.zeros(n_show)
        for cls_idx in range(n_classes):
            vals = mean_abs[cls_idx, order]
            ax.barh(y_pos, vals, left=left, height=0.72, color=colors[cls_idx], edgecolor="none")
            left += vals

        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_ylim(-0.6, n_show - 0.4)
        ax.set_xlabel("mean(|SHAP value|) (average impact on model output magnitude)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        norm = BoundaryNorm(np.arange(n_classes + 1) - 0.5, n_classes)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, pad=0.02, aspect=28)
        cbar.set_label("Cluster")
        tick_step = 1 if n_classes <= 15 else max(1, int(np.ceil(n_classes / 10)))
        ticks = list(range(0, n_classes, tick_step))
        if (n_classes - 1) not in ticks:
            ticks.append(n_classes - 1)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([str(t) for t in ticks])
        fig.tight_layout()
    else:
        with deepof.utils._local_np_seed(random_state):
            shap.summary_plot(
                shap_vals,
                data_to_explain,
                max_display=max_display,
                show=False,
                feature_names=data_to_explain.columns,
            )

    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_supervised_cluster_detection_SHAP_cluster={}{}_{}.pdf".format(
                    cluster,
                    (f"_{save}" if isinstance(save, str) else ""),
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    if show:
        plt.show()


def export_annotated_video(
    coordinates: coordinates,
    soft_counts: dict = None,
    supervised_annotations: table_dict = None,
    # Time selection parameters
    bin_size: Union[int, str] = None,
    bin_index: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    frame_limit_per_video: int = None,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    #others
    behaviors: list = None,
    experiment_id: str = None,
    min_confidence: float = 0.75,
    min_bout_duration: int = None,
    display_time: bool = False,
    display_counter: bool = False,
    display_arena: bool = False,
    display_markers: bool = False,
    display_mouse_labels: bool = False,
    display_roi: int = None,
    exp_conditions: dict = {},
    cluster_names: str = None,
    random_state: int = 0,
    window_size: int = None,
):
    """Export annotated videos from both supervised and unsupervised pipelines.

    Args:
        coordinates (coordinates): coordinates object for the current project. Used to get video paths.
        soft_counts (dict): dictionary with soft_counts per experiment.
        supervised_annotations (table_dict): table dict with supervised annotations per experiment.
        bin_size (Union[int,str]): bin size for time filtering.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        frame_limit_per_video (int): number of frames to render per video. If None, all frames are included for all videos.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded)       
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                                                  
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse           
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        behaviors (list): Behaviors or Clusters to that get exported. If none is given, all are exported for softcounts and only nose2nose is exported for supervised annotations. If multiple behaviors are given as a list, one video can get annotated with multiple different behaviors
        experiment_id (str): if provided, data coming from a particular experiment is used. If not, all experiments are exported.
        min_confidence (float): minimum confidence threshold for a frame to be considered part of a cluster.
        min_bout_duration (int): Minimum number of frames to render a cluster assignment bout.
        display_time (bool): Displays current time in top left corner of the video frame
        display_counter (bool): Displays event counter for each displayed event.
        display_arena (bool): Displays arena for each video.
        display_markers (bool): Displays mouse body parts on top of the mice.
        display_mouse_labels (bool): Displays identities of the mice
        display_roi (int): roi to display, default is None
        exp_conditions (dict): if provided, data coming from a particular condition is used. If not, all conditions are exported. If a dictionary with more than one entry is provided, the intersection of all conditions (i.e. male, stressed) is used.
        cluster_names (dict): dictionary with user-defined names for each cluster (useful to output interpretation).
        random_state (int): Only for the video per cluster (experiment_id=None): if an experiment has more matching frames than frame_limit_per_video, whole bouts are drawn at random over the whole recording with this seed (reproducible). Default 0.
        window_size (int): Only for soft_counts: frames per window of the model (model.window_size). Soft counts have one row per window (row i describes the frames i .. i + window_size - 1); every row is shown at the centre frame of its window (deepof.utils.frame_aligned; time bins and ROIs then refer to these frames). None (default): the window size stored with the soft counts, else the difference of each table to its video length.

    """
    assert min_confidence <= 1 and min_confidence >= 0, "\"min_confidence\" needs to be within a range from 0 to 1"
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        start_markers=start_marker,
        soft_counts=soft_counts,
        experiment_ids=experiment_id,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode=roi_mode,
        in_roi_bodyparts=in_roi_criterion,
        behaviors=behaviors,
    )
    if isinstance(behaviors, str):
        behaviors=[behaviors]
    if  behaviors is not None and all([behavior_to_plot in coordinates._animal_ids for behavior_to_plot in behaviors]) and len(np.unique(behaviors))==len(behaviors):
        behaviors, _ = deepof.visuals_utils.generate_behavior_combinations(behaviors, custom_behaviors=coordinates._custom_behaviors)
    # Create video config
    video_export_config = VideoExportConfig(
        display_time=display_time,
        display_counter=display_counter,
        display_arena=display_arena,
        display_markers=display_markers,
        display_mouse_labels=display_mouse_labels,
        display_roi=display_roi,
        supervised_export=supervised_annotations is not None,
    )   

    if animals_in_roi is None or roi_mode=="behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For the video export animal_id is only relevant if a ROI was selected!\033[0m'
        )

    # Create output directory if it doesn't exist
    proj_path = os.path.join(coordinates._project_path, coordinates._project_name)
    out_path = os.path.join(proj_path, "Out_videos")
    if not os.path.exists(out_path):
        os.mkdir(out_path)

    # If no bout duration is provided, use half the frame rate
    if min_bout_duration is None:
        min_bout_duration = int(np.round(coordinates._frame_rate // 2))  
    
    # set cluster names dependend on tab dict type (supervised or soft counts)
    if soft_counts is not None:

        first_key = list(soft_counts.keys())[0]
        first_n_cols = get_dt(soft_counts, first_key, only_metainfo=True)["num_cols"]

        if cluster_names is None or behaviors is None or len(cluster_names) != len(behaviors):
            cluster_names = behaviors
        #unify tab_dict name
        tab_dict=soft_counts
        # one row per window of the model: shown at the centre frame of its window (until 2026-11-22 at its first frame,
        # i.e. half a window too early)
        windows = deepof.export_video.soft_count_windows(coordinates, soft_counts, window_size)

    else:
        first_key=list(supervised_annotations.keys())[0]
        if cluster_names is None or len(cluster_names) != len(behaviors):
            cluster_names = behaviors
        tab_dict=supervised_annotations
        windows = None

    #preprocess time bins (soft counts: over the frames of the videos, as the rows are shown frame-aligned)
    bin_info_time = _preprocess_time_bins(
        coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker,
        tab_dict_for_binning=None if windows else tab_dict, samples_max=np.inf,
        align_lengths=False,  # every video keeps its full selected range (no cut to the shortest experiment)
        )
    
    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)
    
    # special case: an experiment id was given
    if experiment_id is not None:

        # get current tab and video path
        cur_tab=copy.deepcopy(get_dt(tab_dict, experiment_id))

        # Reformat current tab into data table with cluster names as column names
        if soft_counts is not None:
            all_cluster_names = ["Cluster_" + str(k) for k in range(first_n_cols)]
            cur_tab=pd.DataFrame(cur_tab,columns=all_cluster_names)
            if windows.get(experiment_id, 1) > 1:  # one row per frame, every row at the centre of its window
                cur_tab = deepof.utils.frame_aligned(
                    cur_tab, deepof.export_video.video_frames(coordinates, experiment_id), windows[experiment_id])

        # Set default behavior if no behaviors were given
        if behaviors is None and supervised_annotations is not None:
            behaviors = [cur_tab.columns[0]]
            print(
            f'\033[33mInfo! No supervised behaviors selected, default to {cur_tab.columns[0]}! (enter "all" if you want all behaviors exported)\033[0m'
            )
        elif "all" in behaviors and supervised_annotations is not None:
            behaviors = list(cur_tab.columns) 
            behaviors = [behavior for behavior in behaviors if not behavior.endswith(tuple(CONTINUOUS_BEHAVIORS+coordinates._custom_continuous_behavior_names))]
            cluster_names = behaviors
        elif behaviors is None:
            behaviors = list(cur_tab.columns)

        # Filter out low certainty behaviors (only relevant in unsupervised case)
        behavior_mask, _ = deepof.utils.get_behavior_mask_and_confidence(
            cur_tab, behaviors, video_export_config.supervised_export
        )
        cur_tab=cur_tab[behavior_mask][behavior_mask.columns]
        
        # Get frames for this experiment id
        if roi_number is not None:
            if roi_mode == "behaviorwise":
                behavior_in=behaviors[0]
                if len(behaviors)>1:
                    print('\033[33mInfo! The first behavior was automatically chosen for ROI application!\033[0m')
            else:
                behavior_in=None
            frames=get_behavior_frames_in_roi(behavior=behavior_in, local_bin_info=bin_info[experiment_id], animal_ids=animals_in_roi)
        else:
            frames=bin_info[experiment_id]["time"]     

        # Handle frame defaults
        if frame_limit_per_video is None:
            frame_limit_per_video = np.inf

        if len(frames) >= frame_limit_per_video:
                frames = frames[0:frame_limit_per_video]

        video = output_annotated_video(
            coordinates=coordinates,
            experiment_id=experiment_id,                
            tab=cur_tab,
            behaviors=behaviors,
            video_export_config=video_export_config,
            frames=frames,
            out_path=out_path,
            behaviors_renamed=cluster_names

        )
        get_behavior_frames_in_roi._warning_issued = False

        return video

    else:
        # If experiment_id is not provided, output a video per cluster for each experiment
        if frame_limit_per_video is None:
            frame_limit_per_video = 250

        output_videos_per_cluster(
            coordinates,
            exp_conditions,
            tab_dict,
            behaviors,
            behaviors_renamed=cluster_names,
            single_output_resolution=(500, 500),
            frame_limit_per_video=frame_limit_per_video,
            bin_info=bin_info,
            roi_number=roi_number,
            animals_in_roi=animals_in_roi,
            min_confidence=min_confidence,
            min_bout_duration=min_bout_duration,
            out_path=out_path,
            video_export_config=video_export_config,
            roi_mode=roi_mode,
            random_state=random_state,
            window_sizes=windows,
        )

        return None


def plot_distance_between_conditions(
    # Model selection parameters
    coordinates: coordinates,
    embedding: dict,
    soft_counts: dict,
    exp_condition: str,
    condition_source: str = "composition",
    embedding_aggregation_method: str = "median",
    distance_metric: str = "wasserstein",
    n_jobs: int = -1,
    save: bool = False,
    ax: Any = None,
):
    """Plot the distance between conditions across a growing time window.

    Finds an optimal separation binning based on the distance between conditions, and plots it across all non-overlapping bins.
    Useful, for example, to measure habituation over time.

    Args:
        coordinates (coordinates): coordinates object for the current project. Used to get video paths.
        embedding (dict): embedding object for the current project. Used to get video paths.
        soft_counts (dict): dictionary with soft_counts per experiment.
        exp_condition (str): experimental condition to use for the distance calculation.
        condition_source (str): Only relevant with animal-level conditions: which condition a video gets. "composition" (default; the shared value, or e.g. "control+stressed" for mixed videos), "exclude_mixed" (leave out videos whose animals have different values) or an animal id (e.g. "B"; the condition of that animal).
        embedding_aggregation_method (str): method to use for aggregating the embedding. Options are 'time_on_cluster' and 'mean'.
        distance_metric (str): distance metric to use for the distance calculation. Options are 'wasserstein' and 'euclidean'.
        n_jobs (int): number of jobs to use for the distance calculation.
        save (bool): if True, saves the figure to the project directory.
        ax (plt.AxesSubplot): axes where to plot the current figure. If not provided, new figure will be created.

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        exp_condition=exp_condition,
    )

    # One condition per video; videos left out by condition_source (e.g. "exclude_mixed") are removed from the data
    exp_conditions = deepof.conditions.video_conditions(coordinates.get_exp_conditions, exp_condition, coordinates.get_animal_conditions, condition_source)
    embedding = deepof.visuals_utils._keep_videos(embedding, exp_conditions.keys())
    soft_counts = deepof.visuals_utils._keep_videos(soft_counts, exp_conditions.keys())

    min_len=np.min([get_dt(soft_counts, key, only_metainfo=True)['num_rows'] for key in soft_counts.keys()])

    # Get distance between distributions across the growing window
    distance_array = deepof.post_hoc.condition_distance_binning(
        embedding,
        soft_counts,
        exp_conditions,
        int(np.round(10 * coordinates._frame_rate)),
        min_len,
        int(np.round(coordinates._frame_rate)),
        agg=embedding_aggregation_method,
        metric=distance_metric,
        n_jobs=n_jobs,
    )

    optimal_bin = np.argmax(savgol_filter(distance_array, 10, 2)) + 10
    print("Found an optimal_bin at {} seconds".format(optimal_bin))

    distance_per_bin = deepof.post_hoc.condition_distance_binning(
        embedding,
        soft_counts,
        exp_conditions,
        int(np.round(10 * coordinates._frame_rate)),
        min_len,
        int(np.round(optimal_bin * coordinates._frame_rate)),
        agg=embedding_aggregation_method,
        scan_mode="per-bin",
        metric=distance_metric,
        n_jobs=n_jobs,
    )

    # Concatenate both arrays and create a px compatible data frame
    distance_df = pd.DataFrame(
        {
            exp_condition: distance_array,
            "Time": np.linspace(
                10,
                min_len,
                len(distance_array),
            )
            / coordinates._frame_rate,
        }
    ).melt(
        id_vars=["Time"],
        value_name=distance_metric,
        var_name="experimental setting",
    )

    bin_distance_df = pd.DataFrame(
        {
            exp_condition: distance_per_bin,
            "Time": np.concatenate(
                [
                    optimal_bin * np.arange(1, len(distance_per_bin)),
                    [
                        min_len
                        / coordinates._frame_rate
                    ],
                ]
            ),
        }
    ).melt(
        id_vars=["Time"],
        value_name=distance_metric,
        var_name="experimental setting",
    )

    # Plot the obtained distance array
    sns.lineplot(
        data=distance_df,
        x="Time",
        y=distance_metric,
        color="#d6dbd2",
        ax=ax,
    )
    sns.lineplot(
        data=bin_distance_df,
        x="Time",
        y=distance_metric,
        color="#0b7189",
        zorder=100,
        ax=ax,
    )
    sns.scatterplot(
        data=bin_distance_df,
        x="Time",
        y=distance_metric,
        color="#0b7189",
        s=200,
        linewidth=1,
        zorder=100,
        ax=ax,
    )

    if ax is None:
        plt.title("deepOF - distance between conditions")
        plt.xlim(0, len(distance_array) + coordinates._frame_rate)
        plt.tight_layout()

    if save:  # pragma: no cover
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_distance_between_conditions_{}{}_{}_{}_{}.pdf".format(
                    exp_condition,
                    embedding_aggregation_method,
                    distance_metric,
                    (f"_{save}" if isinstance(save, str) else ""),
                    calendar.timegm(time.gmtime()),
                ),
            )
        )


@_suppress_warning(
    warn_messages=["Info! At least one of the selected groups has only one element!"],
    do_what=["once"]
)
def plot_behavior_trends(
    coordinates: coordinates,
    embeddings: table_dict = None,
    soft_counts: table_dict = None,
    supervised_annotations: table_dict = None,
    # Time selection parameters
    N_time_bins: int = 24,
    custom_time_bins: List[List[Union[int, str]]] = None,
    start_marker: str = None,
    samples_max=2000000,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Visualization
    hide_time_bins: List[bool] = None,
    polar_depiction: bool = True,
    show_histogram: bool = True,
    exp_condition: str = None,
    condition_values: list = None,
    pair_policy: str = "composition",
    behaviors_to_plot: str = None,
    normalize: bool = False,
    add_stats: str = "Mann-Whitney",
    hide_nonsignificant: bool = False,
    error_bars: str = "sem",
    unit_time: str = "s",
    ax: Any = None,
    save: bool = False,
):
    """
    Creates a polar plot or histogram of behavioral data over time.

    Args:
    coordinates (coordinates): deepOF project containing the stored data.
    embeddings (table_dict): table dict with neural embeddings per animal experiment across time.
    soft_counts (table_dict): table dict with soft cluster assignments per animal experiment across time.
    supervised_annotations (table_dict): Table dict with supervised annotations per video.
    N_time_bins (int): Number of time bins for data separation. Defaults to 24.
    custom_time_bins (List[List[Union[int,str]]]): Custom time bins array consisting of pairs of start- and stop positions given as integers or time strings. Overrides N_time_bins if provided.
    start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
    samples_max (int): Maximum number of samples taken per time bin to avoid excessive computation times. If a bin has more rows, the data is downsampled accordingly.
    roi_number (int): Number of the ROI that should be used for the plot (all behavior that occurs outside of the ROI gets excluded)       
    animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                                                  
    roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                
    in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse    
    invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
    hide_time_bins (List[bool]): List of booleans denoting which bins should be visible (False) or hidden (True). Defaults to displaying all time bins.    
    polar_depiction (bool): if True, display as polar plot. Defaults to True.
    show_histogram (bool): If True, displays histogram with rough effect size estimations. Defaults to True.
    exp_condition (str): Experimental condition to compare.
    condition_values (list): List of two strings containing the condition values to compare.
    pair_policy (str): Only for supervised annotations with animal-level conditions, where behaviors are attributed to the condition of the animal(s) involved and can be given pooled over animals (e.g. "climb-arena"). Sets how undirected pair behaviors are handled: "composition" (default), "both" or "exclude_mixed". Directed pair behaviors always count for the actor.
    behaviors_to_plot (Union[str, list]): Behavior(s) to plot. With several behaviors (or animal ids, which select all behaviors of these animals), one subplot per behavior is created and no statistics are computed. With animal-level conditions, behaviors can also be given pooled over animals (e.g. "climb-arena").
    normalize (bool): If True, shows time on cluster relative to bin length instead of total time on cluster. Speed is always averaged. Defaults to False.
    add_stats (str): test to use. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.
    hide_nonsignificant (bool): If True, only significant comparisons (after the multiple testing correction) are labeled. Defaults to False.
    error_bars (str): Type of error bars to display (either standard deviation ("std") or standard error ("sem")). Defaults to standard error.
    unit_time (str): Time unit (frames, seconds, minutes, hours) to display the result in 
    ax (Any): Matplotlib axis for plotting. If None, creates a new figure.
    save (bool): If True, saves the plot to a file. Defaults to False.
    """


    # Initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        supervised_annotations=supervised_annotations,
        soft_counts=soft_counts,
        exp_condition=exp_condition,
        condition_values=condition_values,
        start_markers=start_marker,
        behaviors=behaviors_to_plot,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode=roi_mode,
        in_roi_bodyparts=in_roi_criterion,
    )
    if isinstance(behaviors_to_plot, str):
        behaviors_to_plot=[behaviors_to_plot]
    if  all([behavior_to_plot in coordinates._animal_ids for behavior_to_plot in behaviors_to_plot]) and len(np.unique(behaviors_to_plot))==len(behaviors_to_plot):
        behaviors_to_plot, _ = deepof.visuals_utils.generate_behavior_combinations(behaviors_to_plot, custom_behaviors=coordinates._custom_behaviors)
    if animals_in_roi is None or roi_mode == "behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animal_id is only relevant if a ROI was selected!\033[0m'
        )
    if add_stats and len(behaviors_to_plot)>1:
        print(
        '\033[33mInfo! No statistics are calculated for explorative multi-behavior plot setting.\033[0m'
        )
        add_stats=False  

    #####
    # Set defaults based on inputs
    #####

    # Init exp_condition if not given
    if not exp_condition:
        assert coordinates.get_exp_conditions is not None, "Please load your experiment conditions first!"
        exp_condition = coordinates.get_exp_conditions[
            next(iter(coordinates.get_exp_conditions))
        ].columns[0]

    # Init condition_values if not given
    # With animal-level conditions, supervised behaviors are attributed to the condition of the animal(s) involved
    animal_level = supervised_annotations is not None and coordinates.get_animal_conditions is not None
    if animal_level:
        supervised_columns = get_dt(supervised_annotations, list(supervised_annotations.keys())[0], only_metainfo=True)["columns"]
        behavior_columns = {
            b: deepof.conditions.expand_behaviors([b], supervised_columns, coordinates._animal_ids)
            for b in behaviors_to_plot
        }
    if not condition_values:
        if animal_level:
            # conditions that actually occur for the selected behaviors, e.g. only the actor's for "B_W_nose2body"
            condition_values = deepof.conditions.condition_labels_of_columns(
                [c for cols in behavior_columns.values() for c in cols], supervised_columns,
                coordinates.get_animal_conditions, exp_condition, coordinates._animal_ids, pair_policy,
            )
        else:
            condition_values = coordinates.get_condition_values(exp_condition, level="video")
    if len(condition_values) > 2:
        condition_values = condition_values[0:2]
        warning_message = (
            "\033[38;5;208m\n"
            "Warning! No exp conditions were chosen for comparison and the experiment contains more than two conditions!\n"
            f"Therefore, the following conditions were set to be compared automatically: {condition_values}\n"
            "You can manually change this by setting condition_values explicitly with a list of two conditions."
            "\033[0m"
        )
        warnings.warn(warning_message)

    # Init plot type based on inputs
    if supervised_annotations is not None:
        table_dicts = supervised_annotations
        plot_type = "supervised"
    elif soft_counts is not None:
        table_dicts = soft_counts 
        plot_type = "unsupervised"  
    else:
        raise ValueError(
            "This function only accepts either supervised or unsupervised annotations as inputs, not both at the same time!"
        )
    
    latest_start=0
    if start_marker is not None:
        start_positions_dict=coordinates.get_start_marker_values(start_marker)
        latest_start=int(max(start_positions_dict[key] for key in start_positions_dict.keys()))
    
    L_shortest = min(
        get_dt(table_dicts,key,only_metainfo=True)['num_rows']-latest_start for key in table_dicts.keys()
    )

    #####
    # Get ROI bin info
    ##### 

    # preprocess time bin info
    custom_time_bins, hide_time_bins = deepof.visuals_utils.build_valid_multibins(coordinates, N_time_bins, L_shortest, custom_time_bins, hide_time_bins, start_marker=start_marker)
    n_time_bins=len(custom_time_bins)
    bin_lengths = [sublist[1] - sublist[0] for sublist in custom_time_bins]

    multi_bin_info={}
    frame_weights = {}  # original frames per kept frame of each bin and experiment
    # Create bin_info objects for each custom time bin
    warned = set()
    for j, (bin_start, bin_end) in enumerate(custom_time_bins):

        #create full time bins covering entire signal
        bin_info_time = _preprocess_time_bins(
        coordinates, bin_index=bin_start, bin_size=bin_end-bin_start+1, start_marker=start_marker, samples_max=int(samples_max/len(custom_time_bins)),
        tab_dict_for_binning=table_dicts, given_in_frames=True, warned=warned,
        frame_weights=frame_weights.setdefault(j, {}),
        )

        # Create ROI bins
        roi_bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)
 
        
        multi_bin_info[j]=roi_bin_info

    keys=list(table_dicts.keys())


    #####
    # Collect data for plotting
    #####

    # Collect data for plotting
    created_figure = (ax is None)

    if ax is None:
        n_rows, n_cols = deepof.visuals_utils.get_square_shape_for_gridlike_plot(len(behaviors_to_plot))

        if polar_depiction:
            x_scale, y_scale = 8, 8
            subplot_kw = {"projection": "polar"}
            sharex = False
        else:
            x_scale, y_scale = 12, 4
            subplot_kw = None
            sharex = True

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            sharex=sharex,
            sharey=False,
            figsize=(x_scale * n_cols, y_scale * n_rows),
            subplot_kw=subplot_kw,
        )
        axes = np.array(axes)
    else:
        fig = np.array(ax).ravel()[0].figure
        axes = np.array(ax)

    # iterate over all behaviors (1 plot per behavior)
    z_run=0
    for ax, behavior_to_plot in zip(axes.ravel(), behaviors_to_plot):

        # Initialize table
        columns = ["time_bin", "exp_condition", behavior_to_plot, "exp_id"]
        df = pd.DataFrame(columns=columns)


        # Precompute unsupervised cluster index once per behavior
        if plot_type == "unsupervised":
            cluster_idx = int(re.search(r"\d+", behavior_to_plot).group())

        for i, key in enumerate(keys):

            # (column, condition) pairs contributing to this behavior in this video. Without animal-level conditions
            # that is the selected column with the video's condition; with them, every matching column with the
            # condition of the animal(s) involved (e.g. "climb-arena" of B and W with their own conditions)
            if animal_level:
                sources = []
                for column in behavior_columns[behavior_to_plot]:
                    _, labels = deepof.conditions.column_condition_labels(
                        column, supervised_columns, coordinates.get_animal_conditions[key][exp_condition],
                        coordinates._animal_ids, pair_policy,
                    )
                    sources.extend((column, label) for label in labels if label in condition_values)
            else:
                cond = coordinates.get_exp_conditions[key][exp_condition].values[0]
                #skip excluded experiment condition values
                sources = [(behavior_to_plot, str(cond))] if cond in condition_values else []
            if not sources:
                continue

            # load entire dataset for current key once
            data_set=get_dt(table_dicts,key)

            # Iterate over all time bins and collect average behavior data for all bins over all exp conditions
            for j, bin_info in enumerate(multi_bin_info.values()):

                local_bin_info = bin_info[key]

                data_snippet = None
                if len(local_bin_info["time"]) > 0:
                    data_snippet = (
                        data_set.iloc[local_bin_info["time"]]
                        if isinstance(data_set, pd.DataFrame)
                        else data_set[local_bin_info["time"]]
                    )
                    if plot_type == "unsupervised" and roi_number is not None:
                        data_snippet=get_unsupervised_behaviors_in_roi(cur_unsupervised=data_snippet, local_bin_info=local_bin_info,animal_ids=animals_in_roi)
                    elif plot_type == "supervised" and roi_number is not None:
                        data_snippet=get_supervised_behaviors_in_roi(cur_supervised=data_snippet, local_bin_info=local_bin_info,animal_ids=animals_in_roi, roi_mode=roi_mode)

                for column, cond in sources:
                    if data_snippet is None:
                        behavior_timebin = np.nan
                    else:
                        if plot_type == "unsupervised":
                            vals = (
                                data_snippet.iloc[:, cluster_idx]
                                if isinstance(data_snippet, pd.DataFrame)
                                else data_snippet[:, cluster_idx]
                            )
                        else:
                            vals = data_snippet[column]

                        vals = np.asarray(vals)
                        val_mask = ~np.isnan(vals)

                        # continuous behaviors get normalized based on the sum of all behavior
                        if behavior_to_plot.endswith(tuple(CONTINUOUS_BEHAVIORS+coordinates._custom_continuous_behavior_names)):
                            # time-weighted average speed
                            behavior_timebin = (
                                np.average(vals[val_mask])
                                if np.any(val_mask)
                                else np.nan
                            )
                            if z_run == 0 and i==0 and j==0:
                                print(
                                '\033[33mInfo! Continuous behaviors (such as speed, distance etc.) do not get normalized as they are already averaged per bin.\033[0m'
                                )

                        # present-or-absent behaviors get normalized based on the length of their bin (i.e. percentage of bin that is behavior)
                        elif normalize:
                            # fraction of time (or prob.) within bin
                            behavior_timebin = (
                                np.nansum(vals[val_mask]) / np.max([data_snippet.shape[0],1])
                                if np.any(val_mask)
                                else np.nan
                            )
                        else: #don't normalize
                            behavior_timebin = (
                                np.nansum(vals[val_mask])
                                * frame_weights[j][key]
                                * TimeUnit.parse(unit_time).factor(coordinates._frame_rate)
                                if np.any(val_mask)
                                else np.nan
                            )

                    new_row = pd.DataFrame(
                        [
                            {
                                "time_bin": j,
                                "exp_condition": cond,
                                behavior_to_plot: behavior_timebin,
                                "exp_id": key,
                            }
                        ]
                    )
                    df = pd.concat([df, new_row], ignore_index=True)

        if animal_level and len(df) > 0:
            # One value per video, time bin and condition (animals of one video are not independent)
            df = df.groupby(["time_bin", "exp_condition", "exp_id"], as_index=False, sort=False)[behavior_to_plot].mean()
            df = df[["time_bin", "exp_condition", behavior_to_plot, "exp_id"]]
        

        get_unsupervised_behaviors_in_roi._warning_issued = False

        df, hide_time_bins = deepof.visuals_utils.postprocess_df_bins(df, bin_lengths, hide_time_bins)  

        mean_values, error_values, binned_effect_sizes_df = deepof.visuals_utils.process_df(df, error_bars=error_bars) 

        # Conditions without data for this behavior are left out (e.g. with animal-level conditions, undirected pair
        # behaviors only have compositions such as "control+stressed")
        plotted_conditions = [c for c in condition_values if str(c) in mean_values]
        if len(plotted_conditions) < len(condition_values):
            warnings.warn(
                f"No data for {behavior_to_plot} in condition(s) "
                f"{[c for c in condition_values if str(c) not in mean_values]}; they are not shown."
            )
        # Effect sizes need two conditions
        show_effect_histogram = show_histogram and len(plotted_conditions) >= 2

        #####
        # Handle present or absent axes of different types
        #####

        _, ax, _ = deepof.visuals_utils.ensure_axis(
            ax=ax,
            polar_depiction=polar_depiction,
            figsize=(8, 8) if polar_depiction else (12, 4),
        )

        # --- stats (your existing logic; unchanged) ---
        test_dict = {}
        if add_stats and animal_level:
            # Paired test per time bin if both conditions come from the same videos, independent test otherwise
            shown_bins = [tb for tb in sorted(df["time_bin"].unique()) if not hide_time_bins[int(tb)]]
            pairs, pvalues = deepof.visuals_utils._animal_level_condition_tests(
                df, add_stats, shown_bins, x_col="time_bin", condition_col="exp_condition", value_col=behavior_to_plot,
            )
            if pairs:
                annotator = Annotator(
                    ax, pairs=pairs, data=df, x="time_bin", y=behavior_to_plot, hue="exp_condition",
                )
                annotator.configure(
                    hide_non_significant=hide_nonsignificant,
                    test=None, text_format="star", loc="inside", comparisons_correction="fdr_bh", verbose=False,
                )
                annotator.set_pvalues(pvalues)
                for annotation in annotator.annotations:
                    if not (hide_nonsignificant and not getattr(annotation.data, 'is_significant', True)):
                        test_dict[annotation.structs[0]["group"][0]] = annotation.text
        elif add_stats:
            pairs = df.groupby("time_bin").apply(
                lambda x: list(dict.fromkeys(zip(x["time_bin"], x["exp_condition"])))
            )
            pairs = pairs[np.invert(hide_time_bins)].tolist()

            annotator = Annotator(
                ax,
                pairs=pairs,
                data=df,
                x="time_bin",
                y=behavior_to_plot,
                hue="exp_condition",
            )
            annotator.configure(
                hide_non_significant=hide_nonsignificant,
                test=add_stats,
                text_format="star",
                loc="inside",
                comparisons_correction="fdr_bh",
                verbose=False,
            )
            anni = annotator.apply_test()
            for annotation in anni.annotations:
                if not (hide_nonsignificant and not getattr(annotation.data, 'is_significant', True)):
                    test_dict[annotation.structs[0]["group"][0]] = annotation.text

        # --- geometry in radians (use df's bin_length so it's consistent after postprocess) ---
        bin_lengths_plot = df.groupby("time_bin")["bin_length"].first().values
        geom = deepof.visuals_utils.get_binned_geometry(bin_lengths_plot)

        # --- line plot ---
        colors = ["#1f77b4", "#ff7f0e"]
        marker_handles, max_value = deepof.visuals_utils.plot_binned_groups(
            ax=ax,
            x_radians=geom["centers"],
            mean_values=mean_values,
            error_values=error_values,
            condition_values=plotted_conditions,
            hide_time_bins=hide_time_bins,
            colors=colors,
            plot_binned_line_func=deepof.visuals_utils.plot_binned_line,
        )

        # --- axis labels ---
        if behavior_to_plot.endswith(tuple(CONTINUOUS_BEHAVIORS+coordinates._custom_continuous_behavior_names)):
            candidates = [s for s in CONTINUOUS_BEHAVIORS+coordinates._custom_continuous_behavior_names if behavior_to_plot.endswith(s)]
            closest_suffix = max(candidates, key=len)
            ylabel = f"{behavior_to_plot} [avg. {closest_suffix}]"
        elif normalize:
            ylabel = f"{behavior_to_plot} [%]"
        else:
            ylabel = f"{behavior_to_plot} [s]"

        hist_bottom = deepof.visuals_utils.format_time_binned_axis(
            ax=ax,
            geom=geom,
            polar_depiction=polar_depiction,
            max_value=max_value,
            title=(
                # with animal-level conditions, say which conditions the (actor) animals of this behavior have
                f"DeepOF - {behavior_to_plot} ({exp_condition}: {' vs '.join(map(str, plotted_conditions))})"
                if animal_level else f"DeepOF - {behavior_to_plot}"
            ),
            xlabel=None if polar_depiction else "Time Bins",
            ylabel=None if polar_depiction else ylabel,
        )

        # --- histogram ---
        effect_handles, stat_text_col = deepof.visuals_utils.plot_effectsize_histogram(
            ax=ax,
            geom=geom,
            effect_size_categories=binned_effect_sizes_df["Effect_Size_Category"].astype(int).values,
            hide_time_bins=hide_time_bins,
            max_value=max_value,
            bottom=hist_bottom,
            show_histogram=show_effect_histogram,
        )

        if polar_depiction:
            deepof.visuals_utils.add_polar_bin_labels(ax, geom)

        # --- stats text ---
        if add_stats and test_dict:
            deepof.visuals_utils.annotate_binwise_stats(
                ax=ax,
                test_dict=test_dict,
                geom=geom,
                polar_depiction=polar_depiction,
                text_color=stat_text_col,
            )

        # --- unified legends (only on first subplot) ---
        deepof.visuals_utils.add_binned_legends(
            ax=ax,
            condition_handles=marker_handles,
            condition_labels=plotted_conditions,
            effect_handles=effect_handles,
            polar_depiction=polar_depiction,
            show_histogram=show_effect_histogram,
            first_plot=(z_run == 0),
        )

        z_run += 1

    # reset cohend warning
    deepof.visuals_utils.cohend._warning_issued = False

    # Save plot if required
    if save:
        plt.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_time_plot{}_behavior={}_error_bars={}_test={}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    behavior_to_plot,
                    error_bars,
                    add_stats,
                    calendar.timegm(time.gmtime()),
                ),
            )
        )

    # If no axes are given, show plot
    if created_figure:
        plt.show()



def return_mouse_roi_interaction(
    coordinates: coordinates,
    bodyparts: list = None,  
    animal_id: str = None,         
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
    """Return binned statistics and effect sizes for mouse-ROI interaction over time.

    Computes either the distance of selected bodyparts to a ROI/arena boundary or the
    fraction of time a ROI/arena falls within a mouse's field of view, aggregated into
    time bins.  When ``get_raw_data=True`` the raw per-frame interaction values are
    returned instead.

    Args:
        coordinates (coordinates): deepOF project containing the stored data.
        bodyparts (list): List of bodyparts whose distance to the ROI/arena is measured. Used in "distance" mode.
        animal_id (str): ID of the animal to use. Used in "fov" mode to construct the required bodypart triplet (Left_ear, Nose, Right_ear).
        N_time_bins (int): Number of time bins for data separation. Defaults to 24.
        custom_time_bins (List[List[Union[int, str]]]): Custom time bins array consisting of pairs of start- and stop positions given as integers or time strings. Overrides N_time_bins if provided.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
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
        get_raw_data (bool): If True, returns the raw per-frame interaction DataFrame instead of binned statistics. Defaults to False.

    Returns:
        If ``get_raw_data=True``: a DataFrame with raw per-frame interaction values per experiment.
        Otherwise: a tuple of (binned_effect_sizes_df, binned_group_df) containing binned statistics, means, error values and effect sizes.

    """

    mean_dist, std_dist, binned_group_df, binned_effect_sizes_df, hide_time_bins = deepof.visuals_utils._preprocess_mouse_roi_interaction(
        coordinates=coordinates,
        bodyparts=bodyparts,
        animal_id=animal_id,
        N_time_bins = N_time_bins,
        custom_time_bins = custom_time_bins,
        start_marker=start_marker,
        samples_max = samples_max,
        # ROI functionality
        roi_number = roi_number,
        # Visualization parameters
        hide_time_bins = hide_time_bins,
        experiment_ids = experiment_ids,  
        exp_condition = exp_condition, 
        condition_values = condition_values,
        add_stats=add_stats,
        error_bars=error_bars,
        mode = mode,
        unit_distance = unit_distance,
        fov_angle_deg = fov_angle_deg,
        get_raw_data = get_raw_data,
    )
    if get_raw_data:
        return binned_group_df


    # Remove otherwise confusing condition columns
    start_col, end_col = "time_bin", "Absolute_Cohens_d"
    i, j = binned_effect_sizes_df.columns.get_loc(start_col), binned_effect_sizes_df.columns.get_loc(end_col)
    binned_effect_sizes_df.drop(columns=binned_effect_sizes_df.columns[min(i, j) + 1 : max(i, j)], inplace=True)

    # Add means and error columns for all conditions
    for cond in mean_dist.keys():
        binned_effect_sizes_df["bin_means_"+cond]=mean_dist[cond]
        binned_effect_sizes_df["bin_"+error_bars+"_"+cond]=std_dist[cond]


    return binned_effect_sizes_df, binned_group_df


def plot_mouse_roi_interaction(
    coordinates: coordinates,
    bodyparts: list = None,  
    animal_id: str = None,      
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
    hide_nonsignificant: bool = False,
    error_bars: str = "sem",
    unit_distance: str = "m",
    fov_angle_deg: int = 90,
    ax: Any = None, 
    polar_depiction: bool = False,    
    show_histogram: bool = True,     
):
    """Plot mouse-ROI interaction over time as a polar plot or line chart with optional effect-size histogram.

    Visualises either the distance of selected bodyparts to a ROI/arena boundary or the
    fraction of time a ROI/arena falls within a mouse's field of view, aggregated into
    time bins.  Supports statistical annotations and effect-size overlays when exactly
    two experimental conditions are compared.

    Args:
        coordinates (coordinates): deepOF project containing the stored data.
        bodyparts (list): List of bodyparts whose distance to the ROI/arena is measured. Used in "distance" mode.
        animal_id (str): ID of the animal to use. Used in "fov" mode to construct the required bodypart triplet (Left_ear, Nose, Right_ear).
        N_time_bins (int): Number of time bins for data separation. Defaults to 24.
        custom_time_bins (List[List[Union[int, str]]]): Custom time bins array consisting of pairs of start- and stop positions given as integers or time strings. Overrides N_time_bins if provided.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken per bin to avoid excessive computation times. Defaults to 20000.
        roi_number (int): Number of the ROI to measure interaction with. If None, the arena boundary is used.
        hide_time_bins (list[bool]): List of booleans denoting which bins should be visible (False) or hidden (True). Defaults to displaying all time bins.
        experiment_ids (list): List of experiment IDs to include. If None, all experiments are used. Ignored when a valid exp_condition/condition_values combination is provided.
        exp_condition (str): Experimental condition to compare.
        condition_values (str): Condition values to compare. If a string is provided it is wrapped in a list. With animal-level conditions, the animals with these values are measured: body parts without animal prefix (e.g. "Nose") and "fov" mode without animal_id measure every such animal; prefixed body parts are measured per animal under its own condition (e.g. ["B_Nose", "W_Nose"]: B's nose for B's condition, W's nose for W's); an animal_id measures that animal.
        mode (str): Interaction measure to compute. Must be one of "distance" (bodypart-ROI distance) or "fov" (field-of-view overlap). Defaults to "distance".
        add_stats (str): Statistical test to use for pairwise comparisons. Mann-Whitney (non-parametric) by default. See statsannotations documentation for details.
        hide_nonsignificant (bool): If True, only significant comparisons (after the multiple testing correction) are labeled. Defaults to False.
        error_bars (str): Type of error bars to display (either standard deviation ("std") or standard error ("sem")). Defaults to standard error.
        unit_distance (str): Distance unit (m, cm, mm, …) used when mode is "distance".
        fov_angle_deg (int): Angle of the field of view of the mouse, defaults to 90 deg.
        ax (Any): Matplotlib axis for plotting. If None, creates a new figure.
        polar_depiction (bool): If True, display as polar plot. Defaults to False.
        show_histogram (bool): If True, displays histogram with rough effect size estimations. Defaults to True.

    Returns:
        ax: The Matplotlib axis containing the plot.

    """    
    mean_dist, std_dist, binned_group_df, binned_effect_sizes_df, hide_time_bins = deepof.visuals_utils._preprocess_mouse_roi_interaction(
        coordinates=coordinates,
        bodyparts=bodyparts,
        animal_id=animal_id,
        N_time_bins = N_time_bins,
        start_marker=start_marker,
        custom_time_bins = custom_time_bins,
        samples_max = samples_max,
        # ROI functionality
        roi_number = roi_number,
        # Visualization parameters
        hide_time_bins = hide_time_bins,
        experiment_ids = experiment_ids,  
        exp_condition = exp_condition, 
        condition_values = condition_values,
        add_stats=add_stats,
        error_bars=error_bars,
        mode = mode,
        unit_distance = unit_distance,
        fov_angle_deg = fov_angle_deg,
    )

    condition_values = sorted(binned_group_df["exp_condition"].astype(str).unique().tolist())

    sns.set_style("whitegrid")

    # --- axis (now supports polar) ---
    _, ax, show = deepof.visuals_utils.ensure_axis(
        ax=ax,
        polar_depiction=polar_depiction,
        figsize=(8, 8) if polar_depiction else (12, 4),
    )

    # --- stats (unchanged; only computes test_dict, no auto-drawing) ---
    test_dict = {}
    # With animal-level conditions one video can contribute to several conditions: test paired or independent
    # depending on the design instead of assuming independent groups
    shared_videos = (
        "exp_id" in binned_group_df.columns
        and binned_group_df.groupby("exp_id")["exp_condition"].nunique().max() > 1
    )
    if add_stats and len(condition_values) == 2 and shared_videos:
        shown_bins = [tb for tb in sorted(binned_group_df["time_bin"].unique()) if not hide_time_bins[int(tb)]]
        pairs, pvalues = deepof.visuals_utils._animal_level_condition_tests(
            binned_group_df, add_stats, shown_bins, x_col="time_bin", condition_col="exp_condition", value_col=mode,
        )
        if pairs:
            annotator = Annotator(
                ax, pairs=pairs, data=binned_group_df, x="time_bin", y=mode, hue="exp_condition",
            )
            annotator.configure(
                hide_non_significant=hide_nonsignificant,
                test=None, text_format="star", loc="inside", comparisons_correction="fdr_bh", verbose=False,
            )
            annotator.set_pvalues(pvalues)
            for annotation in annotator.annotations:
                if not (hide_nonsignificant and not getattr(annotation.data, 'is_significant', True)):
                    test_dict[annotation.structs[0]["group"][0]] = annotation.text

    elif add_stats and len(condition_values) == 2:
        pairs = binned_group_df.groupby("time_bin").apply(
            lambda x: list(dict.fromkeys(zip(x["time_bin"], x["exp_condition"])))
        )
        pairs = pairs[np.invert(hide_time_bins)].tolist()

        annotator = Annotator(
            ax,
            pairs=pairs,
            data=binned_group_df,
            x="time_bin",
            y=mode,
            hue="exp_condition",
        )
        annotator.configure(
            hide_non_significant=hide_nonsignificant,
            test=add_stats,
            text_format="star",
            loc="inside",
            comparisons_correction="fdr_bh",
            verbose=False,
        )
        anni = annotator.apply_test()
        for annotation in anni.annotations:
            if not (hide_nonsignificant and not getattr(annotation.data, 'is_significant', True)):
                test_dict[annotation.structs[0]["group"][0]] = annotation.text

    elif (add_stats and len(condition_values) != 2) or (show_histogram and len(condition_values) != 2):
        warning_message = (
            "\033[38;5;208m\n"
            "Warning! Stats and effect sizes can currently only be added for comparing 2 conditions!"
            "\033[0m"
        )
        warnings.warn(warning_message)
        show_histogram = False

    # --- geometry in radians (standardized) ---
    bin_lengths = binned_group_df.groupby("time_bin")["bin_length"].first().values
    geom = deepof.visuals_utils.get_binned_geometry(bin_lengths)

    # --- colors (unchanged logic) ---
    marker_handles = [None] * len(condition_values)
    colors = [None] * len(condition_values)

    color_map = plt.get_cmap("tab10", lut=len(condition_values))
    for k, exp_cond in enumerate(condition_values):

        if len(condition_values) < 4:
            base_color = ARENA_COLOR
            if roi_number is not None:
                base_color = ROI_COLORS[roi_number - 1]
            if k == 1:
                base_color = (np.array(base_color) * 0.6).astype(int)
            elif k == 2:
                base_color = (np.array(base_color) * 0.2).astype(int)
        else:
            base_color = (color_map.colors[k][0:3] * 255).astype(int)

        colors[k] = BGR_to_hex(base_color)

    # --- line plot (x now in radians) ---
    marker_handles, max_value = deepof.visuals_utils.plot_binned_groups(
        ax=ax,
        x_radians=geom["centers"],
        mean_values=mean_dist,
        error_values=std_dist,
        condition_values=condition_values,
        hide_time_bins=hide_time_bins,
        colors=colors,
        plot_binned_line_func=deepof.visuals_utils.plot_binned_line,
    )

    # --- y-label text (same as before, but only on cartesian) ---
    if mode == "distance":
        ylabel = "distance from {} in {}".format(
            "arena" if roi_number is None else "roi " + str(roi_number),
            DistanceUnit[unit_distance].name,
        )
    elif mode == "fov":
        ylabel = f"{'arena' if roi_number is None else 'roi ' + str(roi_number)} is in view in % of mouse {animal_id}"
    else:
        ylabel = mode

    # --- axis formatting (ticks/labels/limits; now uses radians geometry) ---
    hist_bottom = deepof.visuals_utils.format_time_binned_axis(
        ax=ax,
        geom=geom,
        polar_depiction=polar_depiction,
        max_value=max_value,
        title="deepOF - {}-plot for roi {}".format(mode, roi_number),
        xlabel=None if polar_depiction else "Time Bins",
        ylabel=None if polar_depiction else ylabel,
    )

    # --- histogram ---
    effect_handles, stat_text_col = deepof.visuals_utils.plot_effectsize_histogram(
        ax=ax,
        geom=geom,
        effect_size_categories=binned_effect_sizes_df["Effect_Size_Category"].astype(int).values,
        hide_time_bins=hide_time_bins,
        max_value=max_value,
        bottom=hist_bottom,
        show_histogram=show_histogram,
    )

    # polar bin labels (1..N) around the ring
    if polar_depiction:
        deepof.visuals_utils.add_polar_bin_labels(ax, geom)

    # --- stats text (manual placement; works for both cartesian and polar) ---
    if add_stats and test_dict:
        deepof.visuals_utils.annotate_binwise_stats(
            ax=ax,
            test_dict=test_dict,
            geom=geom,
            polar_depiction=polar_depiction,
            text_color=stat_text_col,
        )

    # --- legends (unified placement; single plot => first_plot=True) ---
    if len(condition_values) > 1:
        deepof.visuals_utils.add_binned_legends(
            ax=ax,
            condition_handles=marker_handles,
            condition_labels=condition_values,
            effect_handles=effect_handles,
            polar_depiction=polar_depiction,
            show_histogram=show_histogram,
            first_plot=True,
        )
    else:
        # still add effect size legend if only 1 condition (optional; matches prior behavior loosely)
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

    # Keep old behavior for cartesian fov (do NOT clamp polar rmax, or histogram would be clipped)
    if mode == "fov" and not polar_depiction:
        ax.set_ylim([0, 1])

    # reset cohend warning
    deepof.visuals_utils.cohend._warning_issued = False

    if show:
        plt.show()

    return ax


def get_roi_data(
    coordinates: coordinates,
    table_dict: table_dict,
    # ROI functionality
    roi_number: List[int] = None,
    animals_in_roi: list = None,
    roi_mode: str = "mousewise",
    in_roi_criterion: str = "Center", 
    invert_roi: bool = False,
    # Time selection parameters
    bin_index: Union[int, str] = None,
    bin_size: Union[int, str] = None,
    precomputed_bins: np.ndarray = None,
    start_marker: str = None,
    samples_max: int =100000,
    # Visualization parameters
    experiment_id: str = None,
):
    """get data in Rois.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        table_dict (table_dict): table dict with information for ROi extraction. Can be supervised or unsupervised data.
        roi_number (Union[int, List[int]]): Number (or list of numbers) of the ROI(s) that should be used for the plot (all behavior that occurs outside of the ROI(s) gets excluded)       
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded                                                  
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI, only for supervised behaviors)                
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse          
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        bin_index (Union[int,str]): index of the bin of size bin_size to select along the time dimension. Denotes exact start position in the time domain if given as string.
        bin_size (Union[int,str]): bin size for time filtering.
        precomputed_bins (np.ndarray): precomputed time bins. If provided, bin_size and bin_index are ignored.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        samples_max (int): Maximum number of samples taken for plotting to avoid excessive computation times. If the number of rows in a data set exceeds this number the data is downsampled accordingly.     
        experiment_id (str): Name of the experiment id to extract. If None (default) a dictionary of all entries will be exported.

    """
    # initial check if enum-like inputs were given correctly
    _check_enum_inputs(
        coordinates,
        experiment_ids=experiment_id,
        start_markers=start_marker,
        animals_in_roi=animals_in_roi,
        roi_number=roi_number,
        roi_mode=roi_mode,
        in_roi_bodyparts=in_roi_criterion,
    )
    if coordinates._very_large_project and experiment_id is None:
        raise NotImplementedError(
            "Iteration accross all experiments is currently not supported for very large projects! However, by setting \"experiment_id\" you can still export single tables"
        )

    if animals_in_roi is None or roi_mode == "behaviorwise":
        animals_in_roi = coordinates._animal_ids
    elif roi_number is None:
        print(
        '\033[33mInfo! For this plot animal_id is only relevant if a ROI was selected!\033[0m'
        )
    # Get requested experimental condition. If none is provided, default to the first one available.
    if experiment_id is None:
        exp_ids = list(table_dict.keys())
    else:
        exp_ids = [experiment_id]

    # Preprocess information given for time binning
    bin_info_time = _preprocess_time_bins(
        coordinates, bin_size, bin_index, precomputed_bins, start_marker=start_marker, 
        tab_dict_for_binning=table_dict, samples_max=samples_max,
    )

    bin_info = _apply_rois_to_bin_info(coordinates, roi_number, bin_info_time, in_roi_criterion, invert_roi=invert_roi)    

    object_out={}
    for key in exp_ids:
        tab = get_dt(table_dict, key)
        if type(tab)==pd.DataFrame:
            supervised_binned = pd.DataFrame(tab.iloc[bin_info[key]["time"]])
            time_binned = get_supervised_behaviors_in_roi(supervised_binned, bin_info[key], animals_in_roi, roi_mode=roi_mode)
        elif type(tab)==np.ndarray:
            unsupervised_binned = tab[bin_info[key]["time"]]
            time_binned = get_unsupervised_behaviors_in_roi(unsupervised_binned, bin_info[key], animals_in_roi)
        else:
            raise NotImplementedError(
                "This function only supports supervised and unsupervides table dicts!"
            )
        if len(exp_ids)>1:
            object_out[key]=time_binned
        else:
            object_out=time_binned

    get_unsupervised_behaviors_in_roi._warning_issued = False

    return object_out

  
def return_kovarova(
    coordinates: coordinates,
    supervised_annotations: table_dict,
    # ROI functionality
    roi_number: Union[int, List[int]] = None,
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
    """Return the clustered behavioral profiles of plot_kovarova without plotting.

    Time bins of the supervised annotations are imputed, embedded with UMAP and clustered with HDBSCAN.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations per experiment.
        roi_number (int): Number of the ROI that should be used (all behavior that occurs outside of the ROI gets excluded).
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded.
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI).
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse.
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        bin_size (Union[int,str]): Size of the time bins that are clustered. Integers are interpreted as seconds, strings as 'HH:MM:SS(.ssss)'. Defaults to 2.
        bin_step (Union[int,str]): Step between successive time bins. If smaller than bin_size, bins overlap. Defaults to 2.
        samples_max (int): Maximum number of samples taken per time bin to avoid excessive computation times.
        exclude_experiment_ids (list): Experiment ids to leave out of the analysis.
        exp_condition (str): Name of the experimental condition to compare. If None (default) the first one available is used. With animal-level conditions, every animal is one unit of analysis with its own condition.
        random_state (int): random state used for computations for reproducibility. Default is 0

    Returns:
        df_no_out (pd.DataFrame): One row per experiment (or animal, with animal-level conditions) and time bin, with
            its behaviors, condition and cluster ("Cluster"), without the HDBSCAN outliers.
    """
    
    df_no_out, validation_metrics, p_dict, embedding, df_imp, impute_cols, cmap = deepof.visuals_utils._preprocess_kovarova(
        coordinates=coordinates,
        supervised_annotations=supervised_annotations,
        # ROI functionality
        roi_number=roi_number,
        animals_in_roi = animals_in_roi,
        roi_mode = roi_mode,
        in_roi_criterion=in_roi_criterion,
        invert_roi = invert_roi,
        # Time selection parameters
        start_marker = start_marker,
        bin_size = bin_size,
        bin_step = bin_step,
        samples_max = samples_max,
        # Visualization parameters
        exclude_experiment_ids = exclude_experiment_ids,
        exp_condition = exp_condition,  
        random_state = random_state, 
    )
    
    return df_no_out


def plot_kovarova(
    coordinates: coordinates,
    supervised_annotations: table_dict,
    # ROI functionality
    roi_number: Union[int, List[int]] = None,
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
    save: bool = False,
):
    """Cluster behavioral profiles of time bins and plot them (Kovarova et al.).

    Time bins of the supervised annotations are imputed, embedded with UMAP and clustered with HDBSCAN. The figure shows
    the UMAP embedding, the behavioral profile of every cluster (polar plot and heatmap) and the cluster occupancy per
    condition with statistics.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations per experiment.
        roi_number (int): Number of the ROI that should be used (all behavior that occurs outside of the ROI gets excluded).
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded.
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI).
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse.
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        bin_size (Union[int,str]): Size of the time bins that are clustered. Integers are interpreted as seconds, strings as 'HH:MM:SS(.ssss)'. Defaults to 2.
        bin_step (Union[int,str]): Step between successive time bins. If smaller than bin_size, bins overlap. Defaults to 2.
        samples_max (int): Maximum number of samples taken per time bin to avoid excessive computation times.
        exclude_experiment_ids (list): Experiment ids to leave out of the analysis.
        exp_condition (str): Name of the experimental condition to compare. If None (default) the first one available is used. With animal-level conditions, every animal is one unit of analysis with its own condition.
        random_state (int): random state used for computations for reproducibility. Default is 0
        save (bool): Saves a time-stamped vectorized version of the figure to the project's Figures folder if True.
    """
    
    df_no_out, validation_metrics, p_dict, embedding, df_imp, impute_cols, cmap = deepof.visuals_utils._preprocess_kovarova(
        coordinates=coordinates,
        supervised_annotations=supervised_annotations,
        # ROI functionality
        roi_number=roi_number,
        animals_in_roi = animals_in_roi,
        roi_mode = roi_mode,
        in_roi_criterion=in_roi_criterion,
        invert_roi = invert_roi,
        # Time selection parameters
        start_marker = start_marker,
        bin_size = bin_size,
        bin_step = bin_step,
        samples_max = samples_max,
        # Visualization parameters
        exclude_experiment_ids = exclude_experiment_ids,
        exp_condition = exp_condition,  
        random_state = random_state, 
    )
    print("Prepare plots...")

    fig = plt.figure(figsize=(14, 10))

    ax1 = fig.add_subplot(2, 2, 1)
    ax2 = fig.add_subplot(2, 2, 2, projection='polar')
    ax3 = fig.add_subplot(2, 2, 3)
    ax4 = fig.add_subplot(2, 2, 4)
    
    deepof.visuals_utils.plot_umap_embedding(ax=ax1, embedding=embedding, df_imputed=df_imp, cluster_colour_map=cmap, exp_condition=exp_condition)
    deepof.visuals_utils.plot_polar_behavioural_profile(ax=ax2, df_no_outliers=df_no_out, behaviour_cols_renamed=impute_cols, cluster_colour_map=cmap)
    deepof.visuals_utils.plot_cluster_heatmap(ax=ax3, df_no_outliers=df_no_out, behaviour_cols_renamed=impute_cols)
    deepof.visuals_utils.plot_cluster_statistics(ax=ax4, df_no_outliers=df_no_out, cluster_colour_map=cmap, behaviour_cols_renamed=impute_cols, exp_condition=exp_condition, p_values=p_dict, random_state=random_state)

    if save:
        # the complete figure once, in the project's Figures folder (like the other plots)
        fig.savefig(
            os.path.join(
                coordinates._project_path,
                coordinates._project_name,
                "Figures",
                "deepof_kovarova{}_{}_{}.pdf".format(
                    (f"_{save}" if isinstance(save, str) else ""),
                    exp_condition,
                    calendar.timegm(time.gmtime()),
                ),
            ),
            bbox_inches="tight",
        )



def return_supervised_summary(
    coordinates: coordinates,
    supervised_annotations: table_dict,
    # ROI functionality
    roi_number: Union[int, List[int]] = None,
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
    """Return a summary table of the supervised annotations per experiment and time bin.

    Args:
        coordinates (coordinates): deepOF project where the data is stored.
        supervised_annotations (table_dict): table dict with supervised annotations per experiment.
        roi_number (int): Number of the ROI that should be used (all behavior that occurs outside of the ROI gets excluded).
        animals_in_roi (list): List of ids of the animals that need to be inside of the active ROI. All frames in which any of the given animals are not inside of the ROI get excluded.
        roi_mode (str): Determines how the rois should be applied to different behaviors. Options are "mousewise" (default, selected mice needs to be inside the ROI) and "behaviorwise" (only mice involved in a behavior need to be inside of the ROI).
        in_roi_criterion (str): Criterion for in roi check, can be a single bodypart, a list of bodyparts or "all" bodyparts of a mouse.
        invert_roi (bool): If True, the ROI selection is inverted: only frames in which the selected animals are outside of the ROI are kept. Defaults to False.
        N_time_bins (int): Number of time bins the experiments are split into. Defaults to 10.
        start_marker (str): Name of a start marker (see load_start_markers) used as the time origin for binning, i.e. time bins are counted from each experiment's start marker. Defaults to None, which leads to all signals starting at the actual 0.
        custom_time_bins (List[List[Union[int,str]]]): Custom time bins array consisting of pairs of start- and stop positions given as integers or time strings. Overrides N_time_bins and bin_size/bin_step if provided.
        hide_time_bins (List[bool]): List of booleans denoting which bins should be included (False) or left out (True). Defaults to all time bins.
        bin_size (Union[int,str]): If provided and custom_time_bins is None, creates bins with a fixed size. Integer inputs are interpreted as seconds, strings as 'HH:MM:SS(.ssss)'.
        bin_step (Union[int,str]): Step size between successive bins. If None and bin_size is provided, defaults to bin_size (non-overlapping fixed-size bins). If bin_step < bin_size, bins overlap.
        samples_max (int): Maximum number of samples taken per time bin to avoid excessive computation times.
        unit_time (str): Time unit (frames, seconds, minutes, hours) of the results (only relevant if binary_units="time").
        unit_distance (str): Distance unit (millimeters, centimeters, meters) of continuous behaviors such as speed.
        binary_units (str): "time" to return the absolute time occupied per bin, "fraction" to return the fraction of frames occupied per bin (denominator is always the full time bin length).
        include_continuous_behaviors (bool): If True (default), continuous behaviors such as speed are included as bin averages.
        save_table (bool): If True (default), saves the table as Out_tables/supervised_summary_<timestamp>.csv in the project folder.

    Returns:
        df (pd.DataFrame): One row per experiment and time bin with the experimental conditions and one column per behavior.
    """
    
    df = deepof.visuals_utils._return_supervised_summary(
        coordinates=coordinates,
        supervised_annotations=supervised_annotations,
        # ROI functionality
        roi_number = roi_number,
        animals_in_roi = animals_in_roi,
        roi_mode = roi_mode,
        in_roi_criterion = in_roi_criterion,
        invert_roi = invert_roi,
        # Time selection parameters
        N_time_bins = N_time_bins,
        start_marker = start_marker,
        custom_time_bins = custom_time_bins,
        hide_time_bins = hide_time_bins,
        bin_size = bin_size,
        bin_step = bin_step,
        samples_max = samples_max,
        unit_time = unit_time,
        unit_distance = unit_distance,
        binary_units = binary_units,
        include_continuous_behaviors = include_continuous_behaviors,
        save_table=save_table, 
    )

    return df