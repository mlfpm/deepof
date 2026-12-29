Changelog
=========


[0.9.1] - 2026-XX-XX
=====================

Added
-------
- Added Target-Guided SoftCLT contrastive training (``contrastive_loss_function="softclt"``) with a 48-D shared bottleneck and equal-weight multi-view regression teacher (edges, angles, kinematics, and proximity-faded social context).
- Added per-animal egocentric window preprocessing (``per_animal=True``, ``align_per_window=True``, ``include_angles=True``, ``include_kinematics=True``) in ``Coordinates.get_graph_dataset``, along with ``frame_mask``, ``downsample_windows``, and ``centered_speed`` in ``Coordinates.get_coords``.
- Added modularity clustering with Viterbi decoding (``softcounts_extraction_method="modularity"``, ``M_gates=1``) and optional multi-seed consensus modularity clustering (``softcounts_extraction_method="consensus"`` in ``embedding_per_video`` / ``soft_counts_from_embeddings`` and ``deepof.post_hoc.get_contrastive_soft_counts_consensus``), with automatic cluster-count selection (``K* = median(max_q)``).
- Added VICReg (``vicreg``) and optional experimental paper-ablation options (``vamp2``, ``lejepa``, ``include_occlusion_view``, ``zero_mask_imputed``, ``slow_dim``; all disabled by default) for contrastive models.
- Added clustering without a neural network (``deepof.clustering.target_features``): ``targets_per_video`` clusters the interpretable target features of the contrastive model (edges, angles, kinematics, social context) directly, without training or a GPU. ``view_weights`` / ``weight_target_views`` change the emphasis of single views.
- Added animal-level experimental conditions (``deepof.conditions``): ``load_exp_conditions`` now accepts an ``animal_id`` column, with ``get_animal_conditions``, ``pair_policy`` in ``plot_enrichment``, ``condition_source`` in video-level plots (``plot_embeddings``, ``plot_transitions``, ``plot_stationary_entropy``, ``plot_distance_between_conditions``), and ``level="animal"`` in ``get_condition_values`` and ``subset_experiments``, plus a new tutorial (``deepof_animal_conditions_tutorial.ipynb``).
- Added custom labelling-scheme / skeleton utilities and GUI modules (``deepof.skeleton``, ``deepof.custom_gui``).
- Added ``outlier_test="spike"`` (``deepof.utils.spike_mask``) to target single/short-frame tracking jumps without flagging genuine fast movement, and ``animal_presence_threshold`` to configure animal visibility filtering.
- Added ``Coordinates.subset_experiments`` to copy a project containing only selected experiments, and exposed ``save_arena_data`` on ``Coordinates`` alongside ``Project``.
- Added ``plot_kovarova`` / ``return_kovarova`` behavioral profile clustering plots and ``bin_size`` / ``bin_step`` / ``binary_units`` options in ``return_supervised_summary``.

Changed
-------
- Recurrent and transformer models of deepof 0.9.0 can not be loaded anymore (their networks have changed) and raise an error that says so. Models with a TCN encoder can be loaded.
- Aligned end-to-end unsupervised defaults across preprocessing (``get_graph_dataset``), model training (``CommonFitCfg`` / ``TurtleTeacherCfg`` / ``ContrastiveCfg`` via ``resolve_model_configs``), and post-hoc clustering (``embedding_per_video``, ``cluster_number_selection``) to the finalized Contrastive + modularity recipe, and updated the tutorial notebooks and pretrained tutorial assets accordingly.
- Updated graph encoder input layout to per-node time series (``input_layout="nodes"``) while preserving automatic ``"legacy"`` compatibility for 0.9.0 checkpoints.
- Exposed additional TCN and contrastive training options via config dataclasses and ``train_deepof_model``; encoder and model name inputs are no longer case sensitive.
- Updated ``_apply_optional_transforms`` ordering so outlier removal and imputation run before ``smooth_mult_trajectory`` (which now smooths finite stretches without spreading ``NaN``s) and wired ``Project.interpolation_limit`` to ``MouseTrackingImputer``.
- Upgraded arena loading to adopt scaling from the new project (notifying on scale differences) and to allow partially matching keys for completing ROI labelling.
- Improved ``plot_shap_swarm_per_cluster(..., cluster="all")`` with an ordered cluster colorbar for multi-class clusters, and strided UMAP fitting in ``compute_UMAP`` / ``animate_skeleton`` to avoid trajectory tangling.
- Rescaled ``plot_transitions(..., visualization="networks")`` edge widths when normalized weights exceed ``1.0`` so self-loops no longer overwhelm the graph.
- Updated arena video export to display continuous behavior values when detected, and changed the "no behavior" error in ``plot_behavior_trends`` to a warning.
- Added minimum movement threshold to distance measurement and extended plotting functions to accept lists of ROI numbers (combined with OR logic).
- Cleaned and aligned runtime dependency constraints across ``requirements.txt``, ``setup.py``, and ``pyproject.toml`` for Python 3.10/3.11 compatibility.
- Renamed Contrastive checkpoints to match VaDE / VQVAE: ``best_model_val.pth`` holds the epoch with the lowest validation loss and ``epoch_<n>.pth`` a snapshot every 10 epochs (previously both were written as ``best_model_val_<n>.pth``); ``last_model.pth`` is unchanged. Code that loaded ``best_model_val_<last epoch>.pth`` should load ``epoch_<last epoch>.pth`` or ``last_model.pth``.
- ``embedding_per_video`` embeds the backbone output of Contrastive models by default (``cluster_mode=None`` -> ``True``), as ``embedding_space="backbone"`` states; until now the default ``cluster_mode=False`` gave the projection head output. Pass ``cluster_mode=False`` for the previous embeddings. Models with a regression head (``"views"`` / ``"bottleneck"``) are not affected.

Removed
-------
- Removed the unused negative-augmentation contrastive pathway (``shift_view_mode="neg_aug"`` and ``neg_aug_*`` parameters).
- Removed the deprecated quality-based chaos gating readout (``softcounts_extraction_method="msm_chaos"``, ``get_supervised_chaos``, ``add_chaos_gates``) and unused ``limit_train_batches`` / ``limit_val_batches`` config fields.

Bug Fixes
---------
- Tables and videos are paired by name instead of by sort order (``deepof.utils.pair_tables_and_videos``); names without a unique partner raise an error. Before, similar names (e.g. ``vid1`` and ``vid1_b``) could be swapped silently.
- ``annotate_time_chunks`` (used for SHAP and the cluster detectors) combined the features of one video with the cluster labels of another if the natural order of the videos was not the alphabetical one (e.g. ``video_2``, ``video_10``), and its ``bin_info`` did not match the sampled chunks, so that cross-validation folds mixed videos.
- Clusterings with a Markov state model assigned wrong microstates if a microstate was not connected to the others (e.g. if it only occurred at the start of a video).
- ``plot_embedding_evaluation`` / ``return_embedding_evaluation`` with ``alignment_mode="any"`` (default) labelled windows about half a window too late.
- Subsets of a project (``subset_experiments``) raise an error instead of overwriting the saved full project.
- TCN models of deepof 0.9.0 lost their batch normalization layers when loaded and returned unrelated embeddings; they now give the same embeddings and soft counts as in 0.9.0.
- Absolute behavior times in ``plot_enrichment``, ``plot_behavior_trends`` and ``return_supervised_summary`` were too short if the selected range exceeded ``samples_max`` frames (100,000 per video in ``plot_enrichment``).
- Fixed ``filter_short_bouts`` (``min_bout_duration=None``) so boolean masks average over ``True`` bouts only instead of including ``False`` gaps.
- Fixed ``mouse_in_roi`` so bodypart lists / ``"all"`` require all specified bodyparts to lie inside the same ROI rather than split across multiple ROIs, and fixed ``plot_heatmaps`` crashing when given a list of ROI numbers.
- Fixed ``Coordinates.edit_arenas`` so projects are only saved when ``overwrite_old=True``, arena images update outside the per-key loop, and stored coordinate/distance/area tables are rescaled cleanly when arena scale changes.
- Fixed DuckDB portability and locking: added ``_rebase_duckdb_paths`` on project load, lock retry waiting in ``DataManager._connect_waiting_for_lock``, and ``DELETE`` + ``INSERT`` in ``DataManager.save`` when ``_dm_time_meta`` lacks a primary key.
- Fixed DistributedDataParallel (DDP) training in ``fit_contrastive`` (materialize lazy CensNet parameters before DDP wrapping) and ``teacher_model.py`` (pass ``ddp_shard=False`` to teacher data loaders).
- Fixed silent ``loss_space`` fallback in ``train_deepof_model`` and removed duplicated default definitions across training entry points.
- Fixed Contrastive best-checkpoint loading: the model returned as best by validation loss was always the final-epoch model, since ``best_model_val_<n>.pth`` was never found. It now loads ``best_model_val.pth`` together with the view projection (regression head) stored with that checkpoint, so weights and readout head always come from the same epoch; a best checkpoint left in the run folder by an earlier training is no longer loaded.
- Fixed all-NaN video dropping in preprocessing when derived kinematics/social columns are present.
- Fixed swapped body part labels when preprocessing drops body parts (not in the ``bodypart_graph`` or in ``exclude_bodyparts``): the column labels were rebuilt in natural order over data sorted lexicographically, so names whose two orders differ (e.g. ``Tail_2`` / ``Tail_10``, mixed case such as ``nose`` / ``Tail_base``, animal ids ``mouse2`` / ``mouse10``) got the coordinates of other body parts. The deepof labelling schemes with the usual ids are not affected.
- Fixed speed labels of ``get_coords(speed=...)`` (``rolling_speed``) for tables not in alphabetical order: with ``align=...`` (align body part first), every speed up to the align body part carried the name of the next body part, and with ``selected_id`` lists such as ``["W", "B"]`` the speeds of the animals were swapped. This also corrects the speed features of ``align_deepof_kinematics_with_unsupervised_labels`` (e.g. SHAP cluster explanations). The pretrained immobility classifier was trained on the shifted names and keeps receiving them (``deepof.annotation_utils.legacy_immobility_speed_names``), so its input is unchanged.
- Fixed per-animal centering in ``get_coords(center=<body part>)`` (``center_group=False``): frames whose center body part is missing are now NaN instead of keeping the uncentred positions, body parts sorting after "x" are centred as well, and animal ids that are prefixes of others (e.g. "mouse1" / "mouse10") no longer shift each other's body parts. This changes supervised immobility in videos with missing center frames: their uncentred positions caused speed spikes that distorted the per-video scaling of the classifier's features (tutorial data: 2.5% of frames).
- Fixed edge cases in loading and training: ``DataManager.load`` with a single-row ``load_range`` ``[a, a]`` and ``load_index=True``, polar (``rho`` / ``phi``) tables of very large projects loading with a flat column index, ``get_graph_dataset(preprocess=False)`` (IndexError, and a weighted adjacency that mixed up frames and edges in ``edges_to_weighted_adj``), the interpolation augmentation on windows of at most ``aug_max_interp + 1`` frames (low frame rates), the transformer decoder with an odd ``latent_dim``, ``embedding_per_video`` on videos shorter than one window, and ``continue_training="distill"``, which now takes ``social_dim`` / ``slow_dim`` / ``slow_stride`` / ``use_imputation_mask_input`` / ``zero_mask_imputed`` from the checkpoint so that the saved ``rebuild_spec`` matches the weights.
- Fixed the consensus readout on small data sets: a clear error when no seed can be fitted (fewer than ``max(50, 5 * n_micro // min_micro_per_macro)`` windows, 330 by default) instead of "No valid frames", seeds that fail are left out with a warning instead of invalidating every frame, and a single active microstate no longer counts as ``K = 0`` in ``K* = median(max_q)``.
- Fixed ROI filtering of supervised behaviors (``roi_mode="behaviorwise"``, video export / ``get_behavior_frames_in_roi``) assigning behaviors to animals by id prefixes and substrings (e.g. ``mouse1`` matched ``mouse10_climb``); behaviors of two animals now also count for the second animal (``B_W_nose2nose`` with ``animal_id="W"``).
- Fixed ``Project.create(arena_path=...)`` with ``number_of_rois > 0`` on machines without a display (servers, containers): the Python process was aborted ("Kernel died") when the window for drawing the ROIs was opened. The saved ROIs are now loaded together with the arenas, a clear error is raised at the start of ``create`` if arenas or ROIs would have to be drawn by hand, and the segmentation model is only loaded if arenas have to be detected.
- Fixed small crashes: ``recluster`` without experimental conditions, ``animate_skeleton`` with embeddings but without soft counts, ``get_contrastive_soft_counts`` with an unknown ``states`` criterion (error was not raised), supervised annotations with several missing backbone body parts or without ear-nose distances (``stat-lookaround``), custom behaviors returning several outputs without a ``postprocess`` function, and arena files without ROIs or videos without a scale (``load_arena_data``, ``adjust_scale``, ``save_arena_data``); the ROI count of a partially matching arena file is now checked on the ROIs in the file.
- Fixed legend display in ``plot_enrichment`` when experimental conditions have more than two values.
- Fixed numba precision conversion crashes on some systems when ``bit_precision`` is below 64.
- Fixed minor bug that reset visual ROI scaling when all points of an ROI were deleted and redrawn, removed stray DDP debug print, fixed arena "already exists" prefix-matching false positives, and fixed typo preventing ``dcl`` contrastive loss from being used.

Additional Information
----------------------
- Release Date: 2026-XX-XX
- Supported Platforms: Windows, Linux, MacOS
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.9.0] - 2026-07-18
=====================

Added
-------
- Big unsupervised model rework: all unsupervised models were reimplemented in PyTorch with improved performance, stability and optional GPU support.
- New Turtle teacher feature and related training utilities for contrastive/translation models to improve training stability and reduce cluster collapse.
- New modular supervised behavior API (`DeepOF_behavior`, `BehaviorContext`, `Behavior_scope`, `Behavior_output`) enabling user-supplied `custom_behaviors` in `supervised_tagging` (multi-output and continuous behaviors supported).
- Helper utilities for custom behaviors: `validate_custom_behaviors` and `assign_custom_behavior_colors`.
- Extensive PyTorch tooling and ports under `deepof.clustering.*` including weight-transfer helpers, loss ports and unit-tests for translation/contrastive parity.
- Data/time binning and experiment start support: added `start_markers` support in `Project` / `Coordinates`, new methods `get_start_times`, `get_table_lengths`, `get_start_markers` and `get_start_marker_values` to allow relative/marker-based bin start positions.
- Plotting and visualization updates: `bin_index` may denote an exact start position (string) or index; plot helpers and functions (including `animate_skeleton`, `plot_behavior_trends`, `plot_heatmaps`) now better support relative starting positions and precomputed bins.
- CI and packaging: new `install-pypi-local` job, `regression_test` job, poetry build/wheel artifacts in pipeline, and use of `light-the-torch` in CI to provision pinned `torch` builds.
- New notebooks and regression tests for clustering/contrastive translation and model parity verification added under `deepof/clustering/`.
- New bit_precision input option for project definition. Allows to save tables at a lower bit precision to save save space and memory usage

Changed
-------
- `supervised_tagging` extended with `custom_behaviors` and `custom_behavior_context` and refactored into a behavior-class architecture; result is still a tag DataFrame but internals are modular and extensible.
- `deepof.__init__` no longer auto-imports `models` to reduce import-side effects; import `deepof.models` explicitly where needed.
- `arena_utils.get_arenas` and the arena-scaling helpers were reworked: stricter pixel↔mm scaling, clearer automatic-detection path, and consistent return structures for `scales`, `arena_params`, `roi_dicts` and `video_resolution`.
- Plotting helpers and `data` API: `bin_index` handling clarified (can be int or string referencing exact time), `precomputed_bins` option respected across plotting functions, and several plot defaults (`bin_index=None`) standardized.
- `annotation_utils` refactor: many supervised-behavior functions wrapped into `DeepOF_behavior` instances, continuous measures computation standardized (`distance`, `cum-distance`, `speed` keys), and multiple internal signatures adapted for clearer typing.
- CI/tests: test job now installs the built wheel and runs coverage against updated module paths (new clustering modules included).
- Arena/ROI detection improvements: median-based frame stack for segmentation, more robust `automatically_recognize_arena`/`extract_polygonal_arena_coordinates` logic, and automatic export of arena/ROI images.
- Arena/ROI scaling helpers rewritten to consistently return typed dicts and to avoid legacy circular-ellipse inconsistencies.
- Added invert_roi option for functions using ROIs which, if set to True, allows to instead detect everything that is *outside* of the selected ROI


Bug Fixes
---------
- Improved ROI/arena scaling and pixel↔mm conversion fixes (avoids inconsistent vertex counts and ellipse-to-polygon issues).
- `extract_polygonal_arena_coordinates` and GUI corner retrieval fixes: more reliable random-frame selection and circular-arena handling.
- Fixed numerous small edge cases in supervised tagging, behavior postprocessing and validation (clearer exceptions and input checks).

Known Issues
------------
- Some of the new clustering / PyTorch translation code may require additional review for GPU usage on Windows; tests and transfer utilities are included to help.

Compatibility
-------------
- Minor breaking change: `deepof.__init__` no longer auto-imports `models`. If your code relied on `import deepof; deepof.models`, please update to `import deepof.models`.

Additional Information
----------------------
- Release Date: 2026-07-14
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.9.0/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.8.6] - 2026-04-02
====================

Deprecated
----------
- During the rework of the unsupervised pipeline we plan to replace all old tensorflow code with updated Pytorch implementations
- Starting with version 0.9.0 we will drop support for Python version 0.9 and start supporting newer Python versions instead (up to 0.12).

Bug Fixes
---------
- Fixed installation bug that lead to not all required packages being automatically installed under some circumstances

Known Issues
------------
- The current imputation method (added in 0.7.0) is sub-optimal and will be replaced in a future update.
- Current tensorflow models cannot access the GPU on windows systems and are hence very slow. They will be replaced with pytorch models in the next major update

Compatibility
-------------
- Limited backwards compatibility with published 0.7 versions. Loading 0.7 projects will automatically recreate them as 0.8 projects.

Additional Information
----------------------
- Release Date: 2026-03-24
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.8.6/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues

[0.8.5] - 2026-03-24
====================

Added
-------
- New supervised annotations: per-frame `distance` and cumulative `cum-distance` alongside speed, computed from body-part positions
- New `DistanceUnit`, `TimeUnit`, and `Speed_Unit` enums in config for automatic unit conversion (mm, cm, m, km, inch, foot, … / frames, s, min, h)
- New plotting functions `plot_mouse_roi_interaction` and `return_mouse_roi_interaction` for mouse-to-ROI/arena distance or field-of-view overlap over time (polar and cartesian)
- New `return_supervised_summary` function exporting a summary table of supervised annotations with configurable time/distance units, optionally saved as CSV
- New `unit_time` and `unit_distance` parameters in `plot_enrichment` and `plot_behavior_trends` for on-the-fly unit conversion
- New field-of-view (`in_field_of_view`, `in_field_of_view_numba`) and point-to-polygon-distance (`get_point_polygon_distance`, `get_point_polygon_distance_numba`) utility functions
- `get_contrastive_soft_counts` now supports optional soft-count priors (`soft_counts`, `min_confidence`, `prior_weight`)
- New `align_group` parameter in `get_coords` to align all animals to one reference animal's body part
- New `extrapolate_heatmap` parameter in `plot_heatmaps` to control KDE extrapolation beyond data bounds
- Arena detection GUI: navigation back to previous video (`b` key), reset propagation, toggleable help overlay (`h`) and mesh grid overlay (`m` with 10 mm spacing), and automatic export of arena/ROI detection images
- `edit_arenas` now verifies edits and warns when scales deviate significantly from originals; all arenas converted to polygon format on load
- New `get_condition_values` method on `Coordinates` for retrieving unique condition values
- `plot_behavior_trends` and `plot_heatmaps` now support multiple `behaviors_to_plot` in a grid layout and `plot_behavior_trends` accepts animal IDs (auto-expanded to behavior combinations)

Changed
-------
- `video_scale` in `Project` requires a string with units (`"380 mm"`) instead of a bare integer; raises `ValueError` otherwise
- Arena parameters uniformly stored as polygon arrays (`np.ndarray`); old circular ellipse tuples auto-converted
- Arena type detection throughout codebase changed from string-based (`arena_type.startswith("circular")`) to type-based for stability (`isinstance(arena, Tuple)` / `isinstance(arena, np.ndarray)`)
- `automatically_recognize_arena` simplified: removed `coordinates` and `debug` parameters; arena images now always exported
- `get_arenas` refactored to better support editing existing arenas (uses pre-existing `roi_dicts`, `arena_params`, `scales`) and accepts both `Project` and `Coordinates` objects
- `preprocess` completely rewritten with a two-pass architecture (size-normalize → collect samples → apply global scaling → save), supports per-column vs. groupwise standardization and optional log-transform for distances; old `preprocess_old` removed
- `scale_table` rewritten with per-animal body-size normalization, configurable standardization modes, and log-distance option; old `scale_animal` removed
- `get_graph_dataset` returns a `metainfo` dict (with `shape_train`, `shape_test`, column metadata) instead of a bare `shapes` tuple
- `supervised_tagging`: `overall_speed` renamed to `get_continuous_measures`, now also returns `distance` and `cum-distance`
- `plot_enrichment` bar order explicitly preserved; speed/duration units handled via `DistanceUnit`/`TimeUnit` enums
- `generate_behavior_combinations` now accepts boolean or list inputs per behavior type and handles continuous behaviors separately
- `count_transitions` drops only exact-suffix continuous behavior columns instead of substring matches
- `simplify_polygon` rewritten to support fixed-number vertex output aligned with dominant polygon sides
- Parameter validation (`_validate_parameter`, `_check_enum_inputs`) moved and extended: supports dict-type inputs, validates `distance_unit`, recognises animal IDs as valid behavior inputs
- GUI windows set to topmost where supported

Deprecated
----------
- During the rework of the unsupervised pipeline we plan to replace all old tensorflow code with updated Pytorch implementations

Removed
-------
- Old `preprocess_old` method, `scale_animal` function, and `debug` parameter from `automatically_recognize_arena`
- `arena_type` parameter from `sniff_object`; `tables` parameter from `get_arenas`; `coordinates` parameter from `automatically_recognize_arena`
- Old `_validate_parameter` in `visuals_utils` (moved to `utils.validate_parameter`)

Bug Fixes
---------
- Fixed `calculate_average_arena` not correcting polygon orientation before averaging
- Fixed `get_time_on_cluster` crash on all-NaN soft-count rows (new `row_nanargmax`)
- Fixed `count_transitions` dropping columns containing substring "speed" instead of matching exact suffixes
- Fixed Gantt plot signal overlay axis issues; fixed NaN values in gantt matrix before rendering
- Fixed `plot_behavior_trends` statistics/effect sizes dispalyx for edge cases
- Fixed `enrichment_across_conditions` losing per-experiment identity in melted DataFrame
- Fixed `plot_enrichment` inconsistent bar order across conditions
- Fixed `calculate_average_arena` wrong results when polygon orientations differed
- Fixed `simplify_polygon` inconsistent vertex counts across auto-detected arenas
- Fixed `export_annotated_video` not validating behaviors before processing
- Various `isinstance` checks replacing fragile string-based arena type detection throughout the codebase
- Various added Value errors for better user feedback and to avoid silent failures
- `save_dt` now only writes to DuckDB when `return_path=True` as originally intended

Known Issues
------------
- The current imputation method (added in 0.7.0) is sub-optimal and will be replaced in a future update.
- Current tensorflow models cannot access the GPU on windows systems and are hence very slow. They will be replaced with pytorch models in the next major update

Compatibility
-------------
- Limited backwards compatibility with published 0.7 versions. Loading 0.7 projects will automatically recreate them as 0.8 projects.

Additional Information
----------------------
- Release Date: 2026-03-24
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.8.5/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.8.4] - 2025-12-22
====================

Added
-------
- In `plot_embeddings` color_by can now take supervised behavior names as options
- The plot function `plot_behavior_trends` now also has a max_samples option
- New `get_contrastive_soft_counts` function to replace old extremely slow hmm reclustering on contrastive inference
- New plot option `in_roi_criterion` for most plots that allow to dertmine the bodypart or list of bodyparts that should denote if a mouse is inside of a ROI
- New signed angles function (currently not yet accessible by users in this version)
- New aggregation options to `extract_windows` 
- Supervised behaviors as colour_by option in `plot_embeddings` 

Changed
-------
- Updated several tutorials to explain new functionality
- Changed bodypart renaming functionality in project definition to be more useful (gets explained in custom lables tutorial)
- Refactored `preprocess` function
- Refactored `animate_skeleton` function
- New assertion for UMAP of `plot_embeddings` with more helpful info output than default error 
- New assertion in `plot_embeddings` to check for cluster collapse
- Clearer error depition in `plot_behavior_trends`
- Updated `get_training_set` to also accept a list with exact test-video keys 
- Started to restructure automated testing
- Shortened downsadownsample info print a bit

Deprecated
----------
- During the rework of the unsupervised pipeline we plan to replace some of the old models and options with new ones

Removed
-------
- Old bodypart renaming functionality for project definition (now replaced with new one explained in tutorials) 
  as this only led to bodyparts getting custom names that in turn then could not be used anywhere anymore 

Bug Fixes
---------
- Several bug fixes in the context of the extreme edge case of all-NaN videos in which no mouse is visible for even one frame. 
  - No more crashes of `supervised_annotations` for empty tables 
  - Preprocessing now skips empty tables
  - ROIs work now correctly with empty tables
  - Empty tables are now correctly handled in various plots

- Fixed a bug in `animate_skeleton` to handle case in which not enough valid frames are found in selected range
- Fixed a bug in the y-axis scaling of `plot_behavior_trends`
- Fixed a visualization bug in `plot_enrichment` that caused the error lines to cut accross the plots if the data had gap-bins
- Fixed a numpy datatype in models to not cause errors with booleans in rare edge cases
- Fixed a bug in behaviorwise ROI extraction
- Fixed a bug due to which `bin_info` could get ignored in `output_videos_per_cluster` 
- Fixed a bug with experiment condition in video export
- Fixed a bug due to which the time index column was not correctly saved in the database but instead reconstructed as a range
- Fixed a bug in get_graph_dataset for the edge case of the test dataset being defined but not containing data
- Fixed empty load range bug when accessing database
- Fixed a bug in `get_behavior_colors` that led to the video export not working correctly for the edge case of exporting a single two-mouse behavior
- Fixed issue with ROI filter not getting applied to additional checkpoints in Gantt plots
- Fixed inverted time axis of signals added on top of Gantt plots 
- Fixed a bug in `count_transitions` that led to a partially empty output in an edge case
- Small stability fix in `coehns_d` function 
- Small stability fix in `_align_trajectories`
- Various small fixes in `output_annotated_video`
- Made indexing in set_missing_animals more robust 
- Added assertion to ensure a consistent sampling rate in project definition

Known Issues
------------
- The current imputation method (added in 0.7.0) is sub-optimal and will be replaced in a future update.
- current tensorflow models cannot access the GPU on windows systems and are hence very slow. They will be replaced with pytorch models in the next major update

Compatibility
-------------
- Limited backwards compatibility with published 0.7 versions. Loading 0.7 projects will automatically recreate them as 0.8 projects.

Additional Information
----------------------
- Release Date: 2025-12-22
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.8.4/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.8.3] - 2025-08-30
====================

Added
-------
- Options display_arena, display_markers, display_mouse_labels to `output_annotated_video`
- Automatic inner and outer ROI as a selectable percentage of total arena area during ROI creation
- Functions added: `create_inner_polygon`, `extract_corners_from_arena`
- Classes added `DropdownConfig`, `DropdownUI`
- Files `arena_utils.py` and `export_video.py`

Changed
-------
- Updated `automatically_recognize_arena` to use an average of 100 frames for detection instead of previous "mouse-in-center"-frame
- Refactored all functions related to the export for annotated videos
- Refactored table preprocessing
- Refactored window data sampling
- Refactored area, angle and distance data extraction
- Refactored function for plot input validation
- Refactored time bin preprocessing
- Refactored other, smaller individual functions
- Moved arena functionality out of `utils.py` into new file `arena_utils.py`
- Moded video export functionality out of `visuals.py` into new file `export_video.py`
- The arena detection GUI now has a maximum size
- Made bodypart key error that arises during angle calculation more informative

Deprecated
----------
- During the rework of the unsupervised pipeline we plan to replace some of the old models and options with new ones

Removed
-------
- `tagged_video_output` function (developer function) that did the same as the reworked `output_annotated_video`  

Bug Fixes
---------
- Fixed a bug that led to wrong frames being selected for automatic arena detection, resulting in bad arena shapes
- Fixed a bug in video annotation for annotating with soft counts
- Fixed a bug in video export that made it impossible to export multiple videos at once udner specific circumstances
- Fixed bug that caused problems with circular manual projects during arena detection
- Fixed invisible warnings after supervised annotation calculation
- Fixed double-warnings
- Fixed missing colors of some warnings
- Fixed specific error not showing up in plot_behavior_trends

Known Issues
------------
- The current imputation method (added in 0.7.0) is sub-optimal and will be replaced in a future update.

Compatibility
-------------
- Limited backwards compatibility with published 0.7 versions. Loading 0.7 projects will automatically recreate them as 0.8 projects.

Additional Information
----------------------
- Release Date: 2025-08-30
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.8.3/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.8.1] - 2025-06-27
====================

Added
-------
- File `data_loading.py` with functionality to manage loading of large and small tables. 
- Added `data_manager.py` and `data_explorer.py`
- Utilities to improve experience when working with large data sets.
  - Added more detailed progress bars for various functions
  - Added binning options to `get_graph_dataset`, `preprocess` and `deep_unsupervised_embedding` functions to allow selection of relevant intervals for model training
  - Added `samples_max` input parameter to most plot functions to avoid accidentally plotting hours worth of data at once
- All supervised behaviors were reworked and new behaviors were added 
  - `stat_lookaround` (mouse is standing still and looking around)
  - `stat_active` (mouse is standing still and being active (e.g. is digging)
  - `stat_passive` (mouse is standing still and is inactive)
  - `moving` (mouse is moving)
  - `immobility` (mouse is immobile for at least 1 second)        
- Added real world distance display during arena (or ROI) creation.
- Added new Region of interest (ROI) functionality for most plot functions and data extraction functions
- Added new function for counting behavior events
- Added new functionality for investigating associations between behaviors
- Added automatic saving for supervised annotations after generation
- New project attribute `version` to keep track of version number
- New project attribute `very_large_project` to determine if tables can stay in working memory or need to be saved on the storage drive
- New project attribute `roi_dicts` to contain ROI polygons
- New Tests, among others for polygonal arenas
- Increased Test coverage to 95%
- Added compatibility measures in load_project to be able to load 0.7 projects
- Functions added: `get_dt`,  `save_dt`, `load_dt`, `load_dt_metainfo`, `get_metainfo_from_loaded_dt`, `_init_metainfo`, `sample_windows_from_data`, `extract_windows`, `count_all_events`, `return_transitions`, `preprocess_transitions` and many more

Changed
-------
- Improved data handling
  - Videos and source Tables get no longer copied during project creation. Videos and source Tables are only read but not changed. Processed tables are saved in the database.
  - Table and video paths as well as scaling data for arenas are now saved as dictionaries which makes processing more robust         
- Reworked supervised behaviors
  - The algorithms for all supervised behaviors were updated and many behaviors were changed completely
  - `sniffing` was renamed to `sniff-arena`
  - `climbing` was renamed to `climb-arena`
  - A bug in `lookaround` was fixed (see Fixes) and the behavior was renamed to `sniffing`
  - Threshold values for `nose2nose`, `sidebyside`, `sidereside`, `nose2tail`, `nose2body` and `following` were updated    
- New color maps for supervised behaviors, being consistently applied across functions.
- Experiment conditions can now also be given as a path (and not only as an already loaded dict) during project definition, which will load the experiment conditions automatically
- Replaced old `Kleinberg smoothing` with simpler `median filter` to avoid otherwise occurring merging of distant behavior occurences
- Updated setting of supervised parameters for supervised behaviors to be easier to handle, also added an explanation for this in behavior tutorial.
- Upated `export_annotated_videos` to allow for the export of videos with supervised annotations and to give more options e.g. for the export of multiple behaviors at once 
- Updated outputs of `get_graph_dataset` and `preprocess` to only return concatenated arrays up to a maximum size
- `_preprocess_time_bins` now only returns a single `bin_info` object that is used for all types of processing instead of a variety of different binning object types. 
- More plot inputs are now covered by specific exceptions (e.g. entering a non-existent behavior will now result in in an Exception displaying valid options to choose from)
- Changed digit limit in `time_to_seconds` to 6 for hours, minutes and seconds
- The `plot_Gantt` function now also allows to also compare one behavior across different animals
- Frames are now not classified with a supervised ML-classifier if 10% or more of data in that frame needs to be interpolated
- Reformatted large sections of code

Deprecated
----------
- Currently no removals of features are planned.

Removed
-------
- Unused `breaks` input option from all functions
- Unused `rupture` syntax and functionality
- Unused `propagate labels` and `propagate annotation` functionality
- Several packages that are no longer used after the Rework (see below) 
- Old `huddle` behavior (as it was not sufficiently clearly defined)

Bug Fixes
---------
- **Bug in lookaround behavior that led to lookaround being frequently detected when the mouse was not moving.**
- **Bug that led to the angles being distorted. As the angles so far were not used within deepof no other features except from the angle extraction itself were impacted by this.**
- Bug with open-cv not being able to display the arena selection in Linux systems
- Bug in `plot_heatmaps` which led to the inversion of the y-axis if an axis was already provided as a plot input.
- Bugs related to the `deepof_8` labeling schema
- Bug in table windowing for model training that could lead to start- and end-sections of different tables to get concatenated into one training example
- Bug in `plot_behavior_trends` that led to projects with more than 2 experiment conditions causing an error with this plot 
- Bug in `animate_skeleton` that caused issues if bodyparts were missing
- Minor bug with arena selection display, making the display a lot more responsive
- Minor bug that led to too many warnings getting filtered
- Minor bug in `seconds_to_time` that led to inaccuracies in edge cases
- Added assertion in `preprocess_tables` to ensure that all tables have the same number of animals
- Fixed issue with speed rolling window causing body parts in frames near NaNs being set to 0-speed
- And more minor fixes

Performance
-----------
- Major rework of data loading to allow for the processing of significantly longer videos (videos and tables may cover multiple days of recording)
  - A parallel loading structure was implemented that saves tables as files for large datasets
  - All tables can now be accessed with `get_dt` which automatically loads a given dictionary entry independent of the exact table storage and can return whole tables, specific lines, or only meta info such as the number of rows. 
  - The number of times tables are loaded and saved within the code was greatly reduced to improve performance for large tables
  - Implemented models will generally sample a number of rows from all tables for processing (the functionality remains the same for smaller datasets as in these cases simply all rows are sampled) 
  - Plot functions will sample or cut data automatically to a maximum number of samples (depending on the plot). This limit can be changed and an info message will be displayed to inform the user
- Improved execution speed of some functions by refactoring e.g.
  - `align_deepof_kinematics_with_unsupervised_labels` (ca. 2 times faster)
  - `output_videos_per_cluster` (ca. 10 times faster) 
  - `plot_Gantt` (ca. 100 times faster)
- Improved execution speed of automatic tests (ca. 8 times faster)

Documentation
-------------
- Updated tutorials to contain adjusted functions
- Added new event counting functionality to preprocessing tutorial
- Added explanation of new transition functionality to supervised tutorial
- Added new tutorial explaining the new supervised behaviors with example video snippets and a full explanation of their algorithms
- Added new tutorial for working with large data sets
- Added new tutorial for working with ROIs
- Updated `tutorial_files` for compatibility with deepof 0.8

Dependencies
------------
- Added new dependency library `pyarrow` [version 17.0.0+]
- Added new dependency `duckdb` [version 1.2.2+]
- Added new dependency `xgboost` [version 2.1.4]
- Upgraded several package version requirements
- Removed dependency libraries: `ruptures`, `POT`, `dask`, `dask_image`, `sktime`

Known Issues
------------
- The current imputation method (added in 0.7.0) is sub-optimal and will be replaced in a future update.

Upgrade Notes
-------------
- This current version has compatibility measures added in load_project to be able to load 0.7 projects. However, loading pickled project files with other methods will result in these project files missing attributes that are required for 0.8 and have to be set manually. The project will then be recreated as 0.8 version during loading. 
- This version is a major upgrade from the last released version (`deepof 0.7.2`) and has significant changes in functionality.

Compatibility
-------------
- Limited backwards compatibility with published 0.7 versions. Loading 0.7 projects will automatically recreate them as 0.8 projects.

Additional Information
----------------------
- Release Date: 2025-06-27
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.8.1/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues

[0.7.1] - 2024-08-27
====================

Updates
-------
- New plot function plot_behavior_trends for plotting of behavioral data for different time bins with polar and line plot options.
- New polar_depiction option for plot_enrichment.

Bug Fixes
---------
- Fixed a bug when extending projects using deepof.data.Coordinates.extend
- Fixed OS compatibility bugs reported in Google colab tutorials.

Known Issues
------------

- Due to a bug the time binning does ignore user bin inputs in this version. This will be fixed in 0.7.2.

Compatibility
-------------
- Full backwards compatibility with published version 0.7.0.

Additional Information
----------------------
- Release Date: 2024-08-27
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.7.1/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.7.0] - 2024-08-01
====================

Added
-----
- We now have a changelog.
- Usability features for most plot functions.
- Added time-based binning (start and duration given as “HH:MM:SS.SSS…”).
- Added specific exceptions, displaying correct input options for string-inputs.
- Added exceptions for not supported input argument combinations.
- Added missing input options to some functions for uniformity.
- New project input option `fast_implementations_threshold` (sets the threshold as the minimum number of total frames for which numba functions should get compiled, default is 50,000).
- New `connectivity_dict` option “deepof_11”.
- New user info outputs in case default variables get automatically adjusted (among others in `plot_embeddings`).
- Classes added: `MouseTrackingImputer` with functions: `_initialize_constraints`, `fit_transform`, `_kalman_smoothing`, `_iterative_imputation`.
- Functions added: `point_in_polygon`, `point_in_polygon_numba`, `compute_areas_numba`, `polygon_area_numba`, `kleinberg_core_numba`, `rotate_all_numba`, `rotate_numba`, `get_total_Frames`, `calculate_average_arena`, `seconds_to_time`, `time_to_seconds`, `_preprocess_time_bins`, `_check_enum_inputs`, `rts_smoother_numba`, `enforce_skeleton_constraints_numba`.

Changed
-------
- Updated the data imputation to feature a multi-step process for improved imputation results.
- Removed old drift imputation that could result in jumps of imputed points to the middle of the arena.
- Changed `enable_iterative_imputation` input option for the Project class to `iterative_imputation` that now takes inputs “full” or “partial”.
  - In case of “partial” only a linear imputation is performed that fills small gaps of up to three frames.
  - In case of “full” additionally IterativeImputer and a Kalman filter is run with enforcement of skeleton constraints as a last step.
- The imputation does not change any non-missing values as these are re-added after each step or not changed. However, some values are removed before by the outlier removal step.
- Batching of Kleinberg smoothing can lead to minor deviations in smoothing results.
- In plot functions, set `bin_index` defaults to None for consistency.
- In `plot_heatmaps`, modified arena averaging to be a lot more robust.
- In `plot_gantt`, added time axis units to plot.
- In `plot_enrichment`, changed input option “normalize” to now also normalize the data when supervised annotations are given.
- In `plot_enrichment`, changed `aggregate_experiments` defaults.
- In `plot_enrichment`, changed input argument name “plot_proportions” to “plot_speed” for more intuitive argument naming.
- In `plot_enrichment` changed comparison for speed to “average speed” instead of “sum of all speed”.
- In `plot_embeddings` changed default of `colour_by` to `exp_condition` as this is the only viable coloring option in case of `aggregate_experiments` being given.
- Removed linear imputation in `interpolate_outliers` section and renamed it to “remove_outliers”, all interpolation and imputation related to missing (or removed) data now happens in the iterative imputation-section.

Deprecated
----------
- Currently no removals of features are planned.

Removed
-------
- Input argument “min_confidence” from `plot_enrichment` (because it did nothing).
- Input argument “cluster” in `plot_transitions` (because it did nothing).

Fixed
-----
- Bug in the iterative imputation during project creation that led to unsuitable imputations.
- Nondescript y-axis in `plot_enrichment`.
- Bug due to which `exp_condition` values in plots were not read as strings.
- Bug with correctly handling given axes in `plot_stationary_entropy` and `plot_enrichment`.
- Bug in `plot_gantt` that led to not displaying a behavior if it happened nonstop in the entire observation interval.
- Bug in `export_annotated_video` that resulted in the function never finishing in Windows.
- Minor bug in project in table autodetection.
- Minor bug related to loaded experiment conditions not being saved.
- Minor bug with project loading.
- Minor bug with inconsistent sorting of clusters in `plot_enrichment`.
- Minor bug with inconsistent sorting of colors in `plot_stationary_entropy` and `plot_embeddings`.
- Minor bug in “filter_short_bouts” that led to the display of pointless warning messages.
- Unhandled exception in `plot_stationary_entropy` for extremely short bins.
- Unhandled exception in case of too many drawn samples in `plot_embeddings`.
- Unhandled exception in case of linear dependency between samples in `plot_embeddings`.

Performance
-----------
- Significant performance boost through code optimization and Numba function implementations.
- Achieved up to 200x faster processing in `create()` [speed improvement is smaller if using full imputation option or arena autodetection].
- Achieved up to 40x faster processing in `supervised_annotation()`.
- Various smaller speed improvements in some minor functions.
- New internal “run_numba” switch decides if most numba functions get compiled (i.e., if total frames > threshold).
- Improved memory handling by introducing batching and index-based frame selection.
- Capped Kleinberg smoothing at 50,000 sample batches.
- Drastically reduced overhead in `arena_selection`.
- Functions optimized: `get_areas`, `compute_areas`, `smooth_boolean_array`, `kleinberg`, `automatically_recognize_arena`, `extract_polygonal_arena_coordinates`, `align_trajectories`, `export_annotated_video`.

Documentation
-------------
- Updated tutorials to contain adjusted input arguments for plots.
- Updated `tutorial_files` for compatibility with deepof 0.7.

Dependencies
------------
- Added new dependency library `natsort` [version 8.4.0+].

Known Issues
------------
- The project extension seems to not work properly at the moment, will be fixed in 0.7.1.
- Whilst the new imputation method is better than the previous one, it is by no means perfect and we still plan to work on it and upgrade it further.

Upgrade Notes
-------------
- This current version will not be backwards compatible with older versions. This decision was made for the following reasons:
  - The bug in input sorting was fixed in this version, however, it would not be possible to retrospectively fix the sorting in old projects that were affected by this bug.
  - Deepof 0.7 contains some new functionality (such as the numba compilation option) that would require some additional overhead to ensure compatibility.

Additional Information
----------------------
- Release Date: 2024-08-01
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.7.0/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues


[0.6.5] - 2024-07-29
====================

Updates
-------
- Minor updates to improve performance and usability.

Bug Fixes
---------
- Major bug in input sorting which, in edge cases, allowed for input lists to get mixed up. Code to test if your old projects may have been affected by this bug is available at the end of this Changelog.
- Fixed OS compatibility bugs reported in previous 0.6.x versions.

Compatibility
-------------
- Full backwards compatibility with published version 0.6.0.

Additional Information
----------------------
- Release Date: 2024-07-29
- Supported Platforms: Windows, Linux, MacOS
- Download Link: https://pypi.org/project/deepof/0.6.5/
- Full Documentation: https://deepof.readthedocs.io/en/latest/index.html
- Feedback and Bug Reports: https://github.com/mlfpm/deepof/issues