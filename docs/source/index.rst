
|Pipeline| |Coverage| |Docs| |CodeFactor| |Version| |MLFPM| |Black| |JOSS|

.. |Pipeline| image:: https://gitlab.mpcdf.mpg.de/lucasmir/deepof/badges/master/pipeline.svg
   :target: https://gitlab.mpcdf.mpg.de/lucasmir/deepof/-/pipelines
.. |Coverage| image:: https://gitlab.mpcdf.mpg.de/lucasmir/deepof/badges/master/coverage.svg
   :target: https://coverage.readthedocs.io/en/coverage-5.3/
.. |Docs| image:: https://readthedocs.org/projects/deepof/badge/?version=latest
   :target: https://deepof.readthedocs.io/en/latest
   :alt: Documentation Status
.. |CodeFactor| image:: https://www.codefactor.io/repository/github/lucasmiranda42/deepof/badge
   :target: https://www.codefactor.io/repository/github/lucasmiranda42/deepof
.. |Version| image:: https://img.shields.io/badge/release-v0.9.0-informational
   :target: https://pypi.org/project/deepof/
.. |MLFPM| image:: https://img.shields.io/badge/funding-MLFPM-informational
   :target: https://mlfpm.eu/
.. |Black| image:: https://img.shields.io/badge/code%20style-black-black
   :target: https://github.com/psf/black
.. |JOSS| image:: https://joss.theoj.org/papers/10.21105/joss.05394/status.svg
   :target: https://doi.org/10.21105/joss.05394
.. |Docker| image:: https://img.shields.io/badge/docker-latest-informational
   :target: https://hub.docker.com/repository/docker/lucasmiranda42/deepof/general

Welcome to DeepOF!
==================

A suite for postprocessing time-series extracted from videos of freely moving rodents using `DeepLabCut <http://www.mousemotorlab.org/deeplabcut>`_ and `SLEAP <https://sleap.ai/>`_.

.. image:: https://gitlab.mpcdf.mpg.de/lucasmir/deepof/-/raw/master/logos/deepOF_logo_w_text.png
  :width: 400
  :align: center
  :alt: DeepOF logo

Getting started
===============

You can use this package to either extract pre-defined motifs from the time series (such as time-in-zone, climbing,
basic social interactions) or to embed your data into a sequence-aware latent space to extract meaningful motifs in an
unsupervised way! Both of these can be used within the package, for example, to automatically
compare user-defined experimental groups. The package is compatible with single and multi-animal DLC 2.X, and SLEAP projects.
On our `website <https://deepof.ai>`_ you can see in detail what DeepOF is capable of.

.. image:: _static/deepof_pipelines.png
   :width: 400
   :align: center
   :alt: DeepOF label scheme

Installation
------------

If you need a thorough guide of how to set up DeepOF, starting with the installation of Python, setting up a developer environment, 
up to creating your first DeepOF project, just watch the video below.  

.. only:: html

   .. raw:: html

      <div style="position:relative;padding-bottom:56.25%;height:0;overflow:hidden;max-width:100%;">
        <iframe
          src="https://www.youtube-nocookie.com/embed/bz6cQScQReQ"
          style="position:absolute;top:0;left:0;width:100%;height:100%;"
          title="DeepOF (Setup from Scratch and Installation)"
          frameborder="0"
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
          allowfullscreen>
        </iframe>
      </div>


If you do not need this most thorough tutorial, just keep reading the following installation summary:

The easiest way to install DeepOF is to use `pip <https://pypi.org/project/deepof>`_. Create and activate a virtual environment with Python >=3.9 and <3.12, for example using conda:

.. code:: python

   conda create -n deepof python=3.10


Then, activate the environment and install DeepOF:

.. code:: python

   conda activate deepof
   conda install -c anaconda pytables==3.8.0 # Only needed for Apple Silicon
   pip install deepof


Alternatively, you can download our pre-built `Docker image <https://hub.docker.com/repository/docker/lucasmiranda42/deepof>`_,
which contains all compatible dependencies:

.. code:: bash

   # download the latest available image
   docker pull lucasmiranda42/deepof:latest
   # run the image in interactive mode, enabling you to open python and import deepof
   docker run -it lucasmiranda42/deepof

Or use `poetry <https://python-poetry.org/>`_:

.. code:: bash

   # after installing poetry and cloning the DeepOF repository, just run
   poetry install # from the main directory

**NOTE**: If you'd like to install DeepOF on Apple Silicon, you should also install hdf5 using `homebrew <https://brew.sh/>`_, as described in `this <https://github.com/mlfpm/deepof/issues/15>`_ issue.


What you need
-------------

DeepOF relies heavily on DeepLabCut and SLEAP output. Thorough tutorials on how to get started with pose estimation using DLC can be found `here <https://www.mousemotorlab.org/deeplabcut>`_, and for SLEAP `here <https://sleap.ai/tutorials/tutorial.html>`_.
Once your videos are processed and tagged, you can use DeepOF to extract and annotate your motion-tracking time-series. While many features in DeepOF can work regardless of the set of labels used, we currently recommend using videos from a top-down perspective, and follow our recommended
set of labels (which can be found in the full documentation page). Pre-trained models following this scheme, and capable of recognizing either **C57Bl6** mice alone, or **C57Bl6** and **CD1** mice can be downloaded from `our repository <https://datashare.mpcdf.mpg.de/s/DKg0jd7YYqnyQv9>`_.

.. image:: _static/deepof_DLC_tagging.png
   :width: 800
   :align: center
   :alt: DeepOF label scheme

Basic usage
-----------

The main module with which you'll interact is called ```deepof.data```. Let's import it and create a project:

.. code:: python

   import deepof.data
   my_deepof_project = deepof.data.Project(
      project_path=".",  # Path where to create project files
      video_path="/path/to/videos",  # Path to DLC or SLEAP tracked videos
      table_path="/path/to/tables",  # Path to DLC or SLEAP output
      project_name="my_deepof_project",  # Name of the current project
      exp_conditions={exp_ID: exp_condition},  # Dictionary containing one or more experimental conditions per provided video
      bodypart_graph="deepof_14",  # Labelling scheme to use. See the custom labels tutorial for details
    )

This command will create a ``deepof.data.Project`` object storing all the necessary information to start. There are
many parameters that we can set here, but let's stick to the basics for now.

Once you have this, you can run your project using the ``.create()`` method, which will do quite a lot of computing under
the hood (load your data, smooth your trajectories, compute distances, angles, and areas between body parts, and save all
results to disk). The returned object belongs to the ``deepof.data.Coordinates`` class.

.. code:: python

   my_project = my_deepof_project.create(verbose=True)

Once you have this, you can do several things! But let's first explore how the results of those computations mentioned
are stored. To extract trajectories, distances, angles and/or areas, you can respectively type:

.. code:: python

   my_project_coords = my_project.get_coords(center="Center", polar=False, align="Nose", speed=0)
   my_project_dists  = my_project.get_distances(speed=0)
   my_project_angles = my_project.get_angles(speed=0)
   my_project_areas = my_project.get_areas(speed=0)

Here, the data are stored as ```deepof.data.table_dict``` instances. These are very similar to python dictionaries
with experiment IDs as keys and pandas.DataFrame objects as values, with a few extra methods for convenience. Peeping
into the parameters you see in the code block above, ```center``` centers your data (it can be either a boolean or
one of the body parts in your model! in which case the coordinate origin will be fixed to the position of that point);
```polar``` makes the ```.get_coords()``` method return polar instead of Cartesian coordinates, and ```speed```
indicates the derivation level to apply (0 is position-based, 1 speed, 2 acceleration, 3 jerk, etc). Regarding
```align``` and ```align-inplace```, they take care of aligning the animal position to the y Cartesian axis: if we
center the data to "Center" and set ```align="Nose", align_inplace=True```, all frames in the video will be aligned in a
way that will keep the Center-Nose axis fixed. This is useful to constrain the set of movements that one can extract
with our unsupervised methods.

As mentioned above, the two main analyses that you can run are supervised and unsupervised. Supervised annotation runs via
``.supervised_annotation()`` on ``deepof.data.Coordinates``; for the unsupervised pipeline, build a graph dataset with
``.get_graph_dataset()``, train the default contrastive model with ``.deep_unsupervised_embedding()``, and extract
per-video embeddings and soft cluster counts with ``deepof.clustering.model_utils_new.embedding_per_video()``.

.. code:: python

   import deepof.clustering.model_utils_new as model_utils

   supervised_annot = my_project.supervised_annotation()

   graph_dataset, adj_matrix, to_preprocess, global_scaler, meta_info = my_project.get_graph_dataset()
   trained_model, _, _ = my_project.deep_unsupervised_embedding(
      preprocessed_object=graph_dataset,
      adjacency_matrix=adj_matrix,
      meta_info=meta_info,
   )
   embeddings, soft_counts = model_utils.embedding_per_video(
      my_project, to_preprocess, trained_model, meta_info, global_scaler=global_scaler
   )

The supervised pipeline returns a ``deepof.data.TableDict`` object with a ``pandas.DataFrame`` per experiment containing
rule-based and classifier annotations. The unsupervised pipeline trains a PyTorch model (defaulting to Contrastive with
Target-Guided SoftCLT and a multi-view regression teacher; VaDE and VQVAE are also supported) and extracts embeddings
and modularity-clustered soft counts for downstream analysis of cluster expression and dynamics.

That's it for this (very basic) introduction. Check out the tutorials to see both pipelines in action, and the full API
reference for details!

Tutorials
=========

Formatting your data
--------------------
* `Formatting your data: feature extraction from motion tracking output <tutorial_notebooks/deepof_preprocessing_tutorial.ipynb>`_

Supervised and unsupervised pipelines
-------------------------------------
* `The pre-defined behaviors DeepOF offers explained - using predefined behaviors <tutorial_notebooks/deepof_behavior_tutorial.ipynb>`_
* `DeepOF supervised pipeline: detecting pre-defined behaviors <tutorial_notebooks/deepof_supervised_tutorial.ipynb>`_
* `DeepOF unsupervised pipeline: exploring the behavioral space <tutorial_notebooks/deepof_unsupervised_tutorial.ipynb>`_

Advanced usage
--------------
* `Using custom labelling schemes <tutorial_notebooks/deepof_custom_labels_tutorial.ipynb>`_
* `Using regions of interest <tutorial_notebooks/deepof_roi_tutorial.ipynb>`_
* `Using animal-level experimental conditions <tutorial_notebooks/deepof_animal_conditions_tutorial.ipynb>`_
* `Defining and using your own behaviors <tutorial_notebooks/deepof_custom_behaviors_tutorial.ipynb>`_
* `Working with big datasets <tutorial_notebooks/deepof_big_data_tutorial.ipynb>`_
* `Training different types of models <tutorial_notebooks/deepof_model_types_tutorial.ipynb>`_

Cite us!
========

If you use DeepOF in your research, please consider citing:

1. `DeepOF: a Python package for supervised and unsupervised pattern recognition in mice motion tracking data (JOSS, 2023) <https://joss.theoj.org/papers/10.21105/joss.05394>`_
2. `Automatically annotated motion tracking identifies a distinct social behavioral profile following chronic social defeat stress (Nature Communications, 2023) <https://www.nature.com/articles/s41467-023-40040-3>`_

Contributing and support
========================

If you'd like to contribute to DeepOF, please check out our `contributing guidelines <https://github.com/mlfpm/deepof/blob/master/CONTRIBUTING.md>`_. If
you'd like to report a bug, suggest a new feature, or need help with general usage, please open an issue in our `issue tracker <https://github.com/mlfpm/deepof/issues>`_.

API Reference
=============

* `deepof.data (main data-wrangling module) <_generated/deepof.data.html>`_
* `deepof.utils (data-wrangling auxiliary functions) <_generated/deepof.utils.html>`_
* `deepof.annotation_utils (rule-based and supervised annotation auxiliary functions) <_generated/deepof.annotation_utils.html>`_
* `deepof.conditions (experimental condition helpers) <_generated/deepof.conditions.html>`_
* `deepof.skeleton (custom labelling scheme and skeleton utilities) <_generated/deepof.skeleton.html>`_
* `deepof.export_video (annotated video export utilities) <_generated/deepof.export_video.html>`_
* `deepof.visuals (visualization functions) <_generated/deepof.visuals.html>`_
* `deepof.post_hoc (post-hoc analysis and clustering functions) <_generated/deepof.post_hoc.html>`_
* `deepof.clustering.models_new (PyTorch unsupervised models) <_generated/deepof.clustering.models_new.html>`_
* `deepof.clustering.training (model training loops and configuration) <_generated/deepof.clustering.training.html>`_
* `deepof.clustering.model_utils_new (embedding extraction, configs, and model utilities) <_generated/deepof.clustering.model_utils_new.html>`_
* `deepof.clustering.teacher_model (multi-view regression and Turtle teacher utilities) <_generated/deepof.clustering.teacher_model.html>`_
* `deepof.clustering.losses (contrastive and autoencoder loss functions) <_generated/deepof.clustering.losses.html>`_
* `deepof.clustering.dataset (PyTorch dataset and HDF5 batch loaders) <_generated/deepof.clustering.dataset.html>`_

Changelog
=========

* You can find the complete changelog for new releases `here <changelog.html>`_.