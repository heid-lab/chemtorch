.. _quick-start:

===============
Quick Start
===============

This page will help you install ChemTorch and run your first experiment.

Installation
============

Install from PyPI
-----------------

To use ChemTorch as a library or run it with your own configs, install it from PyPI:

.. code-block:: install

    pip install chemtorch

``pip`` installs a default PyTorch build if none is present.
To use a specific CUDA version, first install PyTorch for your hardware following the `PyTorch installation guide <https://pytorch.org/get-started/locally/>`__, then install ChemTorch.

The 3D models (e.g. ``dimereaction``, based on DimeNet) additionally need the compiled PyG extensions ``pyg_lib``, ``torch_scatter`` and ``torch_sparse``.
Install them from the wheel index that matches your PyTorch and CUDA version, as described in the `PyG installation guide <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html>`__:

.. code-block:: install

    pip install pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-${TORCH}+${CUDA}.html

where ``${TORCH}`` is your PyTorch version (e.g. ``2.12.0``) and ``${CUDA}`` is ``cpu`` or your CUDA version (e.g. ``cu128``).
PyG no longer publishes ``torch_sparse`` wheels for PyTorch 2.13 and newer, so the 3D models currently require PyTorch 2.12 or older.
All other components work without these extensions.

To add your own experiment configs to an installed ChemTorch, see :ref:`config`.

Install from Source
-------------------

To reproduce the experiments from the paper or to develop ChemTorch, clone this repo and navigate to it:

.. code-block:: install

    git clone https://github.com/heid-lab/chemtorch.git
    cd chemtorch

We recommend using `uv <https://docs.astral.sh/uv/#installation>`__ for a quick and easy installation:

.. code-block:: install

    uv sync --extra <backend> && uv run scripts/install_pyg_deps.py --run

Replace ``<backend>`` with the accelerator you plan to use (e.g. ``cpu``, ``macos``, ``cu128``).

Please refer to the :ref:`detailed installation reference <install-details>` for installation using ``conda``, the full list of supported backends, and additional dependencies for developers. PyTorch Geometric-specific notes live in :ref:`pyg-installation`.

Import Data
===========
Now that you have installed ChemTorch, you need to import some data to the :code:`data/` folder to run your first experiment.
For this quick start guide, we will use our reaction database which you can download with: 

.. code-block:: install

   git clone https://github.com/heid-lab/reaction_database.git data

.. If you want to use your own dataset checkout the :ref:`custom-dataset` tutorial.


Launch Your First Experiment
=====================
Now you are ready to run your first experiment with ChemTorch.
You can do so conveniently via the command line interface (CLI).
First, make sure you are in the root directory of the ChemTorch repository and activate the ``uv``-managed virtual environment:

.. code-block:: install

   source .venv/bin/activate

Then run the following command to launch a simple experiment:

.. code-block:: chemtorch

   chemtorch +experiment=graph data_module.subsample=0.05 log=false

The experiment will use the default graph learning pipeline to train and evaluate a directed message passing neural network (D-MPNN) on a random subset of the RDB7 dataset.
The output will display the run details, training progress, and final evaluation metrics.
Congratulations, you have successfully run your first experiment with ChemTorch!🎉


.. _install-details:

Detailed Installation Reference
================================

The quick command above installs everything most users need.
Use the reference below when you want to double-check backend options, tweak dependency groups, or follow an alternative setup path.

Backend matrix
--------------
Use the ``--extra`` flag to pick a PyTorch wheel matching your hardware.
If you skip the extra, the CPU build is installed by default.

- ``cpu`` — PyTorch 2.5.x through 2.8.x CPU wheels (Linux)
- ``macos`` — PyTorch 2.5.x–2.8.x universal2 wheels (CPU/MPS)
- ``cu118`` — PyTorch 2.5.x–2.7.x with CUDA 11.8
- ``cu121`` — PyTorch 2.5.x–2.7.x with CUDA 12.1
- ``cu124`` — PyTorch 2.5.x–2.7.x with CUDA 12.4
- ``cu126`` — PyTorch 2.6.x with CUDA 12.6
- ``cu128`` — PyTorch 2.7.x–2.8.x with CUDA 12.8
- ``cu129`` — PyTorch 2.8.x with CUDA 12.9
- ``cu130`` — PyTorch 2.9.x with CUDA 13.0 (PyG wheels pending; see :ref:`pyg-installation`)

Need AMD/ROCm support?
Reach out on GitHub and we will figure out a ROCm installation path together with you.

Alternative base interpreter via ``conda``
-----------------------------------------
Prefer managing the Python runtime with ``conda``?
Create a lightweight environment, activate it, and then let ``uv`` handle the project dependencies:

.. code-block:: install

    conda env create -f environment.yml
    conda activate chemtorch
    # run uv installation as described above

.. _dev-deps:
Developer dependency groups
---------------------------
Append optional groups to the ``uv sync`` command when you need tooling for documentation or testing:

.. code-block:: install

    uv sync --extra <backend> [--group {test,docs}|--all-groups]

- ``--group docs`` installs the documentation toolchain.
- ``--group test`` installs everything required to run the test suite.
- ``--all-groups`` installs both sets at once.

.. _pyg-installation:

PyG Installation
----------------
ChemTorch relies on PyTorch Geometric (PyG) for graph learning. The compiled PyG extensions (companion wheels) are only required for the 3D models; all other components work without them.
The installation script ``scripts/install_pyg_deps.py`` inspects the installed PyTorch distribution, prints the matching PyG install command, and executes it when you pass ``--run`` (or ``-y``).
Rerun it after every ``uv sync`` so your PyG wheels stay aligned.

Trouble Shooting
^^^^^^^^^^^^^^^^
No wheel PyG wheel available for your installation?
PyG releases often trail the newest PyTorch wheels.
If PyG does not offer a wheel for you PyTorch build yet you have three options:
1. Simply skip the PyG installation step and just run ``uv sync`` if you don't plan to run graph workloads.
2. Downgrade to a supported hardware driver if you can (e.g. CUDA 12.9 instead of 13.0) and rerun installation.
   Check the `PyG installation selector <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html>`__ lists the combinations that are officially supported and will be updated once newer wheels become available.
3. Need to stay on an unsupported combination? Build the PyG wheels from source instead: `PyG source install guide <https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html#installation-from-source>`__.