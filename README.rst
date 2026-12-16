diffsky
============

Diffsky is a python library based on JAX for producing mock catalogs based on
`diffstar <https://diffstar.readthedocs.io/en/latest/>`_
and `dsps <https://dsps.readthedocs.io/en/latest/>`_.

Installation
------------
The latest release of diffsky is available for installation with pip or conda-forge::

    $ conda install -c conda-forge diffsky


To install diffsky into your environment from the source code::

    $ cd /path/to/root/diffsky
    $ pip install .


Conda environment
~~~~~~~~~~~~~~~~~
For a typical development environment in conda-forge::

    $ conda create -c conda-forge -n diffsky_env python=3.11 numpy jax pytest ipython jupyter matplotlib scipy h5py diffmah diffstar dsps diffsky


Documentation
-------------

Online documentation for diffsky is available at
`diffsky.readthedocs.io <https://diffsky.readthedocs.io/en/latest/>`_.

Latest version of Diffsky mocks
-------------------------------

For information about specific Diffsky mocks, including data location,
software version compatibilities, intended use-cases and known issues and limitations,
see the `Info about specific Diffsky mocks <https://diffsky.readthedocs.io/en/latest/mocks.html>`_
section of the online documentation.

See `this OpenCosmo tutorial <https://argonnecpac.github.io/opencosmo-examples/demo-diffsky-nersc/>`_
for information about how to access and query Diffsky mocks with OpenCosmo.
See `this tutorial <https://argonnecpac.github.io/opencosmo-examples/demo-diffmah-diffstar/>`_
for a demonstration of how to compute mass accretion and star formation histories.

Citing Diffsky
--------------
Please cite `Beltz-Mohrmann et al 2026 <https://arxiv.org/abs/2612.09353>`_
if you use the Diffsky library or mock galaxy catalogs in your work::

    @ARTICLE{2026arXiv261209353B,
        author = {{Beltz-Mohrmann}, Gillian D. and {Hearin}, Andrew P. and {Alarcon}, Alex and {Becker}, Matthew R. and {Behroozi}, Peter and {Benson}, Andrew and {Buehlmann}, Michael and {Cooray}, Suchetha and {Larsen}, Patricia and {Mitra}, Kaustav and et al.},
            title = "{Introducing Diffsky: A Differentiable Model of the Galaxy-Halo Connection}",
        journal = {arXiv:2612.09353},
        keywords = {Astrophysics of Galaxies, Cosmology and Nongalactic Astrophysics},
            year = 2026,
            month = dec,
            eid = {arXiv:2612.09353},
            pages = {arXiv:2612.09353},
    archivePrefix = {arXiv},
        eprint = {2612.09353},
    primaryClass = {astro-ph.GA},
        adsurl = {https://scixplorer.org/abs/2026arXiv261209353B},
        adsnote = {Provided by the SAO/NASA Astrophysics Data System}
    }


Additionally, if you use synthetic lightcones generated with Diffhalos,
please cite `Zacharegkas et al 2026 <https://arxiv.org/abs/2607.10419>`_.
Specific mock galaxy catalogs may have a dedicated citation or DOI
specified on the landing page of the documentation of the mock.