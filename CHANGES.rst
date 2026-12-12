0.4.0 (unreleased)
-------------------
- Add new sub-package diffsky/sed_models and diffsky/morphology_models (https://github.com/ArgonneCPAC/diffsky/pull/519)
- Update readthedocs tutorials to use new sub-packages (https://github.com/ArgonneCPAC/diffsky/pull/533)
- Add logsm_surv_obs_galpop function to calculate surviving stellar mass (https://github.com/ArgonneCPAC/diffsky/pull/542)
- Update conventions for ex-situ properties of satellites in new kernels in sed_models (https://github.com/ArgonneCPAC/diffsky/pull/526)
- make OU26 mocks using new kernels in diffsky/sed_models/ou26 (https://github.com/ArgonneCPAC/diffsky/pull/527)
- Distribute satellites in mock as NFW ellipsoid aligned with halo shape (https://github.com/ArgonneCPAC/diffsky/pull/543)
- Add surviving stellar mass as `logsm_surv` column of mock


0.3.11 (2026-10-22)
-------------------
- Improve mock validation scripts https://github.com/ArgonneCPAC/diffsky/pull/521
- Add COSMOS+SDSS calibration `cs261020` (https://github.com/ArgonneCPAC/diffsky/pull/522)


0.3.10 (2026-10-16)
-------------------
- Add forgotten model nickname sdss_feniks_hizels_261013 calibration (https://github.com/ArgonneCPAC/diffsky/pull/516)
- Fix bugs in check_lc_mock_completeness.py (https://github.com/ArgonneCPAC/diffsky/pull/518)


0.3.9 (2026-10-13)
-------------------
- Improve performance of all photometry/SED kernels by using jnp.einsum (https://github.com/ArgonneCPAC/diffsky/pull/496)
- Fix bug in 2d shapes of mock galaxies (https://github.com/ArgonneCPAC/diffsky/pull/494)
- Restore readthedocs builds (https://github.com/ArgonneCPAC/diffsky/pull/500)
- Update Last Journey mocks to be based on core-lc-9 (https://github.com/ArgonneCPAC/diffsky/pull/503)
- Improve script validating mock (https://github.com/ArgonneCPAC/diffsky/pull/509)
- Begin using actual HACC core lightcones in CI testing workflows (https://github.com/ArgonneCPAC/diffsky/pull/510)
- Fix bug in redshift-dependence of satellite NFW positions (https://github.com/ArgonneCPAC/diffsky/pull/511)
- Add checkpointing feature to mock-production script (https://github.com/ArgonneCPAC/diffsky/pull/512)


0.3.8 (2026-08-25)
-------------------
- Add HLTDS fields for image simulation: ELIAS-N1, EDFS_a, EDFS_b
- Change littleh convention so that all spatial positions of mocks are now in Mpc (not Mpc/h) (https://github.com/ArgonneCPAC/diffsky/pull/478)
- Fix bug in ra, dec of synthetic halos due to outdated LastJourney file (https://github.com/ArgonneCPAC/diffsky/pull/481)
- Fix bug in abundance of low-redshift synthetic halos due to incorrect downsampling factor (https://github.com/ArgonneCPAC/diffsky/pull/482)
- Include `redshift_obs` column in diffsky mocks (https://github.com/ArgonneCPAC/diffsky/pull/484)

0.3.7 (2026-08-05)
-------------------
- Reinstate OpenCosmo docs (https://github.com/ArgonneCPAC/diffsky/pull/439)
- Migrate top-level modules into subdirectories
    - phot_utils.py: https://github.com/ArgonneCPAC/diffsky/pull/449
    - soft_histograms: https://github.com/ArgonneCPAC/diffsky/pull/450
- Fix bug in `ra, dec`. This bug created a 180 degree offset in RA/phi co-ordinates, which rotated the galaxies away from the dark matter, leading to zero gg-lensing signal (https://github.com/ArgonneCPAC/diffsky/pull/456)
- Add documentation of Monte Carlo lightcone generators based on diffhalos (https://github.com/ArgonneCPAC/diffsky/pull/458)
- Ship physical km/s peculiar velocity instead of comoving km/s (https://github.com/ArgonneCPAC/diffsky/pull/464)
- Remove obsolete prototype calibrations and bring in new models (https://github.com/ArgonneCPAC/diffsky/pull/466)
- Fix bug in `ra, dec` for synthetic halos (https://github.com/ArgonneCPAC/diffsky/pull/469)
- Fix bug in ellipsoidal shapes (https://github.com/ArgonneCPAC/diffsky/pull/468)
- Retune disk axis ratio distribution and size--mass relation (https://github.com/ArgonneCPAC/diffsky/pull/470)
- Version of code used to produce `c260710_08_02_2026`


0.3.6 (2026-06-12)
-------------------
- Version of code used to produce cosmos_260316_06_05_2026


0.3.5 (2026-05-29)
-------------------
- Update requirements for dsps>=0.4.8 and diffstar>=1.0.3 (https://github.com/ArgonneCPAC/diffsky/pull/428)
- Incorporate rapid quenching kernel into satellites (https://github.com/ArgonneCPAC/diffsky/pull/425)
- Incorporate merging into Last Journey mocks (https://github.com/ArgonneCPAC/diffsky/pull/412)
- Retune bulge shapes to be rounder (https://github.com/ArgonneCPAC/diffsky/pull/386)
- Retune galaxy sizes vs LSST-DP1 (https://github.com/ArgonneCPAC/diffsky/pull/385)
- Implement bimodal distribution of B/T and correlated bulge/disk orientations (https://github.com/ArgonneCPAC/diffsky/pull/380)
- Improve agreement between ellipticity distribution and LSST-DP1 (https://github.com/ArgonneCPAC/diffsky/pull/345)
- Improve agreement between galaxy sizes and LSST-DP1 (https://github.com/ArgonneCPAC/diffsky/pull/346)


0.3.4 (2026-02-05)
-------------------
- Reduce mock filesize by 10x by omitting redundant dust parameters (https://github.com/ArgonneCPAC/diffsky/pull/317)
- Add feature to make mocks with/out disk/bulge/knot decomposition (https://github.com/ArgonneCPAC/diffsky/pull/317)
- Require Numpy>=2 (https://github.com/ArgonneCPAC/diffsky/pull/331)
- Include emission line fluxes in output mock (https://github.com/ArgonneCPAC/diffsky/pull/335)
- Mock galaxies populating both synthetic and simulated halos are written out to the same directory (https://github.com/ArgonneCPAC/diffsky/pull/336)


0.3.3 (2026-01-06)
-------------------
- Fix bug in elliptical projections
    - https://github.com/ArgonneCPAC/diffsky/pull/297
- Reoptimize disk/bulge shapes
    - https://github.com/ArgonneCPAC/diffsky/pull/301
- Implement automated plot-generating scripts comparing cosmos to different diffsky models
    - https://github.com/ArgonneCPAC/diffsky/pull/291
- Improve bookkeeping in cross-matching jobs
    - https://github.com/ArgonneCPAC/diffsky/pull/293
    - https://github.com/ArgonneCPAC/diffsky/pull/294
    - https://github.com/ArgonneCPAC/diffsky/pull/299
    - https://github.com/ArgonneCPAC/diffsky/pull/300
- Compute photometry in batches when making mocks
    - https://github.com/ArgonneCPAC/diffsky/pull/295
- Adopt astropy units in mock metadata
    - https://github.com/ArgonneCPAC/diffsky/pull/303
- Add peculiar velocities to output mock
    - https://github.com/ArgonneCPAC/diffsky/pull/304


0.3.2 (2025-12-04)
-------------------
- Resolve bug in the treatment of scatter in the SSP errors.
- Component vs composite SEDs now exactly agree
- Improved CI and unit testing
- See (https://github.com/ArgonneCPAC/diffsky/pull/284) for details.


0.3.1 (2025-11-23)
-------------------
- Update diffsky to be compatible with diffstar v1.0.2 (https://github.com/ArgonneCPAC/diffsky/pull/277)
- Add new module to recompute photometry from mock (https://github.com/ArgonneCPAC/diffsky/pull/272)
- Implement mock-production validation test of recomputed photometry (https://github.com/ArgonneCPAC/diffsky/pull/274)
- Add kernel to decompose SED into Disk/bulge/knot components (https://github.com/ArgonneCPAC/diffsky/pull/248)
- Fix memory leak in SED mock production script (https://github.com/ArgonneCPAC/diffsky/pull/244)
- Parallelize mock-production script (https://github.com/ArgonneCPAC/diffsky/pull/267)
- Compute mock photometry in batches (https://github.com/ArgonneCPAC/diffsky/pull/269)
- Add size and orientation of disk and bulge to galaxies in SED mock
    - https://github.com/ArgonneCPAC/diffsky/pull/254
    - https://github.com/ArgonneCPAC/diffsky/pull/265



0.3.0 (2025-10-03)
-------------------
- Update diffsky to be compatible with diffstar v1.0


0.2.5 (2025-10-01)
-------------------
- Minor changes before updating to diffstar v1.0


0.2.4 (2025-09-02)
-------------------
- Release associated with diffskyopt+kdescent calibration by Alan Pearl


0.2.3 (2025-07-30)
-------------------
- Fix bug in lightcone data loader (https://github.com/ArgonneCPAC/diffsky/pull/195)


0.2.2 (2025-07-17)
-------------------
- Change little h convention of Monte Carlo halo generators (https://github.com/ArgonneCPAC/diffsky/pull/184)


0.2.1 (2025-06-30)
-------------------
- Incorporate synthetic lightcone into mock production pipeline (https://github.com/ArgonneCPAC/diffsky/pull/165)
- Add pipeline to generate lightcone mocks (https://github.com/ArgonneCPAC/diffsky/pull/154)
- Improve accuracy of young-star contribution stellar age PDF (https://github.com/ArgonneCPAC/diffsky/pull/151)
- Implement synthetic lightcones to extend resolution limits (https://github.com/ArgonneCPAC/diffsky/pull/143)


0.2.0 (2025-03-24)
-------------------
- Update population-level photometry models of dust and burstiness


0.1.2 (2024-10-25)
-------------------
- Update calls to diffmah v0.6.1 and diffstar v0.3.2


0.1.1 (2023-10-04)
-------------------
- Update calls to dsps v0.3.4


0.1.0 (2023-10-03)
-------------------
- First release. Compatible with diffstar v0.2.1 and dsps v0.3.3.