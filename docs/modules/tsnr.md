# Temporal SNR

`tsnr` maps the temporal signal-to-noise ratio (tSNR) of preprocessed BOLD
data. tSNR at a location is the temporal mean of its signal divided by the
temporal standard deviation that remains after slow drift is removed. Use it
to check data quality and to compare acquisitions or sites.

One work item covers one participant, space, and smoothing level. Its graph
has a run node for each selected run and one subject node that averages them.

## Inputs

`tsnr` reads the `desc-preproc_bold` files that `func` publishes for each run:
left and right GIFTI series for surface spaces and one 4D NIfTI image for
volume spaces. It also reads the run's confounds table when
`temporal_mask_regex` is set. `input_filter` selects the runs, as it does for
`dynconn`. `tsnr` does not use `clean`, because cleaning removes the temporal
mean and may standardize the signal.

The module is not a default endpoint of a bare `nro run`. Request it with
`nro run tsnr`.

## Processing

1. **Smooth.** With a positive smoothing level, each run is smoothed first:
   geodesically on the midthickness surface for surface spaces, with Workbench,
   and with a Gaussian kernel on the voxel grid for volume spaces. Zero skips
   smoothing.
2. **Select frames.** A frame is excluded when any confounds column whose name
   matches `temporal_mask_regex` is nonzero there. `null` keeps every frame.
3. **Map each run.** On the retained frames, nro fits Legendre polynomials up
   to `detrend_order` over the run's duration. tSNR is the mean of the retained
   frames divided by the residual standard deviation, using the residual
   degrees of freedom. Locations with a nonpositive mean or no residual
   variance get zero. A run with fewer than `minimum_retained_frames` retained
   frames, or fewer than `detrend_order + 2`, is undefined: its map is zero and
   its summary says why.
4. **Average.** The subject map is the mean, at each location, of the defined
   runs whose value there is positive. Runs are weighted equally.

## Outputs

Outputs go under
`derivatives/nro/tsnr/<CONFIG_ID>-<LINEAGE_DIGEST>/sub-ID/`. Every filename
starts with the work item's prefix,
`sub-ID_space-SPACE_smoothing-Nmm`, followed by the node:

* `..._node-subject[_hemi-H]_stat-tsnr.shape.gii` or `.nii.gz` is the subject
  map.
* `..._node-run_<run entities>[_hemi-H]_stat-tsnr.shape.gii` or `.nii.gz` is
  one run's map, and `..._node-run_<run entities>_stat-tsnr.json` is its
  summary: frame counts, the temporal mask columns, whether the run is
  defined, and the median and mean tSNR over defined locations.
* `..._desc-tsnr_manifest.yaml` lists the runs, each run's summary, the subject
  summary, and every public map.
* `..._desc-tsnrIndex_manifest.json` is the publication index.

`nro viz` lists the surface maps as layers, with each target's subject map
before its run maps. The viewer shows cortical maps only, so it does not show
volume targets.

## Configuration

`markup`, `input_filter`, and `overwrite` behave as in the other modules.
`temporal_mask_regex`, `detrend_order`, and `minimum_retained_frames` are
described under Processing. `container` and `wb_command` run Workbench for
surface smoothing.

```{literalinclude} ../../nro/definitions/starters/configs/tsnr/main_tsnr.yml
:language: yaml
```

Implementation: [module](../autoapi/nro/modules/tsnr/module/index.rst).
