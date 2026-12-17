# Intersubject correlation

`isc` prepares each participant's cleaned runs of matched-stimulus tasks for
seed-based intersubject correlation. A seed placed in one participant can then
be correlated with every location in another participant from the published
factors alone, without holding either participant's full time series.

This version publishes the subject factors only. Pairing two participants'
runs and computing the seed maps is planned for the browser viewer. `isc` is
not a default endpoint of a bare `nro run`; request it with `-m isc`.

## Definitions

nro cannot tell from task labels whether two runs presented the same content.
You declare matched tasks in definitions. Each definition is a file
`isc/NAME.yml` in the definitions store. `NAME` uses only letters and digits,
because outputs carry it as the `isc-NAME` entity.

```yaml
description: Moth Radio Hour stories
isc_set: [main]
tasks: [Moth, AlternateIthicaTom, ...]
stimulus_columns: [trial_type, stim_file, stim_id]
timing_resolution_seconds: 0.01
```

`tasks` is required and lists the matched tasks. `stimulus_columns` and
`timing_resolution_seconds` control the events fingerprint described below.
Their defaults are `[trial_type, stim_file]` and `0.01`. Projects whose events
name catalog stimuli in a `stim_id` column can add `stim_id`. `isc_set` names
the sets the definition belongs to, and `description` is free text. Neither
affects results.

Each work item reads every source run of the definition's tasks that `clean`
has published for the target space and smoothing level. A participant with
only some of the tasks uses the runs it has, and a participant with none of
them gets no work item for that definition. A definition may list tasks from
several projects, so one definition can name a task in one project and the
individual stories that another project records as separate tasks.

Publish a definition with `nro def apply --file isc/NAME.yml=FILE`.

## Requesting analyses

```bash
nro run -m isc
nro run -m isc --isc moth
nro run -m isc --isc-set pilot
```

A request runs every definition in set `main` unless `--isc` or `--isc-set` is
given. Planning fails when no definition is selected. Each participant,
definition, space, and smoothing level is one work item. The `isc`
configuration holds the method settings that every definition shares.

Each run's events table is also fingerprinted so that a later pairing step can
check that two runs share stimulus identity. nro finds the table the way
first-level models do: the most specific `_events.tsv` that applies to the
source BOLD image. The fingerprint is computed as follows:

1. Sort the rows by onset and subtract the first onset from every onset. The
   first onset is recorded as the run's offset.
2. Round onsets and durations to multiples of `timing_resolution_seconds`.
3. Hash the rounded onsets and durations together with the columns in
   `stimulus_columns`. A listed column that the table lacks counts as empty,
   as do `n/a` cells.

Two runs whose events differ only by a constant onset shift get the same
fingerprint, and the shift is the difference of their offsets. A run without
an events table has no fingerprint and offset. It still enters the fit, but it
cannot be paired. The events tables are work-item inputs, so editing one makes
the work item stale.

## Run admission

Runs are admitted with the same `inclusion` thresholds as `dynconn`, read from
the cleaned-run sidecars, and the same aggregate minimums apply. See
[run admission](dynconn.md#run-admission) for their meaning.

## Factorization

Each admitted run's retained frames are centered and scaled to unit sum of
squares per location within the run, then multiplied by the square root of the
run's normalized weight. One randomized low-rank factorization is fitted
jointly over all admitted runs, exactly as for low-rank `dynconn`. With `k`
fitted dimensions, the standardized retained data satisfy approximately

```text
X ≈ Q Pᵀ
```

`P` is the spatial factor, with one row per location and `k + 1` columns. It
is the same synthetic low-rank series that low-rank `dynconn` publishes, so
`P Pᵀ` divided by `k` is the low-rank approximation of the location-by-location
correlation. `Q` is the temporal factor,
with one row per retained frame. `isc` always uses this low-rank form.

Each run's rows of `Q` are divided by the square root of that run's normalized
weight before publication. `Q Pᵀ` for a run then approximates the run's own
standardized retained data, before weighting. The default `weighting: equal`
gives every run the same weight. A location with no variance in some admitted
runs has a smaller pooled scale, so its reconstruction in the other runs is
scaled up by the same factor.

## Outputs

Outputs go under
`derivatives/nro/isc/<CONFIG_ID>-<LINEAGE_DIGEST>/sub-ID/isc-NAME/`.

* `<prefix>_desc-iscSpatial_bold.dtseries.nii` (surface) or
  `<prefix>_desc-iscSpatial_bold.nii` (volume) holds `P` as `k + 1` synthetic
  frames, in the same form as a low-rank `dynconn` series.
* `<run>_space-SPACE_smoothing-Nmm_desc-iscTemporal_timeseries.tsv` holds one
  run's rows of `Q`. It has one row per acquired volume. The `retained` column
  is 1 for retained volumes and 0 for censored ones. The `component_000`
  through `component_K` columns hold the factor, with `n/a` on censored rows.
  The rows of all runs come from one joint fit.
* A JSON sidecar beside each table describes the columns and records the run's
  stem and entities, `RepetitionTime`, `NormalizedWeight`,
  `EventsFingerprint`, `EventsOffsetSeconds`, `StimulusColumns`, and
  `TimingResolutionSeconds`. The fingerprint and offset are `null` for a run
  without events.
* `<prefix>_desc-isc_manifest.yaml` records the definition name, its matched tasks, the admitted
  and skipped runs with their frame ranges, weights, and fingerprints, the
  low-rank summary, and the standardization.
* `<prefix>_desc-iscIndex_manifest.json` is the publication index.

`<prefix>` is `sub-ID_isc-NAME_space-SPACE_smoothing-Nmm`, and `<run>` is the source
run's stem. The layout reserves `node-dataset/` for a later project-level
summary.

## Configuration

`markup` and `overwrite` behave as in the other modules. `inclusion` holds
the run-admission thresholds and has the same defaults as `dynconn`.
`weighting` selects `equal` or `precision` run weights. `low_rank_options`
sets the dimension ceiling, oversampling, and power iterations of the
factorization, as in `dynconn`. Matched tasks and the fingerprint settings
belong to [definitions](#definitions), not to the configuration.

```{literalinclude} ../../nro/definitions/starters/configs/isc/main_isc.yml
:language: yaml
```

Implementation: [module](../autoapi/nro/modules/isc/module/index.rst).
