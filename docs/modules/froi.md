# Functional regions of interest

`froi` defines functional regions of interest (fROIs) within each participant
and measures task effects in them. It selects locations from one map, such as a
`networks` network map or a `contrasts` localizer contrast. It then averages one
or more evaluation contrasts over the selected locations and tests the
resulting values across participants.

## Inputs

`froi` reads published outputs and fits nothing itself. A selection source is
one of the following:

- `network:LABEL`: the participant's `networks` map with heuristic label
  `LABEL`, such as `network:lang`. Numeric network IDs differ between
  participants, so sources must use labels.
- `contrast:ANALYSIS/VARIANT:CONTRAST[@NODE]`: a `contrasts` contrast,
  read from the subject summary unless `@NODE` names another node.

Evaluation maps are `contrasts` contrasts. A selection map and its evaluation
maps must share a space and smoothing level.

When the selected runs match the runs in a published summary, `froi` reads the
published effect, variance, t, and degrees-of-freedom statmaps. Otherwise it
rebuilds the summary from the published run fits, for example for each
cross-validation fold.

## Definitions

An fROI analysis is defined in
`DEFINITIONS/froi/ANALYSIS/VARIANT.yml` in the selected
[definitions store](../definitions.md). Create or edit one with:

```bash
nro def edit froi lang
nro def edit froi lang sentences
nro def ls froi
```

`nro def edit froi lang` edits variant `main`. A new file starts from a commented
draft and is validated before it is saved. A minimal definition selects from a
network map and evaluates one contrast:

```yaml
select:
  source: network:lang
evaluate:
  - contrast:langloc/main:S-N
parcels: language
froi_set: [main]
```

| Field | Default | Meaning |
| --- | --- | --- |
| `select.source` | required | Map used to choose locations. |
| `select.statistic` | `t` for contrasts, `membership` for networks | Contrast statistic: `effect`, `t`, or `z`. |
| `select.sign` | `positive` | `positive`, `negative`, or `absolute`. |
| `select.criterion` | network default, see below | How many locations to keep. Required for contrast sources. |
| `select.crossvalidate` | `auto` | `auto`, `leave-one-run-out`, or `none`. |
| `parcels` | none | Parcel set that splits selection into regions: `language`, `md`, or `tom`. |
| `weighting` | `binary` | `binary` gives each selected location equal weight. `continuous` weights by the selection score. |
| `evaluate` | required | Contrast sources, as text or as `{source, label, statistic}`. |
| `compare` | none | Paired comparisons between evaluation labels, written `'A - B'`. |
| `correction` | `fdr` | Correction across fROIs: `fdr`, `holm`, `bonferroni`, or `none`. |
| `subjects` | all | `include`, `exclude`, and `match` on `participants.tsv` columns. |
| `froi_set` | none | Sets this definition belongs to. Requests use set `main` by default. |
| `description` | none | Free text, ignored by computation. |

Evaluation labels default to the contrast name, and they must be unique.

### Selection criteria

Each criterion is applied separately within each parcel. Percentages are
always relative to the candidate locations in that parcel.

| Criterion | Keeps |
| --- | --- |
| `{top_percent: 10}` | The top-scoring 10% of locations. |
| `{top_count: 100}` | The 100 top-scoring locations. |
| `{threshold: 3.1}` | Locations whose score exceeds 3.1. |
| `{threshold: {value: 0.5, minimum_percent: 1, minimum_count: 50}}` | Locations above 0.5. If fewer pass, the top-scoring locations are added until both floors are met. |
| `{p: {value: 0.001, correction: none}}` | Contrast locations with p below 0.001. `correction` is `fdr`, `bonferroni`, or `none`. |

A `p` criterion is available only for contrast sources with statistic `t` or
`z`.

Network sources default to
`{threshold: {value: 0.5, minimum_percent: 1}}`. Network maps from the
`ica_correlation` strategy are correlations with an ICA reference timecourse,
so this keeps locations correlated above 0.5 with the network. In participants
with less data, few locations may pass that threshold, so it is relaxed to keep
at least the top 1% of each parcel. In development comparisons this default
matched or exceeded top-10% localizer-contrast selection when tested on
independent contrasts.

Contrast sources have no default criterion, because a suitable threshold
depends on the contrast and the amount of data. Absolute counts such as
`top_count` and `minimum_count` depend on the spatial resolution, so no default
uses them.

### Parcels

Without `parcels`, each analysis selects one fROI from grey matter in volume
spaces or from cortex in surface spaces. With `parcels`, it selects one fROI in
each region of the set, intersected with that mask. The packaged sets are the
language [@fedorenko2010new], multiple-demand [@fedorenko2013broad], and theory
of mind [@dufour2013similar] parcels. `./install` places them under
`TEMPLATES/nro-parcels/`. They are treated as MNI images and projected into
each participant's space with the anatomical transforms from `anat`.

### Cross-validation

A selection map and an evaluation map that share runs would bias the measured
effect upward. With `crossvalidate: auto`, `froi` holds out each shared run in
turn, selects locations from the remaining runs, and measures the held-out run.
It then averages the folds. Network sources cannot be held out, because network
maps have no run estimates, so a network cannot also be an evaluation map.

## Requesting analyses

```bash
nro run -P example -m froi -s fsnative -S 4
nro run -m froi --froi lang/main
nro run -m froi --froi-set development
```

A request runs every definition in set `main` unless `--froi` or `--froi-set`
is given. The planner adds the `contrasts` fits and `networks` maps that the
selected definitions need. Each participant, definition, space, and smoothing
level is one work item. A group work item at `node-dataset` follows once its
participants finish.

## Outputs

Participant outputs are named
`sub-P_froi-LABEL_space-S_smoothing-Nmm_desc-*`, where `LABEL` joins the
definition ID in camel case, for example `langSentences`. They include:

- `desc-values_table.tsv`, with one row per parcel, evaluation, and fold.
  Columns are `participant`, `parcel`, `evaluation`, `fold`, `value`,
  `locations`, `selected`, and `cutoff`, the lowest selected score. The fold
  `average` row is the participant's value.
- `desc-selection_weights.dscalar.nii`, with one map per parcel and fold, named
  `PARCEL_fold-FOLD`. Each map gives a location's weight in the average: 1 for
  selected locations under `binary` weighting, or the positive score under
  `continuous` weighting.
- `desc-froi_manifest.json`, which records the validated definition, inputs,
  and the reason when the participant could not contribute a value.

Group outputs use the prefix `froi-LABEL_node-dataset_space-S_smoothing-Nmm`.
They include the combined values table, a `desc-stats_table.tsv` with one-sample
and paired tests per parcel, and a manifest. The statistics columns are
`parcel`, `test`, `kind`, `n`, `mean`, `sd`, `sem`, `t`, `dof`, `p`,
`p_corrected`, and `correction`.

## Configuration

The `froi` module configuration holds only execution settings. Edit it with
`nro def edit module froi main`.

```{literalinclude} ../../nro/definitions/starters/configs/froi/main_froi.yml
:language: yaml
```
