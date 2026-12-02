---
section: First-level design
context_version: 1
requires: [observed, participants, models, spaces, smoothing_mm, surface_smoothing, volume_smoothing, hrfs, runs, omitted_runs, input_filter, confound_regressors, outlier_kinds, nuisance_variance_explained, minimum_temporal_rank, minimum_temporal_rank_fraction]
---
{% if observed %}
First-level task models ({{ models | join_and }}) were fitted to {{ runs }}
functional {{ runs | plural("run") }} from {{ participants }}
{{ participants | plural("participant") }} in the {{ spaces | join_and }}
{{ spaces | length | plural("space") }} at {{ smoothing_mm | join_and }} mm FWHM
smoothing.{% if omitted_runs %} For {{ omitted_runs | count_of(runs) }} runs,
censoring left no identifiable temporal model, and these runs contributed no
estimates.{% endif %}
{% if volume_smoothing %}Volumes were smoothed with a Gaussian filter in SciPy
[@virtanen2020scipy].{% endif %}
{% if surface_smoothing %}Surface data were smoothed on the midthickness
surface with Connectome Workbench [@marcus2011workbench].{% endif %}
{% else %}
First-level task models were fitted separately to each functional run of
every participant{% if input_filter %} that matched the configured input
filter{% endif %}.
{% endif %}
Models used the preprocessed functional series, without the additional
cleaning applied for connectivity analyses.

Event predictors were convolved with the
{% if hrfs %}{{ hrfs | join_and }} canonical hemodynamic response
{{ hrfs | length | plural("function") }}{% else %}SPM or Glover canonical
hemodynamic response function specified by each model{% endif %}
[@friston1998event; @glover1999deconvolution] as implemented in Nilearn
[@abraham2014machine], normalized to unit sum. Events with positive duration
kept their recorded amplitude and duration, and zero-duration events were
unit-area impulses. At each location, the response was converted to percent
signal change relative to its mean over retained frames. {% if outlier_kinds %}Frames flagged as
{{ outlier_kinds | join_and("or") }} outliers were excluded from estimation
rather than interpolated.{% endif %} No temporal filtering was applied.
{% if confound_regressors %}The nuisance candidates were
{{ confound_regressors | join_series }}. They were scaled to unit root mean square
and reduced by singular value
decomposition to the components explaining
{{ nuisance_variance_explained | pct(1) }} of their variance. The number of
nuisance components was capped so that at least the larger of
{{ minimum_temporal_rank }} dimensions and
{{ minimum_temporal_rank_fraction | pct }} of the dimensions remaining after
the task terms stayed free for error estimation.{% else %}No confound
regressors were selected.{% endif %}
Task and nuisance terms
were fitted jointly, so task effects kept their original parameterization.
