---
section: First-level estimation
context_version: 1
requires: [ar1, ar_grid, precision_weighting]
---
{% if ar1 %}
Models were fitted by generalized least squares with an AR(1) noise model.
Each location was assigned the AR coefficient from the candidates
{{ ar_grid | join_and("or") }} that maximized the restricted likelihood, with
correlations defined over the original frame indices so that censoring gaps
were preserved.
{% else %}
Models were fitted by ordinary least squares.
{% endif %}
Contrasts were evaluated from the fitted coefficients and their covariance.
Contrasts that were not estimable in a run were omitted rather than set to
zero.

Within each participant, session and subject summaries pooled the original
runs directly{% if precision_weighting %}, weighting each run's effect by its
inverse estimated variance at each location{% else %} with equal weights{% endif %}.
Runs were treated as independent, and covariance between effects that shared a
run was retained. Degrees of freedom for pooled effects used the Satterthwaite
approximation [@satterthwaite1946approximate]. These summaries support
inference within a participant only. Effects are reported in percentage points
of BOLD signal per unit of each predictor, and no correction for multiple
comparisons was applied.
