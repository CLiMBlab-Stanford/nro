---
section: Functional regions of interest
context_version: 1
when: "observed"
requires: [observed, participants, spaces, smoothing_mm, analyses]
---
Functional regions of interest (fROIs) were defined in each of {{ participants }}
{{ participants | plural("participant") }} [@fedorenko2010new] in the
{{ spaces | join_and }} {{ spaces | length | plural("space") }} at
{{ smoothing_mm | join_and }} mm FWHM smoothing.
{% for analysis in analyses %}

For the {{ analysis.id }} analysis, fROIs were defined from
{{ analysis.selection }} as {{ analysis.criterion }}.
{%- if analysis.parcels %} Locations were selected separately within each of
{{ analysis.parcels }}
{%- if analysis.parcel_set == "language" %} [@fedorenko2010new]
{%- elif analysis.parcel_set == "md" %} [@fedorenko2013broad]
{%- elif analysis.parcel_set == "tom" %} [@dufour2013similar]
{%- endif %}, projected into each participant's space, and restricted to grey
matter or cortex.
{%- else %} Locations were selected within grey matter, or within cortex for
surface spaces.
{%- endif %}
{%- if analysis.network_selection %} Network maps were estimated from
connectivity data separate from the evaluation tasks, so selection used no
evaluation data.
{%- elif analysis.crossvalidate != "none" %} When the selection and an
evaluation map shared runs, each run was held out in turn: fROIs were defined
from the remaining runs and measured in the held-out run, and the values were
averaged across folds.
{%- endif %} Each fROI's response was the
{{ "selection-weighted" if analysis.continuous else "unweighted" }} mean of
{{ analysis.evaluations | join_and }} across its locations.
Group effects were tested with one-sample t-tests across participants
{%- if analysis.comparisons %}, and the comparisons {{ analysis.comparisons | join_and }}
with paired t-tests
{%- endif %}, correcting p values across fROIs
{%- if analysis.correction == "fdr" %} with the false discovery rate
[@benjamini1995controlling].
{%- elif analysis.correction == "holm" %} with Holm's step-down procedure.
{%- elif analysis.correction == "bonferroni" %} with the Bonferroni correction.
{%- else %}; no correction was applied.
{%- endif %}
{% endfor %}
