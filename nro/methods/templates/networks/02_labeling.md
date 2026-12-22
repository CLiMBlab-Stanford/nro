---
section: Network labeling
context_version: 2
when: "labeling"
requires: [labeling, one_to_one, candidates_per_reference, empirical_references, du15_references, language_reference]
---
Networks were given heuristic labels by spatial correspondence with population
reference maps:
{%- if empirical_references %} empirical fsaverage6 maps of the
{{ empirical_references | join_and }}
{{ "network" if empirical_references | length == 1 else "networks" }}, packaged
with nro and built from individualized networks that had been matched one to one
with the networks of @du2024organization
{%- endif %}
{%- if du15_references %}{% if empirical_references %};{% endif %} the
{{ du15_references | join_and }}
{{ "network" if du15_references | length == 1 else "networks" }} of @du2024organization
{%- endif %}
{%- if language_reference %}{% if empirical_references or du15_references %};{% endif %}
the probabilistic language atlas of @lipkin2022probabilistic
{%- endif %}. Each reference map was carried into the participant's target
geometry and correlated spatially with every network map.
{%- if one_to_one %} Each reference was paired with a different network by
the assignment that maximized the summed correlation, and that network received
its first label. Up to {{ candidates_per_reference }} labels per reference were
ranked by the best summed correlation of any assignment that paired the
reference with each network. When there were fewer networks than references,
the references left unpaired received no first label.
{%- else %} For each reference, the {{ candidates_per_reference }} most
correlated networks received its label, in rank order.
{%- endif %} A network could receive several labels. Networks that no reference
selected kept numeric identifiers. These labels describe spatial similarity and
are not functional localizer results.
