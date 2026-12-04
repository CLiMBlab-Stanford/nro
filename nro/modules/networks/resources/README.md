# Network-labeling reference maps

These 16 population reference maps let `networks` attach heuristic labels to
individualized networks:

- `LanA_n806.nii`
- the 15 `DU15_*.nii.gz` maps

`nro.modules.networks.labeling` projects each map into the target CIFTI space.
For each reference separately, it ranks the individualized networks and keeps
the configured number of top candidates.

The files were copied byte-for-byte from `climbprep/climbprep/resources/`,
where they support the reference-correlation code in `climbprep.parcellate`.
They are scientific inputs, but artifact contracts identify them by
`LABELING_REFERENCES_VERSION` in `nro/definitions/network_references.py`, not by
path. Do not modify or replace a map without incrementing that version and
adding a networks contract migration. Otherwise existing labeled networks stay
fresh even though their labels came from the old map.
