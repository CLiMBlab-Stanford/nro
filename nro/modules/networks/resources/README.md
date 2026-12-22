# Network-labeling reference maps

`networks` attaches heuristic labels to individualized networks with these
packaged population maps:

- `network_reference_hemi-{L,R}_space-fsaverage6.func.gii` hold the 15
  empirical network maps, one named column per network, NaN on the medial wall
  and wherever the atlas is undefined. `network_reference_space-fsaverage6.json`
  records how they were built: the `network_reference/reference_atlas` study
  analysis, its commit, the participant count, and the SHA-256 digest of the
  study output they were copied from.
- `LanA_n806.nii` is the LanA probabilistic language atlas.
- The 15 `DU15_*.nii.gz` maps are the DU15 networks in MNI space.

`nro.modules.networks.labeling` carries each map into the target CIFTI space.
The LanA and DU15 files were copied byte-for-byte from
`climbprep/climbprep/resources/`, where they support the reference-correlation
code in `climbprep.parcellate`.

The maps are scientific inputs, but artifact contracts identify them by
`LABELING_REFERENCES_VERSION` in `nro/definitions/network_references.py`, not by
path. Do not modify or replace a map without incrementing that version and
adding a networks contract migration. Otherwise existing labeled networks stay
fresh even though their labels came from the old map.
