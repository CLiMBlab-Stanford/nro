"""The network-labeling reference maps packaged with nro.

This module has no dependencies, so configuration schemas and contract
migrations can name the references without loading the networks module.
``nro.modules.networks.references`` locates the installed files.
"""

# Identifier and packaged file name of each map, in default labeling order.
REFERENCE_FILES = (
    ("lana", "LanA_n806.nii"),
    ("aud", "DU15_AUD.nii.gz"),
    ("cgop", "DU15_CG_OP.nii.gz"),
    ("datna", "DU15_dATN_A.nii.gz"),
    ("datnb", "DU15_dATN_B.nii.gz"),
    ("dna", "DU15_DN_A.nii.gz"),
    ("dnb", "DU15_DN_B.nii.gz"),
    ("fpna", "DU15_FPN_A.nii.gz"),
    ("fpnb", "DU15_FPN_B.nii.gz"),
    ("lang", "DU15_LANG.nii.gz"),
    ("pmppr", "DU15_PM_PPr.nii.gz"),
    ("salpmn", "DU15_SAL_PMN.nii.gz"),
    ("smota", "DU15_SMOT_A.nii.gz"),
    ("smotb", "DU15_SMOT_B.nii.gz"),
    ("visc", "DU15_VIS_C.nii.gz"),
    ("visp", "DU15_VIS_P.nii.gz"),
)

REFERENCE_IDENTIFIERS = tuple(identifier for identifier, _ in REFERENCE_FILES)

# The maps ship with the nro source, so artifact contracts identify them by
# this version instead of by file path. Increment it, and add a networks
# contract migration, whenever a packaged map changes content under its
# existing identifier.
LABELING_REFERENCES_VERSION = 1
