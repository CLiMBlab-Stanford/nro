"""The network-labeling reference maps packaged with nro.

This module has no dependencies, so configuration schemas and contract
migrations can name the references without loading the networks module.
``nro.modules.networks.references`` locates the installed files.
"""

# The empirical surface atlas: one fsaverage6 map per network, stored as
# named columns of one metric file per hemisphere.
SURFACE_ATLAS_FILES = (
    "network_reference_hemi-L_space-fsaverage6.func.gii",
    "network_reference_hemi-R_space-fsaverage6.func.gii",
)
SURFACE_ATLAS_METADATA = "network_reference_space-fsaverage6.json"
SURFACE_REFERENCE_IDENTIFIERS = (
    "aud",
    "cgop",
    "datna",
    "datnb",
    "dna",
    "dnb",
    "fpna",
    "fpnb",
    "lang",
    "pmppr",
    "salpmn",
    "smota",
    "smotb",
    "visc",
    "visp",
)

# Identifier and packaged file name of each MNI volume.
VOLUME_REFERENCE_FILES = (
    ("lana", "LanA_n806.nii"),
    ("du15_aud", "DU15_AUD.nii.gz"),
    ("du15_cgop", "DU15_CG_OP.nii.gz"),
    ("du15_datna", "DU15_dATN_A.nii.gz"),
    ("du15_datnb", "DU15_dATN_B.nii.gz"),
    ("du15_dna", "DU15_DN_A.nii.gz"),
    ("du15_dnb", "DU15_DN_B.nii.gz"),
    ("du15_fpna", "DU15_FPN_A.nii.gz"),
    ("du15_fpnb", "DU15_FPN_B.nii.gz"),
    ("du15_lang", "DU15_LANG.nii.gz"),
    ("du15_pmppr", "DU15_PM_PPr.nii.gz"),
    ("du15_salpmn", "DU15_SAL_PMN.nii.gz"),
    ("du15_smota", "DU15_SMOT_A.nii.gz"),
    ("du15_smotb", "DU15_SMOT_B.nii.gz"),
    ("du15_visc", "DU15_VIS_C.nii.gz"),
    ("du15_visp", "DU15_VIS_P.nii.gz"),
)

REFERENCE_IDENTIFIERS = SURFACE_REFERENCE_IDENTIFIERS + tuple(
    identifier for identifier, _ in VOLUME_REFERENCE_FILES
)
DEFAULT_REFERENCE_IDENTIFIERS = SURFACE_REFERENCE_IDENTIFIERS

# How networks receive reference labels: each reference labels a distinct
# network, or each reference ranks every network on its own.
LABELING_ASSIGNMENTS = ("one_to_one", "independent")

# Before version 2, the DU15 volumes had the identifiers that the empirical
# maps use now. Contract migrations rewrite recorded version-1 selections
# with this mapping.
VERSION_1_REFERENCE_IDENTIFIERS = {
    "lana": "lana",
    **{identifier: f"du15_{identifier}" for identifier in SURFACE_REFERENCE_IDENTIFIERS},
}

# The maps ship with the nro source, so artifact contracts identify them by
# this version instead of by file path. Increment it, and add a networks
# contract migration, whenever a packaged map changes content under its
# existing identifier.
LABELING_REFERENCES_VERSION = 2
