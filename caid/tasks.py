"""
Central registry of all task names and their types.

Import from here — never redefine these lists in other modules.
"""

PRIMARY_TASKS: list[str] = [
    "disorder_pdb",
    "disorder_nox",
    "binding",
    "binding_idr",
    "linker",
]

BINARY_TASKS: list[str] = PRIMARY_TASKS  # all primary tasks are binary classification

CONTINUOUS_TASKS: list[str] = ["chezod_z", "plddt", "rsa"]

MULTICLASS_TASKS: list[str] = ["elm_motif_class"]

PROTEIN_LEVEL_TASKS: list[str] = ["llps_driver"]

ALL_TASKS: list[str] = PRIMARY_TASKS + CONTINUOUS_TASKS + MULTICLASS_TASKS + PROTEIN_LEVEL_TASKS
