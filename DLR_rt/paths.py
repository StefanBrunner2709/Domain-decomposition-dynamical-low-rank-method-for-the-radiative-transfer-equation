"""
Where the results go. Default: is the current repository.
If we use this on the HPC we want to set DLR_RT_OUTPUT=$SCRATCH/dlr_rt then data/ and plots/ are created there
"""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

def output_root() -> Path:
    """ 
    Resolves where the results go.
    """
    env = os.environ.get("DLR_RT_OUTPUT")
    if env:
        return Path(env).expanduser().resolve()
    # if it is installed no repo next to the script, then use the current working directory
    return REPO if (REPO / "pyproject.toml").exists() else Path.cwd()

def data_dir(*parts) -> Path:
    """ 
    Where the data goes
    """
    p = output_root().joinpath("data", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p

def plots_dir(*parts) -> Path:
    """ 
    Where the plots go
    """
    p = output_root().joinpath("plots", *parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
