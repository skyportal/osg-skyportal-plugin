"""
ZTF forced photometry wrapper — runs inside the skydiff image on an OSG worker.

Same contract as roman_forced_phot_wrapper, with the cookies of an IRSA session in
``irsa_session.json`` if the request came with a login.
"""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from .roman_forced_phot_wrapper import main, runtime_env
except ImportError:
    from roman_forced_phot_wrapper import main, runtime_env  # shipped per-job


def run(inputs: dict) -> dict:
    work = Path.cwd()
    runtime_env(work)
    try:
        from .ztf_forced_phot_bridge import run_from_skyportal_inputs
    except ImportError:
        from ztf_forced_phot_bridge import run_from_skyportal_inputs  # shipped per-job

    return run_from_skyportal_inputs(inputs, work_dir=work)


if __name__ == "__main__":
    sys.exit(main(run))
