"""Default data and run directories, resolved from this source tree.

Explicit CLI --data/--output arguments and notebook settings can override
these defaults. Changing the process working directory does not change them.
"""

from pathlib import Path

VERSION = "01c00"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRECTORY = PROJECT_ROOT / "src"
# PWA93_DIRECTORY = PROJECT_ROOT.parent / "PWA93"
PWA93_DIRECTORY = PROJECT_ROOT / "PWA93"
LECSK_DIRECTORY = PROJECT_ROOT.parents[1] / "lecsk" / "00g00" / "json"
DEFAULT_RUN_DIRECTORY = PROJECT_ROOT / "cutoff_refit_results"
DEFAULT_FIT_DIRECTORY = DEFAULT_RUN_DIRECTORY / "pwa93_fit"
DEFAULT_ERE_FIT_DIRECTORY = DEFAULT_RUN_DIRECTORY / "ere_fit"
DEFAULT_PHASE_DIRECTORY = DEFAULT_RUN_DIRECTORY / "full_nlo_results"
