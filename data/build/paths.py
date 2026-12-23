"""Shared paths for the dataset build pipelines (see data/README.md).

The build scripts live under data/build/ (some one level further down, in library/), so
every shared path is resolved from this module rather than each script's own
location. Built datasets land under data/train/ and data/eval/, kept separate from the
construction code here.
"""

from pathlib import Path


# data/build/ (this module) and its parent data/
BUILD_DIR = Path(__file__).parent
DATA_DIR = BUILD_DIR.parent

# vendored test repos - fetched by build/vendor_seed.py, gitignored
VENDOR_DIR = BUILD_DIR / "vendor"
REPOS_DIR = VENDOR_DIR / "custom-repos"

# committed repos we author as extra prompt contexts for the library pipeline, so every
# taxonomy category has a plausible repo it could be added to (alongside vendored python-api)
LIBRARY_REPOS_DIR = BUILD_DIR / "library" / "repos"

# the library categories taxonomy (committed) - the source of truth for the dataset
LIBRARY_TAXONOMY_FILE = BUILD_DIR / "library" / "taxonomy.yaml"

# built dataset output dirs (train splits gitignored, eval committed)
TRAIN_DIR = DATA_DIR / "train"
EVAL_DIR = DATA_DIR / "eval"
LIBRARY_USAGE_DIR = TRAIN_DIR / "library_usage"

# audit.py writes its report alongside the library pipeline's other docs
LIBRARY_REPORT_FILE = BUILD_DIR / "library" / "docs" / "REPORT.md"
