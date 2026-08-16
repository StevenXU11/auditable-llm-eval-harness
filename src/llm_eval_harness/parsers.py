"""Optional legacy-asset adapters used by the dashboard.

The public portfolio edition ships dynamic Dataset snapshots instead of any
private benchmark or human reference. These adapters therefore return empty
maps; the dashboard reads Case snapshots from each Run's review queue.
"""

from pathlib import Path
from typing import Any


def load_case_sources(root: Path) -> dict[str, Any]:
    return {}


def load_human_annotations(root: Path) -> dict[str, Any]:
    return {}


def load_case_rubrics(root: Path) -> dict[str, Any]:
    return {}
