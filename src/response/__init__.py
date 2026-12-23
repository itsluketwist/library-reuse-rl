"""Response processing: code metrics and stop reasons.

Parsing responses (reasoning, answer, code blocks and library usage) is done by the lure
package, in reward/.
"""

from src.response.metrics import code_metrics
from src.response.stop_reason import map_stop_reason


__all__ = [
    "code_metrics",
    "map_stop_reason",
]
