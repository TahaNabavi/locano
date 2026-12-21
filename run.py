"""Development launcher: ``python run.py`` or ``pythonw run.py``.

Equivalent to ``python -m local_ai_studio``; provided so the app can be started
from an IDE or by double-clicking without installing the package.
"""

from __future__ import annotations

import sys

from local_ai_studio.app import main

if __name__ == "__main__":
    sys.exit(main())
