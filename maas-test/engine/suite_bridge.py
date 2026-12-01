# -*- coding: utf-8 -*-
"""Bridge to the battle-tested core suite (clients + 29 Anthropic / 26 OpenAI
functional cases, retry/rate-limit handling).

Development layout: this tool lives in <repo>/maas_tool/ and imports
test_suite.py from the parent directory.
Packaged layout: a copy of test_suite.py ships as suite.py next to this file.
The bridge prefers the local copy when present.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_parent = os.path.dirname(_here)

if os.path.exists(os.path.join(_here, "suite.py")):
    sys.path.insert(0, _here)
    import suite as ts
else:
    sys.path.insert(0, _parent)
    import test_suite as ts

__all__ = ["ts"]
