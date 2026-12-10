import os
import sys

# The renderer (OpenCOLE + layoutlib, with this project's changes) is vendored under third_party/;
# put it first so an installed upstream copy cannot shadow it.
_OPENCOLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "third_party", "opencole")
if _OPENCOLE not in sys.path:
    sys.path.insert(0, _OPENCOLE)
