"""Short name for striker.utils.constants.

Both `import striker.constants` and `from striker import constants` work. On
import this module puts striker.utils.constants in its place, so the two names
are the same module object (one copy of its state; monkeypatching either
name patches both, and pickles name the full module).
"""
import sys

from striker.utils import constants as _canonical

sys.modules[__name__] = _canonical
