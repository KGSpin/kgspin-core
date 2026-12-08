"""``python -m kgspin_core.master_binding`` — the binder program. The I/O shell and its
argv / output / exit-code contract live in :mod:`kgspin_core.binder_program`, so this package stays a pure
function of (extract, service)."""

import sys

from kgspin_core.binder_program import main

if __name__ == "__main__":
    sys.exit(main())
