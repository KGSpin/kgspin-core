"""Logging configuration for kgspin-core.

 Standardized logging levels across the extraction pipeline.
"""

import logging

TRACE = 5
logging.addLevelName(TRACE, "TRACE")
