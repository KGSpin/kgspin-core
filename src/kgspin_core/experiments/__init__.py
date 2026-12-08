"""Engine-side library code for experiment runs.

Nothing here is on a production extraction path: these helpers build the run-time values that
only flows under ``flows/experiments/`` may name (``placeholders.EXPERIMENT_ONLY_SLOTS``), with
the canonical-id firewall the experiment plan requires. No domain literal: every
input (gold file, partition file, frame) arrives by path or argument.
"""
