# Changelog

## 0.3.0: first public release

The first public release of kgspin-core, a knowledge-graph extraction engine for Python, deterministic by default. It
includes:

- the extraction engine: eight flows (`fan_out_*`, `discovery_*`, `agentic_*`), compiled-bundle loading, and the
  decision ledger;
- the extraction runner, `scripts/spec/run_v63_extract.py`;
- the `kgspin` command (`backends`, `validate-disjoint`);
- the unit tests that run on synthetic data.

Install from source at the `v0.3.0` tag; see `README.md`. Known limitations are in `KNOWN_LIMITATIONS.md`.
