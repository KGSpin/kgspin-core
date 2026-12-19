# Contributing

Thank you for your interest. Bug reports, documentation fixes and pull requests are welcome. For general questions,
write to info@kgspin.pro.

## Code of conduct

This project follows the Contributor Covenant 2.1; see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Licence of contributions

This project is licensed under the Apache License, Version 2.0. By contributing, you agree that your contribution is
licensed under the same licence (Apache-2.0 section 5). There is **no contributor licence agreement (CLA)**.

## Developer Certificate of Origin (DCO)

Every commit must be signed off to certify the Developer Certificate of Origin 1.1
(https://developercertificate.org/). Sign off with:

```bash
git commit -s
```

which adds this line to the commit message, using your real name and an e-mail address you control:

```
Signed-off-by: Your Name <your.email@example.org>
```

Pull requests with unsigned commits cannot be merged. To sign off commits you already made:
`git rebase --signoff <base>`, then force-push your branch.

## Setting up

To develop, install from source. With uv, `uv sync` installs everything, including the sibling package
`kgspin-interface` from its public repository. With pip, which does not read uv's sources, install the sibling first: a
kgspin-interface that has `PreprocessingError`. Until kgspin-interface 0.60.0 is released, that is the `experimental`
branch commit `uv.lock` pins (from a clone at that commit, or
`pip install "kgspin-interface @ git+https://github.com/kgspin/kgspin-interface@62bf42f6263c8f46913d9cb32618a6dc061b3afc"`).
From a clone:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -e packaging/kgspin --no-deps
```

The last line installs the `kgspin` package (`kgspin-quickstart`), which some unit tests import; with uv, run
`uv pip install -e packaging/kgspin --no-deps` after `uv sync` (and again after each later `uv sync`, which removes
it).

The spaCy model `en_core_web_sm` 3.8.0 is not a package dependency (PyPI does not accept a URL dependency). `uv sync`
installs it from the `spacy-model` dependency group; with pip, install it with the command in the README's "Install".

## Running the tests

```bash
pytest tests/unit
```

Some tests load a model; the first run downloads its weights from Hugging Face (see `NOTICE`), so it needs network
access once.

All kept tests must pass before a pull request is merged. If you change behaviour, add or update a test.

## Pull requests

- Keep each pull request to one change, with a short description of what and why.
- Run the linter CI runs before pushing: `ruff check src`. CI does not run `ruff check .` (the whole checkout) or
  `mypy src`, and neither passes on a clean checkout yet.
- Do not commit credentials, personal data, model weights, or data you do not have the right to redistribute.

## Reporting security issues

Do not open a public issue. Follow [SECURITY.md](SECURITY.md).
