# Security policy

## Reporting a vulnerability

Please report security issues privately to **security@kgspin.pro**. Do not open a public
issue, pull request or discussion for a suspected vulnerability.

Include, where you can:
- the affected repository and the commit hash or tag;
- what the issue is and what an attacker could do with it;
- steps to reproduce, or a proof of concept;
- whether you believe it is already public.

What happens next:
1. We acknowledge your report.
2. We confirm or rule out the issue and tell you which.
3. If confirmed, we prepare a fix, agree a disclosure date with you, and credit you in the release notes unless you
   ask us not to.

Please give us a reasonable chance to fix the issue before you disclose it.

## Supported versions

This project is published on PyPI (`kgspin-core`, and the `kgspin` package that installs it with an example) and as
source from git tags of the form `v<version>`. Releases are built and uploaded by the repository's release workflow
from the tagged commit. Security fixes are made on the latest release only; older releases are not patched.

| version | supported |
|---|---|
| latest release (`v<version>` tag) | yes |
| older releases | no |
| untagged commits | no |

## Trust boundary: model weights

This software **downloads model weights at run time from third-party endpoints** (Hugging Face and the spaCy model
releases), the first time a model is used. Those weights are not part of this repository and are not reviewed by this
project. Loading a model runs third-party files on your machine, so treat every model source as a trust boundary:

- download models only from sources you trust, and pin the model names you use;
- in restricted environments, pre-download the weights, review them, and run with network access to model hosts
  disabled;
- the models this repository loads, with their source endpoints and licences, are listed in `NOTICE`.

## Trust boundary: plugins

A bundle may declare plugins. When it does, the engine loads each plugin's Python code and executes it: from the local
plugin cache (`KGSPIN_PLUGIN_CACHE_DIR`) when a copy is there, otherwise fetched from the admin server at
`KGSPIN_ADMIN_URL`. The fetch does not enforce TLS and does not verify a signature, and a cached file is executed as
it is: the admin server and the cache directory are trusted completely. A bundle that declares no plugins loads no
plugin code. Point `KGSPIN_ADMIN_URL` only at a server you control, and keep the cache directory writable only by you.

## Known limitations

- **Downloaded model weights are not verified against a hash**, and only GLiNER's default model
  (`urchade/gliner_medium-v2.1` at `40ec4193…`) and the relation model (the default
  `knowledgator/gliner-relex-large-v1.0` at `4aedc922…`, or the revision a bundle's `relation_model` sets) are
  pinned to a revision. The software does not check a checksum or signature of the files it downloads, and every
  other model (MiniLM, the NLI cross-encoder, the encoder GLiNER's default model reads its configuration and tokenizer
  from) resolves to the latest revision at download time. If a model endpoint, a mirror or the network path is compromised, modified weights would
  be loaded without warning. Until verification is added, use the mitigations above.
- **Plugin code is fetched over plain HTTP and executed unsigned** (see "Trust boundary: plugins").

## Scope

In scope: the code in this repository at a supported tag. Out of scope: third-party models and data, the user's own
database installation, and vulnerabilities in dependencies that are already reported upstream (report those upstream;
tell us if our pinned version is affected).
