"""B5 — ONE source for the quorum.

`typing_policy.Q_MIN = 2` and the flow step's `observe_type.policy.quorum_min_families: 1`
once looked like two answers to one question. `Q_MIN` belonged to the legacy
`QuorumConsensusPolicy` (typing_policy -> type_resolution -> discovery_typing), which
nothing on the v6.3 flow path imported, and that chain has since been removed from the
engine. The flow policy is the only value the quorum gate reads, and the observation
contract REQUIRES it inline — there is no default for a constant to become.

Both halves stay pinned here: the flow path imports none of the legacy module names, and
the contract has no default quorum.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def test_the_flow_path_never_imports_the_legacy_quorum_constant():
    probe = (
        "import sys\n"
        "import kgspin_core.flow.bindings, kgspin_core.flow.spine_bindings\n"
        "import kgspin_core.flow.executor, kgspin_core.flow.compiler\n"
        "import kgspin_core.flow.agentic_bindings\n"
        "legacy = sorted(m for m in sys.modules if m in (\n"
        "    'kgspin_core.execution.typing_policy',\n"
        "    'kgspin_core.execution.type_resolution',\n"
        "    'kgspin_core.execution.discovery_typing'))\n"
        "print(','.join(legacy))\n")
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         cwd=str(REPO), check=True).stdout.strip()
    assert out == "", (
        f"the v6.3 flow path now imports {out}; `Q_MIN` would be a second quorum "
        f"source beside `observe_type.policy.quorum_min_families`")


def test_the_observation_contract_has_no_default_quorum():
    from kgspin_core.capabilities.contracts import ContractViolation, validate_observation_policy

    with pytest.raises(ContractViolation):
        validate_observation_policy({"dominance": {"test": "ratio", "threshold": 1.25},
                                     "abstention": ["UNKNOWN", "AMBIGUOUS"],
                                     "protection": ["identity_confirmed_entropy_lock"],
                                     "k_truncation": 5, "cut_name_master_min_families": 1},
                                    where="observe_type")


def test_a_flow_without_the_agreement_a_cut_name_s_master_vote_needs_is_refused_by_name():
    from kgspin_core.capabilities.contracts import ContractViolation, validate_observation_policy

    policy = {"quorum_min_families": 1, "dominance": {"test": "ratio", "threshold": 1.25},
              "abstention": ["UNKNOWN", "AMBIGUOUS"], "protection": ["identity_confirmed_entropy_lock"],
              "k_truncation": 5}
    with pytest.raises(ContractViolation, match="cut_name_master_min_families"):
        validate_observation_policy(policy, where="observe_type")
    for families in (0, 1, 2):
        read = validate_observation_policy({**policy, "cut_name_master_min_families": families}, where="observe_type")
        assert read.cut_name_master_min_families == families
    with pytest.raises(ContractViolation, match="cut_name_master_min_families"):
        validate_observation_policy({**policy, "cut_name_master_min_families": -1}, where="observe_type")
