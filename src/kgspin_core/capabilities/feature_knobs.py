"""The per-feature ablation knobs and bundle modes.

The feature-wireup fields contract (§2): every merged feature has a
declared ON/OFF knob, default ON (today's main), and a declared OFF that
reproduces the behaviour before the feature landed — so a tuning run can ablate
each one and every ablation run says, in its ledger header, which were ON.

WHY THE CONTRACT'S NAMESPACE IS NOT ALWAYS A CAPABILITY. The contract names a
knob by the FEATURE's home (``typing.span_attributed_votes``,
``seating.dependency_first``, ``identity_snap.mention_index``). Knobs live on
steps, and a feature acts at the steps that run it — span-attributed votes are
cast at ``detect_entities`` (discovery) and ``evidence_model_ner`` (fan-out); the
mention index places votes at those two and claimed runs at ``claim_spans``.
So each knob keeps the contract's LEAF name exactly and is declared on every
capability where the feature acts (``hosts``). This table is the mapping the
contract asks core to record; tuning tools read it.

Nothing here decides behaviour: the handlers read the knobs through the
registry (``spine_bindings._knob``). This module only names them, for the ledger
header (:func:`feature_states`) and the capability-registry export.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Tuple

__all__ = ["FeatureKnob", "FEATURE_KNOBS", "BUNDLE_MODES", "feature_states"]


@dataclass(frozen=True)
class FeatureKnob:
    feature: str
    #: the contract's name for the knob (CONTRACT-20261003 §2)
    contract: str
    #: the knob name on every host step (= the contract's leaf)
    knob: str
    #: the capabilities that declare it (where the feature acts)
    hosts: Tuple[str, ...]
    #: the R10 mechanism the feature's decisions are ledgered under
    mechanism: str
    default: Any
    off: Any
    off_means: str
    source: str
    #: True when ON is DECLARED in the flow definitions and OFF is the key
    #: absent (no registry default: the chosen-values doctrine refuses an empty
    #: list, so absence is the OFF).
    declared_in_flow: bool = False


FEATURE_KNOBS: Tuple[FeatureKnob, ...] = (
    FeatureKnob(
        feature="span-attributed votes", contract="typing.span_attributed_votes",
        knob="span_attributed_votes", hosts=("detect_entities", "evidence_model_ner"),
        mechanism="vote_attribution", default=True, off=False,
        off_means="every vote placed on a mention counts there (before vote attribution)",
        source="vote attribution"),
    FeatureKnob(
        feature="seat prior on bound anchor", contract="seating.seat_prior_on_bound_anchor",
        knob="seat_prior_on_bound_anchor", hosts=("extract_relationships_trigger",),
        mechanism="seat_prior", default=True, off=False,
        off_means="a held anchor bind casts no seat prior",
        source="seat prior on bound anchor"),
    FeatureKnob(
        feature="dependency-first seating", contract="seating.dependency_first",
        knob="dependency_first", hosts=("extract_relationships_trigger", "bind_relationships"),
        mechanism="seat_basis", default=True, off=False,
        off_means="positional seating only: rightmost typed subject before the "
                  "trigger, first typed object after it",
        source="dependency-first seating"),
    FeatureKnob(
        feature="mention-index clustering", contract="identity_snap.mention_index",
        knob="mention_index",
        hosts=("detect_entities", "evidence_model_ner", "claim_spans"),
        mechanism="mention_index", default=True, off=False,
        off_means="string identity (normalized surface and section), no positional "
                  "placement",
        source="mention index"),
    FeatureKnob(
        feature="mention projection", contract="identity_snap.project_mentions",
        knob="project_mentions", hosts=("identity_snap",),
        mechanism="mention_projection", default=True, off=False,
        off_means="objects placed only where a detector fired",
        source="mention projection (knob existed)"),
    FeatureKnob(
        feature="fan-out GLiNER birth", contract="evidence_model_ner.birth_components",
        knob="birth_components", hosts=("evidence_model_ner",),
        mechanism="model_detection", default=("gliner",), off=None,
        off_means="key absent: models are evidence only on fan-out (before "
                  "fan-out-restore); ON births only inside anchor windows "
                  "(fan_window must be declared)",
        source="fan-out restore (knob adopted)",
        declared_in_flow=True),
)

#: Bundle-side modes (blueprint declares; absent = today's behaviour).
BUNDLE_MODES: Tuple[Tuple[str, str, str], ...] = (
    ("gliner_label_mode", "legacy_union", "plain_set: one GLiNER call on ontology.<TYPE>.model_label"),
    ("relationships.<REL>.model_label", "absent", "declared on every predicate: GLiREL asked in model labels"),
    ("ontology.<TYPE>.surface_policy", "absent", "per-type canonical surface of a compound (ADR-107 amendment 1)"),
    ("compound_formation", "absent", "a declared predicate formed lead -> remainder"),
    ("relationships.<REL>.embedded_master", "absent",
     "subj | obj: a master head births its run as a host"),
)


def feature_states(flow: Any, bundle: Any) -> Dict[str, Any]:
    """What one run had ON: every feature knob's value on every host step the
    flow runs (``not_in_flow`` when it runs none), and the bundle's modes.

    Stamped into the ledger header so an ablation run is self-describing.
    """
    knobs: Dict[str, Any] = {}
    for fk in FEATURE_KNOBS:
        per_step: Dict[str, Any] = {}
        for step in getattr(flow, "steps", ()):
            if step.capability.name in fk.hosts and fk.knob in step.capability.knobs:
                value = step.knobs.get(fk.knob, step.capability.knobs[fk.knob].default)
                if value is None:
                    value = "absent"
                elif isinstance(value, (list, tuple)):
                    value = sorted(str(v) for v in value)
                per_step[f"{step.index}:{step.capability.name}"] = value
        knobs[fk.contract] = per_step or "not_in_flow"
    return {"knobs": knobs, "bundle": _bundle_modes(bundle)}


def _bundle_modes(bundle: Any) -> Mapping[str, Any]:
    if bundle is None:
        return {}
    # The mode as the ENGINE consumes it (`gliner_model_labels` is the read the
    # label plan makes; it is None exactly when the mode is legacy_union).
    out: Dict[str, Any] = {"gliner_label_mode": ("plain_set" if bundle.gliner_model_labels
                                                 is not None else "legacy_union")}
    out["relation_model_labels"] = "declared" if bundle.relation_model_labels else "absent"
    policies = {t: bundle.ontology[t].surface_policy for t in sorted(bundle.ontology)}
    policies = {t: p for t, p in policies.items() if p is not None}
    out["surface_policy"] = policies or "absent"
    block = bundle.compound_formation
    out["compound_formation"] = ("absent" if block is None
                                 else "enabled" if block.get("enabled") else "disabled")
    # Stamped only when the artifact declares the lever (6.3.31 carries the
    # factors), so the header of every earlier artifact is the header it had
    if bundle.embedded_master_factors is not None:
        out["embedded_master"] = {
            str(p): {"seat": bundle.relationships[p].embedded_master,
                     "by_genre": bundle.relationships[p].embedded_master_by_genre}
            for p in bundle.relationships
            if bundle.relationships[p].embedded_master != "off"
            or bundle.relationships[p].embedded_master_by_genre} or "off"
    return out
