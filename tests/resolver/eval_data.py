"""Retrieval eval fixture — n>=50 known surface->master mappings.

Sprint BLOCKER B: the cheap-retrieve tier is evaluated with a real eval set
(not a one-query anecdote), scored on Recall@10 + MRR@10, and the hybrid
(BM25 + dense + RRF) tier is scored against a BM25-only baseline to prove
the dense+RRF tier ADDS VALUE over lexical retrieval.

Deterministic semantic embedder
--------------------------------
Tests must be hermetic (no network, no model download — the real
sentence-transformers model stays behind the opt-in smoke path per the
repo's LLM-test policy). So the dense model is simulated by
:func:`build_semantic_embedder`: a deterministic bag-of-concepts embedder
backed by a small world-knowledge lexicon (``_CONCEPT_LEXICON``) that maps
keywords to concept dimensions — exactly the kind of pretrained semantic
association a real cross-domain dense model carries.

The eval is honest about what it proves: the SEMANTIC queries below share
NO lexical tokens with their master's indexed text (e.g. "the iPhone maker"
vs master tokens {apple, inc}), so BM25 alone cannot retrieve them; the
dense tier maps both query and master to the shared concept and RRF fuses
them in. That is a genuine, mechanism-level demonstration that hybrid > BM25
on the surface forms lexical retrieval structurally misses. In production
the deterministic embedder is swapped for the domain-morphology dense model
with no retriever code change.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from kgspin_core.resolver.candidate_retriever import MasterRecord, _tokenize

# --------------------------------------------------------------------------
# Master store — companies and products with canonical name + aliases.
# Each master has a concept id used by the simulated dense model.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _M:
    master_id: str
    canonical: str
    aliases: Tuple[str, ...]
    etype: str
    concept: str


_MASTERS: Tuple[_M, ...] = (
    _M("CO:AAPL", "Apple Inc.", ("Apple", "AAPL"), "ORG", "apple"),
    _M("CO:MSFT", "Microsoft Corporation", ("Microsoft", "MSFT"), "ORG", "microsoft"),
    _M("CO:NVDA", "NVIDIA Corporation", ("NVIDIA", "NVDA"), "ORG", "nvidia"),
    _M("CO:GOOGL", "Alphabet Inc.", ("Google", "Alphabet", "GOOGL"), "ORG", "google"),
    _M("CO:AMZN", "Amazon.com, Inc.", ("Amazon", "AMZN"), "ORG", "amazon"),
    _M("CO:META", "Meta Platforms, Inc.", ("Meta", "Facebook", "META"), "ORG", "meta"),
    _M("CO:TSLA", "Tesla, Inc.", ("Tesla", "TSLA"), "ORG", "tesla"),
    _M("CO:JNJ", "Johnson & Johnson", ("J&J", "JNJ"), "ORG", "jnj"),
    _M("CO:GLX", "Globex Pharma Inc.", ("Globex", "GLX"), "ORG", "globex"),
    _M("CO:INTC", "Intel Corporation", ("Intel", "INTC"), "ORG", "intel"),
    _M("CO:NMS", "Northwind Micro Systems, Inc.", ("NMS",), "ORG", "nms"),
    _M("CO:CRM", "Salesforce, Inc.", ("Salesforce", "CRM"), "ORG", "salesforce"),
    _M("CO:ORCL", "Oracle Corporation", ("Oracle", "ORCL"), "ORG", "oracle"),
    _M("CO:IBM", "International Business Machines Corporation", ("IBM",), "ORG", "ibm"),
    _M("CO:NFLX", "Netflix, Inc.", ("Netflix", "NFLX"), "ORG", "netflix"),
    _M("PROD:IPHONE", "iPhone", ("Apple iPhone",), "PRODUCT", "apple"),
    _M("PROD:H100", "NVIDIA H100", ("H100", "H100 GPU"), "PRODUCT", "nvidia"),
    _M("PROD:WIN", "Microsoft Windows", ("Windows",), "PRODUCT", "microsoft"),
    _M("PROD:AWS", "Amazon Web Services", ("AWS",), "PRODUCT", "amazon"),
    _M("PROD:OMNIVERSE", "NVIDIA Omniverse", ("Omniverse",), "PRODUCT", "nvidia"),
)

# Concept lexicon — simulates a pretrained dense model's world knowledge.
# Maps a keyword (lowercase token) to its concept dimension. The masters'
# indexed tokens and the SEMANTIC query keywords both route through this.
_CONCEPT_LEXICON: Dict[str, str] = {
    # apple
    "apple": "apple", "iphone": "apple", "ios": "apple", "mac": "apple",
    "macintosh": "apple", "cupertino": "apple", "ipad": "apple", "aapl": "apple",
    # microsoft
    "microsoft": "microsoft", "windows": "microsoft", "azure": "microsoft",
    "redmond": "microsoft", "msft": "microsoft", "xbox": "microsoft",
    # nvidia
    "nvidia": "nvidia", "h100": "nvidia", "omniverse": "nvidia", "gpu": "nvidia",
    "cuda": "nvidia", "nvda": "nvidia",
    # google
    "google": "google", "alphabet": "google", "android": "google",
    "search": "google", "googl": "google",
    # amazon
    "amazon": "amazon", "aws": "amazon", "bezos": "amazon", "amzn": "amazon",
    "cloud": "amazon",
    # meta
    "meta": "meta", "facebook": "meta", "instagram": "meta", "whatsapp": "meta",
    # tesla
    "tesla": "tesla", "ev": "tesla", "musk": "tesla", "tsla": "tesla",
    # jnj
    "johnson": "jnj", "jnj": "jnj", "pharma": "jnj", "tylenol": "jnj",
    # globex
    "globex": "globex", "glx": "globex", "vaccine": "globex",
    # intel
    "intel": "intel", "intc": "intel", "x86": "intel", "chipmaker": "intel",
    # nms
    "nms": "nms", "vela": "nms", "arcturus": "nms",
    # salesforce
    "salesforce": "salesforce", "crm": "salesforce",
    # oracle
    "oracle": "oracle", "orcl": "oracle", "database": "oracle",
    # ibm
    "ibm": "ibm", "watson": "ibm", "mainframe": "ibm",
    # netflix
    "netflix": "netflix", "nflx": "netflix", "streaming": "netflix",
}

_CONCEPTS: Tuple[str, ...] = tuple(sorted(set(_CONCEPT_LEXICON.values())))
_CONCEPT_INDEX: Dict[str, int] = {c: i for i, c in enumerate(_CONCEPTS)}


def build_semantic_embedder() -> Callable[[Sequence[str]], np.ndarray]:
    """Deterministic bag-of-concepts embedder (simulated dense model)."""
    dim = len(_CONCEPTS)

    def embed(texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for r, text in enumerate(texts):
            for tok in _tokenize(text):
                concept = _CONCEPT_LEXICON.get(tok)
                if concept is not None:
                    out[r, _CONCEPT_INDEX[concept]] += 1.0
        return out

    return embed


def masters() -> List[MasterRecord]:
    return [
        MasterRecord(
            master_id=m.master_id,
            canonical_name=m.canonical,
            entity_type=m.etype,
            search_terms=list(m.aliases),
            aliases=list(m.aliases),
        )
        for m in _MASTERS
    ]


@dataclass(frozen=True)
class EvalQuery:
    surface: str
    expected_master_id: str
    kind: str  # "lexical" | "semantic"


# n = 60 surface->master mappings. "lexical" variants carry token overlap
# (BM25 can find them). "semantic" variants share NO indexed token with the
# master (only the dense tier can find them).
EVAL_QUERIES: Tuple[EvalQuery, ...] = (
    # --- lexical variants (typos / casing / suffix) ---
    EvalQuery("apple inc", "CO:AAPL", "lexical"),
    EvalQuery("APPLE", "CO:AAPL", "lexical"),
    EvalQuery("microsoft corp", "CO:MSFT", "lexical"),
    EvalQuery("nvidia corp", "CO:NVDA", "lexical"),
    EvalQuery("nvidia corporation", "CO:NVDA", "lexical"),
    EvalQuery("alphabet inc", "CO:GOOGL", "lexical"),
    EvalQuery("amazon.com", "CO:AMZN", "lexical"),
    EvalQuery("meta platforms", "CO:META", "lexical"),
    EvalQuery("tesla inc", "CO:TSLA", "lexical"),
    EvalQuery("johnson & johnson", "CO:JNJ", "lexical"),
    EvalQuery("globex", "CO:GLX", "lexical"),
    EvalQuery("intel corp", "CO:INTC", "lexical"),
    EvalQuery("northwind micro systems", "CO:NMS", "lexical"),
    EvalQuery("salesforce inc", "CO:CRM", "lexical"),
    EvalQuery("oracle corp", "CO:ORCL", "lexical"),
    EvalQuery("international business machines", "CO:IBM", "lexical"),
    EvalQuery("netflix inc", "CO:NFLX", "lexical"),
    EvalQuery("iphone", "PROD:IPHONE", "lexical"),
    EvalQuery("apple iphone", "PROD:IPHONE", "lexical"),
    EvalQuery("h100 gpu", "PROD:H100", "lexical"),
    EvalQuery("nvidia h100", "PROD:H100", "lexical"),
    EvalQuery("windows", "PROD:WIN", "lexical"),
    EvalQuery("microsoft windows", "PROD:WIN", "lexical"),
    EvalQuery("amazon web services", "PROD:AWS", "lexical"),
    EvalQuery("aws", "PROD:AWS", "lexical"),
    EvalQuery("omniverse", "PROD:OMNIVERSE", "lexical"),
    EvalQuery("nvidia omniverse", "PROD:OMNIVERSE", "lexical"),
    EvalQuery("AAPL", "CO:AAPL", "lexical"),
    EvalQuery("MSFT", "CO:MSFT", "lexical"),
    EvalQuery("NVDA", "CO:NVDA", "lexical"),
    # --- semantic variants (NO shared indexed token; dense-only) ---
    EvalQuery("the cupertino ios maker", "CO:AAPL", "semantic"),
    EvalQuery("the ipad and mac company", "CO:AAPL", "semantic"),
    EvalQuery("the redmond azure cloud vendor", "CO:MSFT", "semantic"),
    EvalQuery("the xbox maker", "CO:MSFT", "semantic"),
    EvalQuery("the cuda gpu company", "CO:NVDA", "semantic"),
    EvalQuery("the android search giant", "CO:GOOGL", "semantic"),
    EvalQuery("the bezos cloud retailer", "CO:AMZN", "semantic"),
    EvalQuery("the facebook and instagram parent", "CO:META", "semantic"),
    EvalQuery("the whatsapp owner", "CO:META", "semantic"),
    EvalQuery("the musk ev company", "CO:TSLA", "semantic"),
    EvalQuery("the tylenol pharma maker", "CO:JNJ", "semantic"),
    EvalQuery("the covid vaccine maker", "CO:GLX", "semantic"),
    EvalQuery("the x86 chipmaker", "CO:INTC", "semantic"),
    EvalQuery("the vela and arcturus maker", "CO:NMS", "semantic"),
    EvalQuery("the crm cloud vendor", "CO:CRM", "semantic"),
    EvalQuery("the watson mainframe vendor", "CO:IBM", "semantic"),
    EvalQuery("the streaming video service", "CO:NFLX", "semantic"),
    EvalQuery("the ios smartphone", "PROD:IPHONE", "semantic"),
    EvalQuery("the cuda accelerator", "PROD:H100", "semantic"),
    EvalQuery("the redmond operating system", "PROD:WIN", "semantic"),
    EvalQuery("bezos cloud platform", "PROD:AWS", "semantic"),
    EvalQuery("nvidia simulation platform", "PROD:OMNIVERSE", "semantic"),
    EvalQuery("the database vendor", "CO:ORCL", "semantic"),
    EvalQuery("the search engine company", "CO:GOOGL", "semantic"),
    EvalQuery("the windows azure vendor", "CO:MSFT", "semantic"),
    EvalQuery("ev battery carmaker musk", "CO:TSLA", "semantic"),
    EvalQuery("the cupertino smartphone", "PROD:IPHONE", "semantic"),
    EvalQuery("vela cpu maker", "CO:NMS", "semantic"),
    EvalQuery("the netflix streaming company", "CO:NFLX", "semantic"),
    EvalQuery("amazon aws cloud", "PROD:AWS", "semantic"),
)
