"""Golden vectors for compact evidence wire formats (Phase S2 precondition).

Byte-exact fixtures for wire versions 0x0301 / 0x0302 / 0x0303 so the
planned compact_evidence.py split can be proven behavior-preserving:
any refactor that changes one output byte fails here.

Cases are generated deterministically in-test (no binary fixtures in repo);
expected SHA-256 / length / decoded fields are pinned below.

Hashes below were generated 2026-12-17 from pre-split main (a8afa07) and
verified identical across two clean runs.

WARNING: never regenerate these hashes to make a refactor pass. A hash
change means the wire format changed; that needs its own PR, a wire-version
bump or explicit compatibility argument, and review against
docs/v2.10_conformance_matrix.md — not a quiet re-pin.
"""
import hashlib

import pytest

from dualstream.compact_evidence import (
    VERSION_V31,
    VERSION_V32,
    VERSION_V33,
    SignalSpanEventV3,
    decode_compact_sequence,
    encode_compact_sequence,
    reconstruct_token_evidence,
)


def _rows(n=4):
    return [
        {"token_index": i, "chosen_id": 100 + i,
         "topk_ids": [100 + i, 200 + i, 300 + i],
         "topk_scores": [0.6, 0.3, 0.1]}
        for i in range(n)
    ]


def _rows_fallback():
    # Chosen token outside base top-K: exercises fallback chosen-id (V3.2+)
    # and adaptive-K widening.
    return [
        {"token_index": 0, "chosen_id": 999,
         "topk_ids": [10, 20, 30, 40, 50, 60, 70, 80, 90, 999],
         "topk_scores": [0.30, 0.20, 0.15, 0.10, 0.08, 0.06, 0.05, 0.03, 0.02, 0.01]},
        {"token_index": 1, "chosen_id": 11,
         "topk_ids": [11, 21, 31], "topk_scores": [0.7, 0.2, 0.1]},
    ]


def _rows_wide(n=8):
    # 10 candidates per token: keyed stochastic widening may require them.
    return [
        {"token_index": i, "chosen_id": 100 + i,
         "topk_ids": [100 + i + j * 100 for j in range(10)],
         "topk_scores": [0.40, 0.20, 0.12, 0.08, 0.06,
                         0.05, 0.04, 0.03, 0.01, 0.01]}
        for i in range(n)
    ]


def _legacy_v31_blob():
    # V3.1 is decode-only; construct byte-exactly as the legacy encoder did.
    # (Mirrors tests/test_compact_evidence.py::_legacy_v31_blob; keep both —
    # this copy pins bytes, that one pins decode behavior.)
    import binascii
    import json

    from dualstream import compact_evidence as ce

    profile = b"DSA-CI-Lite"
    meta = json.dumps(
        {"profile_id": "DSA-CI-Lite", "verifier_budget_id": "h3e-ci-lite"},
        sort_keys=True, separators=(",", ":"),
    ).encode()
    body = bytearray()
    for offset, r in enumerate(_rows(2)):
        body += ce._TOKEN.pack(r["chosen_id"], offset, 3)
        for tid, score in zip(r["topk_ids"], r["topk_scores"]):
            body += ce._TOPK.pack(tid, ce.quantize_score(score))
    crc = binascii.crc32(body) & 0xFFFFFFFF
    chunk = ce._CHUNK.pack(0, 0, 2, len(body), crc) + body
    header = ce._HEADER_V31.pack(
        ce.MAGIC, ce.VERSION_V31, len(profile), len(meta), 0, 2, 256, 3, 5, 1, 0
    )
    return header + profile + meta + chunk


CASES = {
    "v31_legacy_decode": lambda: _legacy_v31_blob(),
    "v32_basic": lambda: encode_compact_sequence(_rows(), wire_version=VERSION_V32),
    "v32_spans": lambda: encode_compact_sequence(
        _rows(), wire_version=VERSION_V32,
        spans=[SignalSpanEventV3(1, 3, 7, 0.5)],
    ),
    "v32_fallback_adaptive": lambda: encode_compact_sequence(
        _rows_fallback(), wire_version=VERSION_V32, adaptive_k=True,
    ),
    "v33_basic": lambda: encode_compact_sequence(_rows(), wire_version=VERSION_V33),
    "v33_spans": lambda: encode_compact_sequence(
        _rows(), wire_version=VERSION_V33,
        spans=[SignalSpanEventV3(1, 3, 7, 0.5)],
    ),
    "v33_fallback_adaptive": lambda: encode_compact_sequence(
        _rows_fallback(), wire_version=VERSION_V33, adaptive_k=True,
    ),
    "v33_keyed": lambda: encode_compact_sequence(
        _rows_wide(), wire_version=VERSION_V33,
        audit_key=b"\x01" * 32, audit_key_id=1,
        stochastic_rate_ppm=250000, benchmark_id="golden-vector",
    ),
}

# name -> (byte_length, sha256_hex, wire_version, chosen_ids)
# Pinned from pre-split main a8afa07; see module docstring warning.
EXPECTED = {
    "v31_legacy_decode": (172, "1deb97c7a079b49c75af853c50ec070c1d34e33fb4b9ee504803afe975710786", VERSION_V31, [100, 101]),
    "v32_basic": (701, "96ed22990fe7d525393145002d524277ca373cd8b8e11b39e48f5e46f741652e", VERSION_V32, [100, 101, 102, 103]),
    "v32_fallback_adaptive": (694, "648274a5d22d664d1a7f5bc27284fa4cf6a0ede0c2d9b3007d32c90b49a724b3", VERSION_V32, [999, 11]),
    "v32_spans": (712, "e71269909a4ea8995a096fa247d956b32616f40e1377c4e8dc7a4d236b4c5f2f", VERSION_V32, [100, 101, 102, 103]),
    "v33_basic": (1088, "f89f6eacc7b9a9f6f480eac021a38ec10d56b2891355597517d6f3cc7820d10b", VERSION_V33, [100, 101, 102, 103]),
    "v33_fallback_adaptive": (1085, "8ec908bf9a27152a4252715c5e223067776b6fc535f980bae9ec05331682f71b", VERSION_V33, [999, 11]),
    "v33_keyed": (1247, "3bc4a2619707d7cd74a259293d8039609cfe9bd134d4976541793af3b0793684", VERSION_V33, [100, 101, 102, 103, 104, 105, 106, 107]),
    "v33_spans": (1104, "ef6756ae63a3b1b4fba85f363ad275b3c3cd410ed8f24ae7ea8db2b09cb5ab69", VERSION_V33, [100, 101, 102, 103]),
}


def build_case(name):
    return CASES[name]()


def test_every_case_is_pinned():
    assert sorted(CASES) == sorted(EXPECTED)


@pytest.mark.parametrize("name", sorted(CASES))
def test_golden_vector_bytes(name):
    length, sha, wire, chosen = EXPECTED[name]
    blob = build_case(name)
    assert len(blob) == length
    assert hashlib.sha256(blob).hexdigest() == sha
    decoded = decode_compact_sequence(blob)
    assert decoded["header"].schema_version == wire
    assert [r["chosen_id"] for r in reconstruct_token_evidence(decoded)] == chosen
