# DSA v2.10 Phase 1 scope

The repository implements the compact binary V3.3 evidence wire foundation, integrated model-generation path, legacy decoding compatibility, canonical artifact hashing, and authorized keyed-selection replay. The bounded verifier and canonical work-envelope integration are implemented. Signed tension-map governance and the software retention lifecycle are implemented. Complete end-to-end retention assurance with independent validation remains not yet implemented; see `v2.10_conformance_matrix.md` for the authoritative per-requirement status.

V3.1 and V3.2 artifacts remain legacy artifacts and are decoded by their version-specific binary decoders. They are not silently upgraded or reinterpreted as V3.3. DSA-P claims require external device-bound evidence and independent authorized retention receipts.

## Local V3.3 streaming verification

`verify_evidence_artifact` dispatches V3.3 to a streaming parser. It retains a
bounded chunk and a logarithmic Merkle frontier, validates sparse spans without
constructing token/span overlays, and replays keyed selection using at most four
additional token passes. The local limits are 1 GiB per artifact (also subject to
the profile's absolute safety rail), 1,024 tokens per chunk, and a configurable
metadata cap. The wire format already limits embedded metadata to 65,535 bytes;
the adjacent `meta.json` file is capped at 1 MiB. Chunk payload lengths are
checked against the declared token count and maximum candidate width before read.

Work certificates report parser reads, direct SHA-256 input bytes, completed
record/candidate decodes, checked chunks and spans, and full materializations.
Replay work is included. SHA-256 input accounting excludes HMAC internals,
calibration, and adjacent run metadata. `allocations` counts explicit artifact read-buffer events, including the dispatch
read; it does not measure Python allocator calls. `maximum_live_bytes` is a
conservative bound on retained wire buffers and the logarithmic Merkle frontier,
not decoded object memory. Actual allocation counts remain unmeasured; traced
peak bytes remain a Python runtime observation. Failed checks preserve
completed operation counters with `work_completed=false`; these are lower bounds
on interrupted work, not a certificate of successful verification. Signatures
cover this completion flag and the declared work bounds.

Completed checks exceeding timing or observed-memory SLOs produce warnings.
Actual memory/timeout interruption produces `INCONCLUSIVE_INFRA`, never
`LOCAL_PASS`; deterministic parser limits fail with code 523. The default retry
policy permits one retry. Calibration reports a dimensionless ratio against a
fixed local candidate-decoding/hash fixture, not normalized runtime seconds.
Legacy V3.1/V3.2 checks retain materialized compatibility behavior and explicitly
report that distinction. Semantic audit and independent retention attestation
remain outside the local verifier's success claim.

The verifier emits the canonical version-2 `VerifierWorkCertificate` from
`dualstream.work_certificate`, with the profile suffix `:streaming-v2`. Version 2
adds signed completion status and parser bounds; version-1 canonical signing
bytes remain supported without reinterpretation. `VerifierRuntimeDiagnostics`
contains host measurements separately. The work envelope is enforced even when
profile byte-budget checks are disabled. A golden-certificate CI job is configured
for Linux, Windows, and macOS; completed runner results must be checked before
claiming cross-host conformance. Neither certificate version authenticates a
semantic audit result.
