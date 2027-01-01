# 0006 Rust and JSON Schema agreement

> **Written for the Rust Engine.** Where it names Rust crates, Cargo or MLX, read it as history. [ADR 0038](0038-native-swift-engine.md) describes the Swift Engine.

Requirements API-002/004/006/008, MCP-005, REL-003.

Use typed Serde values in `resut-contracts` and emit standalone JSON Schema
Draft 2020-12 documents from those definitions with Schemars. Pin the draft,
keep local references inside each document and embed the interface revision
in the schema ID. Rust and schema type constraints share scalar bounds,
character patterns and transition tables. The ordinary Rust library uses
Serde, serde_json and regex. Schema generation is optional and the
independent JSON Schema validator is a development dependency, with network
and filesystem reference resolution disabled.

Use one production Cargo member, `crates/contracts`, with Rust edition
2024, resolver 3, a committed lockfile and Rust stable with rustfmt and
Clippy declared in `rust-toolchain.toml`. Cargo defaults to ignored
`build/target`. This skeleton builds from the Engine checkout alone.

Tests regenerate the documents and compare exact bytes with the published
files. Every fixture is checked independently by the published schema
validator and typed JSON deserialization. Successful Rust serialization is
checked against the published schema. State pair expectations are explicit
test matrices that exercise both schema and Rust, including self-transitions.
Document edits have one regeneration path in the schema guide.

Objects are closed except keyed optimization switches. Optional nullable
fields can be absent or null and are omitted where serializers implement
that convention. Schema integers are mathematical integers in the safe
interoperable range. Represent the complete unsigned 64-bit seed as 16
lowercase hex digits. Limit strings in Unicode scalar values and payloads
in bytes. JSON exchange requires the object representation shown in the
schemas and unique member names. Validate wire JSON against the schema or
enforce the equivalent object and token constraints at the transport
boundary. Generic Serde deserialization can accept positional struct
representations, and a validator operating on parsed JSON cannot detect
duplicate members.

Shape checks cannot authorize files, read timestamps from a trusted source,
apply model-specific settings, verify artifact bytes, or enforce invariants
across a job stream. Later runtime validation must enforce those rules
against the corresponding records, capabilities and filesystem. A structurally
accepted fixture denotes conformance of its JSON document.
