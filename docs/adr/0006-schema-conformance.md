# 0006 Schemas and code must agree

Requirements API-002/004/006/008, MCP-005, REL-003.

The JSON Schemas in [`schemas/`](../../schemas/README.md) are the contract. The Swift types in
`ResutContracts` follow them, and every build contains a copy of the schemas.
The contract tests check each fixture against both the schema and the Swift types. They fail if a schema
has no matching type.

- Objects are closed. Optional fields may be absent or null.
- A 64-bit seed is 16 lowercase hex digits, because JSON numbers cannot hold it safely.
- Text limits count Unicode scalars, size limits count bytes.
- Duplicate member names are refused.

A schema only checks the shape of a document. File permissions, model limits, checksums and the order
of events are checked where they are used.
