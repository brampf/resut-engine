# G10 publication audit

Scope covers the source candidate and the full history reachable from local
and remote-tracking refs. The private remote's advertised branch tips were
compared with the local inventory. The release decision remains with the
user.

## Method and findings

Enumerated all refs and commits and checked every commit tree for path
aliases. Streamed each reachable blob, commit and tag through a pattern
scan for keys, credentials, email, local paths, account and host details,
device identifiers, tool configuration, model container signatures and
Git LFS pointers. Checked file extensions, archive members and object sizes.
Parsed commit trailers separately from author and committer fields. Reviewed
provenance records and examined tracked names for vendored trees, model
assets and unlicensed copies.

| Class | Findings |
| --- | --- |
| Credential patterns | Two historical private PEMs are intentionally public, untrusted Ed25519 test fixtures, one primary and one alternate. No live credential pattern found. The source candidate removes the two fixtures. |
| Email and commit metadata | 95 commits have agent co-author trailers with one non-author service address. Author and committer identity matches the configured author. Publishing exposes the trailers and author metadata. |
| Absolute paths and machine details | One synthetic macOS home path in a generation request fixture. No private device identifier or hostname pattern found. |
| Agent material | The tracked project instruction file and reviewer bridge describe agent roles and guidance. Candidate and historical branches expose this process documentation. No machine-specific agent settings file was identified. |
| Model files and large blobs | Four binary fixtures are seeded reference noise. Two historical versions of a Klein numerical manifest exceed 1 MB, with the largest at 1,422,431 bytes. Two distinct historical fixture archive blobs account for three identical synthetic offers and an intentionally corrupted copy. No model weight signature or Git LFS pointer was found. |
| Third-party content | The checked-in upstream license copies have identified provenance. Reviewed handoffs and notices for unexpected source copies. The scan found no unexplained vendor tree and cannot establish the provenance of arbitrary copied expression. |
| Remote visibility | The private remote advertised 17 branches before the G10 push and zero tags. Visibility would cover the published default branch, milestone, planning, research handoff and review branches and their reachable commits. Local-only refs would need to be pushed to become remote branches. |

The source candidate scan covered 237 tracked files, 36 refs, 221 commits,
962 unique blobs and 930 trees, with 301 distinct historical paths. The review excludes
reflogs, unreachable objects, private remote-only service refs, account
configuration, caches, ignored artifacts and external research. A pattern
scan cannot establish that every secret or transformed model file is
absent. See the [source-only rights questions](G10-legal-provenance.md).
