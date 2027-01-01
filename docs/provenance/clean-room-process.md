# Clean-room process

This workflow implements GOV-001 and GOV-002. The license inventory tracks
GOV-003 and GOV-006. The decision owner approves the workflow at G0 and
records the decision in [PLAN.md](../../PLAN.md).

## Roles and permitted inputs

| Role | Permitted inputs and responsibilities |
| --- | --- |
| Researcher / specifier | Engine requirements, published papers and interface docs, model cards, configs, license files and independent black-box runs. Read relevant target source only where the assignment and applicable terms permit it, with a recorded revision and scope. Produce functional specs and reference fixtures. |
| Implementer / tester | Engine requirements and repository, approved public interface docs and general-purpose library APIs, independently reviewed research handoffs, and authorized model assets for runtime validation. Create original code and tests. Target implementations, their source-derived notes and their tests are outside the input boundary. |
| Milestone reviewer | Claude reviews the concrete milestone candidate and its acceptance evidence. For a research handoff, review sanitized files and provenance for source expression or unexplained material. If review requires opening restricted evidence, use a separate research-side review context with only a disposition and sanitized findings returned. |
| Decision owner | Reviews the workflow, findings and open rights questions. Records G0 approval and any release decisions separately. Prior exposure relevant to shared work goes in the session register. |

Public documentation for target implementations is a research input when it
contains implementation expression. Public availability alone does not clear
it for implementation. Model assets acquired for runtime verification use the
user's normal Hugging Face cache, by explicit acquisition at the authorized gate.

## Workspaces and context

- The Engine repository holds project records, approved handoffs and original
  implementation. The local research workspace is
  `../research`, a sibling of the Engine repository outside
  Git working trees. Treat it as research-only. Keep raw research notes,
  third-party checkouts, source screenshots, oracle exploration and
  source-bearing logs there. Keep raw reference tensors in the authorized
  ignored evidence location with a provenance note as applicable to G3.
  Keep credentials and weights out of Git.
- Start a fresh context for each assigned role. Attach only the paths and
  artifacts that role may read. Launch implementation sessions with the Engine
  workspace alone, and omit research chats, transcripts, search history,
  temporary outputs and editor context. When the host can enforce path
  isolation, grant no implementation access to the corpus. If the host still
  permits incidental reads, record the effective boundary and any access in the
  session register. A readable sibling directory is not evidence of isolation.
- Record the session identity, role, dates, candidate/base, actual inputs,
  scope, upstream revisions, handoffs and exposures in [sessions.md](sessions.md), in one short entry per milestone.
  Record an empty field explicitly when it applies. Update the record when
  work or scope changes. Keep raw receipts and detailed incident evidence in
  the research workspace. Repository entries can cite evidence locations by
  name and revision. A citation does not grant source access.
- Only sanitized specs, independently generated permitted fixtures, manifests
  and provenance summaries may cross from research into the implementation
  context. License metadata and canonical license links may enter the inventory.
  Keep expressive code, translated code, line-by-line pseudocode, copied
  comments or tests, screenshots and unreviewed raw artifacts in research.
  Neither session may depend on or consult Resut clients for Engine requirements.

## Handoff and verification

1. The researcher prepares a candidate on the gate branch. Put functional and
   mathematical specs in `docs/specs/` and small permitted fixtures in
   `tests/fixtures/`. A spec states scope, requirements, observed inputs and
   outputs, formulas or behavioral contracts, units and limitations. A fixture
   manifest states origin, exact independent reference revision, generation
   parameters, dtype and shape where relevant, and the regeneration command
   and its research-side access requirements. Describe tolerances as proposed
   until approved. Include rights and limitations on any shared artifacts.
2. Record repository-relative paths and SHA-256 for each delivered file, using
   file bytes (with no newline conversion). Include the exact baseline and
   candidate commit when available. Put the manifest or file list in the
   session register outside the files it hashes. The manifest itself may be
   pinned by the candidate commit. For example, from the Engine root, use
   `shasum -a 256 docs/specs/<spec>.md tests/fixtures/<fixture>`.
3. Claude checks provenance, rights and sanitization and records the reviewed
   candidate and disposition. Submit changed bytes for renewed review. The
   decision owner records decisions reserved to them. Keep a research candidate out of implementation inputs until review
   and the applicable decision are recorded.
4. The implementer checks the approved paths and hashes against the received
   bytes and records the handoff and any discrepancies. Use only exact reviewed
   inputs. Discrepancies go back to the researcher.

## Exposure and unresolved provenance

Stop affected work when a restricted input enters an implementation context,
a handoff includes source expression, or provenance cannot be explained. Record
date, session, affected source/revision, access pathway, scope, potentially
affected files or commits and containment actions. Use sanitized descriptions
in the repository. Preserve evidence in research and notify the reviewer and
decision owner.

Quarantine affected inputs and outputs from further handoff or distribution.
The reviewer and decision owner determine whether to replace a handoff, discard
and independently recreate affected work in a fresh context, or seek legal
review. Retain the incident and disposition. Flag unresolved or compromised
work as such. Starting a new session does not erase prior exposure. These
records cover observable inputs and actions. Prior training exposure cannot be
certified, and process approval provides no legal clearance.
