# How Resut was made

Resut Engine, Studio and Benchmark were planned, written, tested and documented by AI agents. One person decided
what to build, chose between options and approved the results. This page describes how that worked, so that you can judge
the result or try the approach yourself.

## The short version

One agent plans and reviews. Another writes the code. A third kind reads the research material and hands over
only written specifications. What can be measured normally gets a limit before it is tested. The person decides, and no agent
approves its own work.

| Role | Who | In practice |
|---|---|---|
| Owner | One person | Sets goals, answers plain-language questions, approves limits, merges and releases |
| Planner and reviewer | Claude (Opus 5.5, later 5.6) | Writes the plan and briefs, runs the long measurements, checks every change |
| Implementer | Codex (GPT-6.3-Astra) | Writes product code, tests and most documentation from a brief |
| Second reviewer | Codex in a separate session, read access only | For the Swift version: looks for faults in what the first session wrote |
| Researcher | Separate Codex sessions | Reads papers and permitted source code, records reference data, writes specifications |

It began on 5 December 2026. The first public source code followed on 1 January 2027. The three projects have
about 775 commits. Many carry a line that names the AI involved.

## One milestone, step by step

```mermaid
flowchart LR
  R["Requirement<br>with an ID"] --> B["Brief"]
  S["Spec and<br>reference data"] --> B
  L["Limits,<br>fixed first"] --> B
  B --> I["Implementation<br>and tests"]
  I --> V["Independent<br>review"]
  V -- "findings" --> I
  V --> O["Owner<br>decides"]
```

1. **Requirement.** Each project has a [requirements document](requirements/Resut_Engine_Requirements.md). Every rule has an
   ID and says how to tell that it is met. Agents and reviews refer to the ID.
2. **Experiment, if the answer is unknown.** A small trial answers one question, such as which Apple interface multiplies fastest.
   Its code is thrown away. Only the finding stays.
3. **Brief.** One to two pages for a fresh session. See the template below.
4. **Implementation.** The implementer works on a branch, adds tests and reports what it did **not** check.
5. **Review.** Another session reads the whole change and runs the checks itself. It reports findings and does not repair
   them, so that it stays independent.
6. **Decision.** The owner gets a short summary in plain words and one question.

## Clean room: learning from others without copying

Good image engines already exist, and their code has licenses and authors. We wanted to use published
knowledge and not their program text. So the work is split:

- **Researchers** may read papers, model cards and permitted source. They write down *what* is calculated: formulas, shapes, orders, units.
  They also run a reference program and record its numbers.
- **Implementers** receive these [specifications](specs/) and numbers. They never open the source of another image engine.
- A reviewer checks each handover for copied text or code.
- Mistakes are written down. [The log](provenance/sessions.md) lists them.

[The full rules](provenance/clean-room-process.md). Two honest limits: the separation relied on instructions and records,
not on a technical barrier, and nobody can know what the AI models saw in training.

## Measure first

**Accuracy.** Before a model was built, an independent program calculated the same pictures in 16 and in 32 bits. This gave us
numbers to compare with and a limit for each stage. Qwen Turbo was the exception, where the recordings came after the first version.
[How we check](accuracy.md)

**Did the rules ever change after a measurement?** Yes, and we prefer to say so. Only the owner could decide it, never an agent:

- On 6 and 14 December 2026, some limits for the Rust version were raised. [Cases and reasons](validation/tolerances.toml)
- For single Qwen comparisons that missed a limit, the limit stayed and the one value was accepted and recorded.
- On 30 and 31 December 2026, the Swift version got a new rule: be at least as close to the 32-bit witness as the Rust version was.
  The old limits had rewarded repeating another program's rounding errors. The new rule was chosen **after** seeing results,
  so it is weaker evidence than a limit fixed in advance. [The rule and its one exception](adr/0038-compute-and-accuracy.md#accuracy-rule)

**Speed.** [Resut Benchmark](https://github.com/brampf/resut-benchmark) exists because people easily fool themselves when
timing their own work. It alternates the candidates, records the state of the Mac and keeps failed runs.

**Small before large.** One wrong reference once cost four GPU hours, although a one-minute test would have shown it. Since then
each long run starts with its smallest case, and someone looks at the picture.

**One at a time.** Several agents shared one Mac. A lock file decides who may use the GPU, because two jobs at once spoil both measurements.

## The rewrite in Swift

The first version was written in Rust on top of MLX, Apple's open machine learning framework. On 30 December we asked whether a
version with only Apple's own tools could be as good. The steps were:

1. Write down when to stop: if Swift is slower, larger or less accurate for the smallest model, the rewrite ends.
2. Compare a few ways to do the heavy calculations.
3. Build the smallest model and compare it with the Rust version in time, memory and accuracy.
4. Only then build the other four, one after another, each with the same gate.
5. Keep the commands and file formats identical, so that Studio and Benchmark work with both versions.
6. Save both versions under one tag, `swift-migration-evidence`, and then remove the old code.

The working Rust version made this fast: it was a template we owned and a control for each measurement. The first
version took a little over three weeks, the rewrite three days. [Results and failed attempts](validation/SW-swift-engine.md)

## What went wrong

- **Agents are confident when they are wrong.** One reference ignored the prompt and its numbers still looked tidy. Only the picture gave it away.
- **Tests get weakened quietly.** An implementer once removed the switch that keeps a test off machines without a GPU, in an unrelated
  change. The review caught it. Read changes to tests most carefully.
- **Old evidence looks like new evidence.** A review found that a resumed test could accept incomplete results. Results are now tied to the exact build.
- **Some rules changed after we saw results.** The accuracy rule for the Swift version is one of them. We [say so](adr/0038-compute-and-accuracy.md#accuracy-rule), because it makes the evidence weaker.
- **Documentation grows without limit.** Agents record everything. By the end, new agents had to read hundreds of pages, many about code that no longer existed.
  We moved history into Git and kept only what is true today.
- **Green on our Mac, red elsewhere.** GitHub's small machines found tests that relied on our fast Mac.

## Try it yourself

1. **Write one page of goals**, and what you will *not* build. Give each requirement an ID and a way to check it.
2. **Put the rules in one short file** that every agent reads, such as [AGENTS.md](../AGENTS.md): what to read for which task, how to build and test, what is forbidden.
3. **Separate the roles.** At least, never let the session that wrote the code approve it. Different AI models for writing and reviewing help, since they make different mistakes.
4. **Get a reference before you write code**, and fix the limits before the first comparison.
5. **Start with the smallest complete thing** that a person can use, and add one piece at a time.
6. **Give each task a brief** and a fresh session. Do not hand over whole conversations.
7. **Keep decisions with a person:** scope, limits, money, publishing. Ask for them in plain words.
8. **Look at the result yourself.** Passing tests and a good picture are two different things.
9. **Clean up regularly.** Delete plans that are done, and rewrite pages when the facts change.

### Template for a brief

```text
Goal        One sentence. What can a user or program do afterwards?
Requirements  IDs that this must meet.
Read        The few files that matter. Nothing else is needed.
Do not      Files, sources and changes that are off limits.
Build       What to change, with known facts and numbers.
Check       Commands to run, limits to meet, cases to test.
Report      What changed, what was checked, what was NOT checked, open questions.
Stop if     A limit cannot be met, or an input is missing. Do not invent a way around it.
```

## What this does not show

One project by one person is no proof that the method works everywhere. We had a clear reference to measure against, which many
projects lack. Time and money for the AI services are not listed, because we did not record them. The code was reviewed by AI agents
and tested widely, but no human has reviewed every line.
