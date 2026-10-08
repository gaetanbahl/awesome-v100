# Contributing to Awesome V100

Contributions are welcome: resources, working configurations, benchmarks, corrections, and negative results all help keep older hardware useful.

## Scope

Focus on NVIDIA Tesla V100 16/32 GB GPUs, PCIe and SXM, individually or in multi-GPU systems. Relevant workloads include language/vision-language inference, fine-tuning, embeddings, OCR, speech, image/video generation, and the supporting hardware/software stack.

Other GPUs can appear in comparisons, but label them clearly. P100, Titan V, T4, V100S, A100, and mining derivatives are not interchangeable test devices.

## Add a resource

1. Check for an existing entry and choose the most specific README category.
2. Prefer the original project, official documentation, model author, paper, or first-hand report.
3. Explain what the link provides and why it matters to V100 users.
4. Use an evidence label from the README. A general model card should be labeled **Model**, not “V100 tested.”
5. State material restrictions: software version, GPU count/VRAM, form factor, OS, dtype, model family, missing features, or archived status.
6. If making a compatibility or speed claim, link the relevant evidence and give its date/version.

Suggested entry format:

```markdown
- **Community — [Project name](https://example.org/project)** — What it does and why a V100 user would use it. State the important version or hardware restriction.
```

Place entries in a useful reading order: foundational documentation, general implementations, specialized recipes, then experimental or historical references. Avoid duplicating an entry across categories unless the second use serves a distinct purpose.

## Evidence standards

- Distinguish upstream support from a fork, a source build, an author's report, and your own reproduction.
- Preserve the exact release/commit, not just “latest.” Model revisions and container digests matter too.
- A process starting, a model fitting in VRAM, or fluent output alone does not establish correctness.
- Separate checkpoint storage format, compute dtype, attention backend, and KV-cache dtype.
- Do not infer V100 support from “CUDA,” “4-bit,” “FP16,” or a successful import alone.
- Do not extrapolate a 32 GB SXM2 result to a 16 GB PCIe card without testing.
- A failed run is useful evidence when the affected configuration and error are recorded. Do not turn a single failure into a timeless claim of impossibility.
- For moving documentation, identify when it was checked and which version it described.
- Disclose if you maintain or are affiliated with a linked project. Relevant self-submissions are welcome.

## Submit a benchmark or working recipe

Copy [benchmarks/TEMPLATE.md](benchmarks/TEMPLATE.md) into a new descriptive Markdown file, for example `benchmarks/2026-10-08-2x-v100-32gb-example.md`, and replace every placeholder.

Include reproducible commands and logs or raw output. Remove tokens, private prompts, personal data, and sensitive host details. Include a correctness/quality check as well as speed. Keep single-request latency, aggregate serving throughput, and batch benchmark results separate.

We welcome results on modest setups, including one 16 GB PCIe card. Do not feel obliged to report a record-setting configuration.

## Correct or retire an entry

Explain what changed and link the newer evidence. Preserve useful historical entries under a **Legacy** label when they explain a real compatibility boundary. Update both the resource description and any summary table affected by the change.

Broken links should be replaced with the canonical upstream location where possible. If no trustworthy replacement exists, explain the removal in the pull request.

## Contribution terms

By submitting original text to this collection, you agree to its [CC0-1.0 dedication](LICENSE). Keep descriptions in your own words. Linked projects, model weights, datasets, and copied third-party code retain their own licenses; do not upload model files or redistribute restricted material here.
