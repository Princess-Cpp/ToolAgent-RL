# arXiv submission metadata

## Title

Schema Audits and Data Baselines: No Stable RL Gain from Verifier-Based
Post-Training of Tool-Calling LLMs

## Authors

- Xueyan Hu — Fudan University, Shanghai, China

## Author block for LaTeX

```latex
\title{Schema Audits and Data Baselines: No Stable RL Gain from
Verifier-Based Post-Training of Tool-Calling LLMs}
\author{Xueyan Hu\\Fudan University, Shanghai, China}
\date{Technical Report, January 2027}
```

## Abstract

Use [`ABSTRACT.txt`](ABSTRACT.txt) verbatim. It is 1,427 characters and 218
words, under the usual arXiv abstract limit.

## Comments field

```text
8 pages, 8 tables, 2 appendices. Technical report; not peer reviewed.
Code: https://github.com/Princess-Cpp/ToolAgent-RL
```

## Keywords

tool calling; verifier-based RL; GRPO; DPO; data quality; schema auditing;
reproducibility; no stable RL gain

## Categories

- **Primary:** `cs.CL` — Computation and Language
- **Cross-list:** `cs.LG` — Machine Learning; `cs.AI` — Artificial
  Intelligence

Rationale: the paper is about tool-calling language models, evaluation, and a
data-schema audit, so `cs.CL` is the primary home. The post-training method
comparison and LLM-agent angle justify `cs.LG` and `cs.AI` cross-lists.

## License

Recommended: **CC BY 4.0**. The xLAM source data is CC-BY-4.0; choose a paper
license you are comfortable with. If you prefer, use arXiv's default license
instead.

## Submission settings

- Submission type: **Preprint**
- Journal reference: leave blank
- DOI: leave blank
- Comments: as above
- Author email/contact: use your arXiv account email; decide whether to display
  it in the PDF. It is not printed in the current PDF.
- Endorsement: check whether your arXiv account can submit to `cs.CL` without
  endorsement. New accounts may need an endorsement from an established
  author.

## Files to upload

1. `PUBLIC_TECHNICAL_REPORT.pdf` — the public, path-sanitized PDF.
2. `PUBLIC_TECHNICAL_REPORT.md` — source copy for review.
3. `ABSTRACT.txt` — plain-text abstract for copy/paste.

This is a PDF-first submission. If arXiv requires a LaTeX source rather than a
PDF, generate a LaTeX version from `PUBLIC_TECHNICAL_REPORT.md` and compile it
before submission; do not submit the HTML as the primary file.

## What was removed from the public version

The public version does not contain:

- absolute local paths (`C:\...`, `D:\...`, `/root/...`);
- private shared-storage paths;
- internal artifact filenames for checkpoints, adapters, or evaluation
  directories;
- the author's local email address.

It still states that full processed data, weights, adapters, logs, and
evaluation outputs are retained privately and are available to the author for
review. The code link is public.
