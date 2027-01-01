# arXiv submission staging

This directory contains the arXiv-facing outer format for the technical report.
It is a **technical report / preprint**, not a peer-reviewed paper.

## Files

| file | purpose |
|---|---|
| `ABSTRACT.txt` | plain-text abstract, 1,398 chars / 215 words |
| `METADATA.md` | title, comments, keywords, categories, license, submission notes |
| `AUTHOR_INFO.md` | author block and LaTeX author snippet |
| `PUBLIC_TECHNICAL_REPORT.pdf` | path-sanitized public PDF (8 pages) |
| `PUBLIC_TECHNICAL_REPORT.md` | the public Markdown source |
| `PUBLIC_TECHNICAL_REPORT.zh-CN.pdf` | Chinese reading copy (7 pages) |
| `PUBLIC_TECHNICAL_REPORT.zh-CN.md` | Chinese Markdown source |

The Chinese version is a reading copy only; the arXiv submission uses the
English PDF.

## Submit

1. Sign in to arXiv and check whether your account needs an endorsement for
   `cs.CL`.
2. Start a new **Preprint** submission.
3. Use:
   - Primary: `cs.CL`
   - Cross-list: `cs.LG`, `cs.AI`
   - License: CC BY 4.0 (or arXiv default; choose deliberately)
4. Paste `ABSTRACT.txt` into the abstract field.
5. Paste the comments field from `METADATA.md`:
   `8 pages, 8 tables, 2 appendices. Technical report; not peer reviewed. Code: https://github.com/Princess-Cpp/ToolAgent-RL`
6. Upload `PUBLIC_TECHNICAL_REPORT.pdf` as the manuscript. This is a PDF-first
   submission; if arXiv requires a LaTeX source, generate and compile a LaTeX
   version first.
7. Check the public version for local paths and private artifact names before
   submission. The public version intentionally omits them.

## Important positioning

Do **not** describe the submission as:

- "RL improves tool calling";
- "accepted at ..." / "published";
- "state of the art";
- "full reproduction of OpenCSR" (that is a separate project).

Use: **technical report / preprint; schema audit; no stable RL gain;
verifier-based post-training; data baseline**.

## Privacy check

The public-version files must not contain:

- `C:\` or `D:\` local paths;
- `/root/` or shared-storage paths;
- checkpoint/adapter/evaluation filenames under private `outputs/`;
- the author's email address.

The report may say that full data, weights, adapters, and logs are retained
privately and available from the author for review.
