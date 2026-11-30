# Technical reports and supporting evidence

Publication edition: `v0.13.3-research-preview`  
Evidence cutoff: November 30, 2026  
Research source: `3d7a6c3cc32386d5af8de3f423e1e00d2b2e5151`

## Documents

| Document | Purpose | Files |
| --- | --- | --- |
| Comprehensive technical report | The problem, methods, implementation, experiments, numerical results, limits, reproducibility, and development roadmap | [Markdown](Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.md), [PDF](Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.pdf), [DOCX](Reliability_First_AI_Systems_Comprehensive_Technical_Report_EN.docx) |
| Resume brief | Seventeen contribution bullets with Keywords, 58 applied-skill entries in nine categories, a concise skills summary, and source references | [Markdown](Reliability_First_AI_Systems_Resume_Brief_EN.md), [PDF](Reliability_First_AI_Systems_Resume_Brief_EN.pdf), [DOCX](Reliability_First_AI_Systems_Resume_Brief_EN.docx) |

The comprehensive report has 71 pages, 28 tables, and ten figures. The resume brief has nine pages. Its original-research comparisons and subsequent implementation results retain their own methods, baselines, datasets, and sample counts.

## Supporting evidence

`evidence/` contains exact-byte copies of the historical v5, v10, and v11 result summaries and the retained ABC Bbox manuscript. These files support the report citations and resume comparisons. The manuscript filename records the archive date, August 6, 2026. Published papers are cited through their DOI records.

The research code, frozen evaluation protocols, original raw-result identities, and external pilot records remain available in the repository and its research releases. The report records the distinction between reaggregating stored outcomes, rerunning experiments, and independently reproducing a result.

## Verification and source package

From the repository root, verify the exact publication files and their references:

```bash
python tools/verify_publication.py
```

`REPORT_MANIFEST.json` records every file in this edition, its byte count, and its SHA-256 digest. The check validates the packaged figure references, document archives, and versioned source destinations.

The [report source package](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/download/v0.13.3-research-preview/Reliability_First_AI_Systems_Reports_v0.13.3.zip) also includes editable document sources, vector figures, figure-building inputs, document-generation scripts, and checksums. See the [release](https://github.com/ReviveCoding/reliability-first-ai-systems/releases/tag/v0.13.3-research-preview) for individual document downloads and repository restoration assets.

## Access and attribution

This edition is distributed in the private project repository. The author manuscript and historical research records retain their original authorship and access restrictions. Third-party papers, software, and datasets retain their original terms.
