---
layout: research-notes
title: "Are AI and ML Research Paper Abstracts Getting More Numerical?"
date: 2026-12-18
kind: "Experiment Note"
summary: "In a sample of 117,152 arXiv abstracts, the share with at least three result-number matches rose sharply in 2025–2026."
tags: ["arXiv", "Scientific Writing"]
permalink: /notes/when-abstracts-get-more-numerical/
---

A number in the abstract of a research paper can make a claim more specific. But how often do abstracts of machine learning papers use several such numbers to report results, and has that changed over time?

In our sample of **117,152 arXiv abstracts**, fewer than 10% met the threshold of **at least three result-number matches** in most months before 2025. Across September, October, and November 2026, the monthly shares averaged **32.1%**.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-quantitative-results-trailing-3mo.png' | relative_url }}" alt="Monthly share of sampled arXiv abstracts containing at least three result numbers from 2016 to 2026. The trailing three-month average reaches 32.1% in November 2026.">
  <figcaption><small><strong>Figure 1.</strong> Dots show monthly shares. The blue line averages the current and preceding two months. The red dashed line extends a linear fit to the monthly shares from June 2016 through November 2022; it reaches 7.6% in November 2026. The fit and the vertical release markers are for context, not estimates of an effect.</small></figcaption>
</figure>

## How we measured it

From January 2016 through November 2026, we queried arXiv weekly for papers tagged cs.CV, cs.LG, or cs.CL. We sampled up to 300 records per week across three parts of that week's submission list, removed duplicates, and kept only papers whose **primary** category was one of those three. That left 117,152 abstracts for analysis.

For each month, we measured the share of abstracts with at least three matches to a rule designed to catch result numbers. It matches expressions such as “85.2% accuracy,” but excludes model versions such as “GPT-4.1” and setup counts such as “12 benchmarks.” The categories can overlap: “3.1 points” can match both the decimal and the points pattern. The threshold therefore counts rule matches, not distinct numbers or experiments. The trailing average gives each of the three monthly shares equal weight and does not pad the ends.

### Sampling coverage

The pool we were sampling from grew much faster than the sample. In those categories, arXiv recorded about **8,000 submissions in 2016** and **107,400 in January–November 2026**. That is more than thirteen times as many, even before December.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-submission-volume-2016-2026.png' | relative_url }}" alt="Annual arXiv submissions matching cs.CV, cs.LG, or cs.CL from 2016 through November 2026. Total matches rose from about 8,000 to 107,400, while the retained sample grew from 5,913 to 11,193.">
  <figcaption><small><strong>Figure 2.</strong> The full bar shows arXiv API matches, including cross-listed submissions. The gray segment shows the retained analysis sample, restricted to papers with a primary category in cs.CV, cs.LG, or cs.CL. The 2026 bar covers January through November only.</small></figcaption>
</figure>


## Does this show up in accepted papers?

The same direction shows up beyond the arXiv series. For this comparison, we applied a **separate sentence-level counting rule** to both the arXiv sample and **128,931 accepted main-track papers across nine venues**. That rule counts result numbers in sentences longer than five words. Figure 3 also uses a different time window for arXiv, so its percentages should not be compared directly with Figure 1.

From the 2022 to the 2026 edition, the share of accepted abstracts with at least three result numbers rose from **5.0% to 16.2% at NeurIPS** and from **5.1% to 20.6% at EMNLP**. The size and timing of the increase varied by venue.

<figure style="margin: 24px 0;">
  <a href="{{ '/assets/images/research-notes/accepted-result-numbers-by-venue.jpg' | relative_url }}"><img src="{{ '/assets/images/research-notes/accepted-result-numbers-by-venue.jpg' | relative_url }}" alt="Nine panels compare accepted main-track abstracts with arXiv abstracts in the corresponding fields. The share with at least three result numbers rises in several venues, including NeurIPS and EMNLP."></a>
  <figcaption><small><strong>Figure 3.</strong> Blue points show accepted main-track papers, placed at each conference's submission deadline. The gray dashed line shows the share in the corresponding arXiv fields over the preceding 183 days. The red dotted line extends the pre-ChatGPT arXiv trend. This comparison applies the same sentence-level counting rule to both groups; its percentages are not directly interchangeable with the monthly series in Figure 1.</small></figcaption>
</figure>

## What this does not tell us

This is a change in the share crossing a three-match threshold, not a measure of how many numbers the average paper reports. It is also a trend in our sample. The weekly sampling cap means we cover a smaller fraction of the growing arXiv pool in later years, and shifts in the mix of fields could contribute to the pattern.

The release markers and extrapolated lines do not establish that language models caused the change. Some accepted papers also appear on arXiv, so the venue comparison is not an independent replication or evidence that reporting more numbers improves the odds of acceptance.

## Takeaway

Abstracts meeting the three-match threshold became more common in our arXiv sample. The same direction shows up in accepted papers at several venues, including NeurIPS and EMNLP. Whether that makes papers harder to review is a separate question.

*Source: [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) working analysis, December 2026. Figure 1 code adapted from [Chen Liu’s figures4papers](https://github.com/ChenLiu-1996/figures4papers/blob/main/figure_ophthal_review/plot_trend.py) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).*
