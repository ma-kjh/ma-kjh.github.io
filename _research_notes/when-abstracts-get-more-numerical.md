---
layout: research-notes
title: "More Numbers, a Different Kind of Abstract"
subtitle: "In a sample of 117,152 arXiv abstracts, the share with at least three result-number matches rose sharply in 2025–2026."
research_collaborators: "Seunghyun Jang and Hyunsoo Oh"
research_advisor: "Sangheum Hwang"
date: 2026-12-18
kind: "Experiment Note"
summary: "In a sample of 117,152 arXiv abstracts, the share with at least three result-number matches rose sharply in 2025–2026."
tags: ["arXiv", "Scientific Writing"]
permalink: /notes/when-abstracts-get-more-numerical/
---

A result-number, such as an accuracy of 85.2%, can make a claim in a research paper abstract more specific. But how often do machine learning papers report several result-numbers in their abstracts, and has that changed over time?

By November 2026, abstracts with several result-numbers were **more than three times as common** in our arXiv sample as the pre-ChatGPT trend projected.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-result-number-matches.png?v=1646662c' | relative_url }}" alt="Monthly share of sampled arXiv abstracts with at least three result-numbers from 2016 to 2026. The 3-month moving average reaches 32.1% in November 2026.">
  <figcaption><small><strong>Figure 1.</strong> Dots show monthly shares. The blue line is the 3-month moving average. At each month, it averages that month’s share and the shares from the two months before it. The red dashed line extends a linear fit to the monthly shares from June 2016 through November 2022; it reaches 7.6% in November 2026. The fit and the vertical release markers are for context, not estimates of an effect.</small></figcaption>
</figure>

## How we measured it

From January 2016 through November 2026, we queried arXiv weekly for papers tagged cs.CV, cs.LG, or cs.CL. We sampled up to 300 records per week across three parts of that week's submission list, removed duplicates, and kept only papers whose **primary** category was one of those three. That left 117,152 abstracts for analysis.

For each month, we measured the share of abstracts with at least three result-number matches. It matches expressions such as “85.2% accuracy,” but excludes model versions such as “GPT-4.1” and setup counts such as “12 benchmarks.” The categories can overlap. For example, “3.1 points” can match both the decimal and the points pattern. The threshold therefore counts rule matches, not distinct numbers or experiments. The trailing average gives each of the three monthly shares equal weight and does not pad the ends.

### Sampling coverage

The pool we were sampling from grew much faster than the sample. In those categories, arXiv recorded about **8,000 submissions in 2016** and **107,400 in January–November 2026**. That is more than thirteen times as many, even before December.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-submission-volume-2016-2026.png' | relative_url }}" alt="Annual arXiv submissions matching cs.CV, cs.LG, or cs.CL from 2016 through November 2026. Total matches rose from about 8,000 to 107,400, while the retained sample grew from 5,913 to 11,193.">
  <figcaption><small><strong>Figure 2.</strong> The full bar shows arXiv API matches, including cross-listed submissions. The gray segment shows the retained analysis sample, restricted to papers with a primary category in cs.CV, cs.LG, or cs.CL. The 2026 bar covers January through November only.</small></figcaption>
</figure>


## Does this show up in accepted papers?

Yes. We applied the **same rule as in Figure 1** to abstracts from **128,931 accepted main-track papers across nine venues**. From the 2022 to the 2026 edition, the share with at least three result-number matches rose from **4.0% to 12.0% at NeurIPS** and from **5.0% to 20.6% at EMNLP**. The size and timing of the increase varied across venues.

<figure style="margin: 24px 0;">
  <a href="{{ '/assets/images/research-notes/accepted-result-number-matches.png?v=911afe77' | relative_url }}"><img src="{{ '/assets/images/research-notes/accepted-result-number-matches.png?v=911afe77' | relative_url }}" alt="Nine panels compare accepted main-track abstracts in blue with field-matched arXiv abstracts in gray. Red dashed lines extend the pre-ChatGPT arXiv trends, and vertical dotted lines mark model releases."></a>
  <figcaption><small><strong>Figure 3.</strong> Blue shows accepted main-track papers at their submission deadlines (approximated for some early editions). Gray shows field-matched arXiv papers over the preceding 183 days. Red extends each pre-ChatGPT arXiv trend; vertical dots mark model releases.</small></figcaption>
</figure>

## What this does not tell us

This is a change in the share crossing a three-match threshold, not a measure of how many numbers the average paper reports. It is also a trend in our sample. The weekly sampling cap means we cover a smaller fraction of the growing arXiv pool in later years, and shifts in the mix of fields could contribute to the pattern.

The release markers and extrapolated lines do not establish that language models caused the change. Some accepted papers also appear on arXiv, so the venue comparison is not an independent replication or evidence that reporting more numbers improves the odds of acceptance.

## Takeaway

- Before ChatGPT, abstracts with several result-numbers were less common in our sample. They have since become more common on arXiv and among accepted papers at several venues.
- We can’t tell whether AI drove this change, but the papers we studied show a shift in how researchers report results in abstracts.

## Next step

Test whether the same pattern appears in the main text and which sections show it most clearly.

*This note draws on a [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) working analysis from December 2026. Figure 1 code adapted from [Chen Liu’s figures4papers](https://github.com/ChenLiu-1996/figures4papers/blob/main/figure_ophthal_review/plot_trend.py) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).*
