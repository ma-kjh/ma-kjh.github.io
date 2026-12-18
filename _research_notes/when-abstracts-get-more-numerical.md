---
layout: research-notes
title: "Are AI and ML Research Paper Abstracts Getting More Numerical?"
date: 2026-12-18
kind: "Experiment Note"
summary: "In a sample of 117,152 arXiv abstracts, the share containing at least three numbers used to report results rose sharply in 2025–2026."
tags: ["arXiv", "Scientific Writing"]
permalink: /notes/when-abstracts-get-more-numerical/
---

A number in the abstract of a research paper can make a claim more specific. But how often do abstracts of machine learning papers use several such numbers to report results, and has that changed over time?

In our sample of **117,152 arXiv abstracts**, the share reporting **at least three numerical values used to report results** stayed mostly below 10% until 2025. By November 2026, the three-month moving average reached **34.6%**. A simple extension of the pre-ChatGPT trend puts that same month at **7.6%**.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-quantitative-results-monthly-v2.png' | relative_url }}" alt="Monthly share of sampled arXiv abstracts with at least three numerical values used to report results from 2016 to 2026. The three-month moving average reaches 34.6% in November 2026; the extended earlier trend reaches 7.6%.">
  <figcaption><small><strong>Figure 1.</strong> The threshold counts reported result numbers, not distinct experiments. Each dot is one monthly share. The solid blue line is a centered three-month moving average. The dashed red line extends a linear fit to the monthly shares from June 2016 through November 2022. Vertical lines mark selected model releases for context.</small></figcaption>
</figure>

## How we measured it

From January 2016 through November 2026, we queried arXiv weekly for papers tagged cs.CV, cs.LG, or cs.CL. We sampled up to 300 records per week across three parts of that week's submission list, removed duplicates, and kept only papers whose **primary** category was one of those three. That left 117,152 abstracts for analysis.

The pool we were sampling from grew much faster than the sample. In those categories, arXiv recorded about **8,000 submissions in 2016** and **107,400 in January–November 2026**. That is more than thirteen times as many, even before December.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-submission-volume-2016-2026.png' | relative_url }}" alt="Annual arXiv submissions matching cs.CV, cs.LG, or cs.CL from 2016 through November 2026. Total matches rose from about 8,000 to 107,400, while the retained sample grew from 5,913 to 11,193.">
  <figcaption><small><strong>Figure 2.</strong> The full bar shows arXiv API matches, including cross-listed submissions. The gray segment shows the retained analysis sample, restricted to papers with a primary category in cs.CV, cs.LG, or cs.CL. The 2026 bar covers January through November only.</small></figcaption>
</figure>

For each submission month, we calculated the fraction of sampled abstracts in which an automated rule detected at least three numerical values used to report results. We did not count every numeral in the abstract. The moving average gives each month equal weight and repeats the first and last monthly values at the boundaries.

## Does this show up in accepted papers?

Yes, the pattern is not limited to arXiv. In a separate comparison of **128,931 accepted main-track papers across nine venues**, the share of abstracts with at least three numerical values used to report results rose from **5.0% to 16.2% at NeurIPS** and from **5.1% to 20.6% at EMNLP** between the 2022 and 2026 editions. The size and timing of the increase varied by venue.

<figure style="margin: 24px 0;">
  <a href="{{ '/assets/images/research-notes/accepted-result-numbers-by-venue.jpg' | relative_url }}"><img src="{{ '/assets/images/research-notes/accepted-result-numbers-by-venue.jpg' | relative_url }}" alt="Nine panels compare accepted main-track abstracts with arXiv abstracts in the corresponding fields. The share with at least three result numbers rises in several venues, including NeurIPS and EMNLP."></a>
  <figcaption><small><strong>Figure 3.</strong> Blue points show accepted main-track papers, placed at each conference's submission deadline. The gray dashed line shows the share in the corresponding arXiv fields over the preceding 183 days. The red dotted line extends the pre-ChatGPT arXiv trend. This comparison applies the same sentence-level counting rule to both groups; its percentages are not directly interchangeable with the monthly series in Figure 1.</small></figcaption>
</figure>

## What this does not tell us

The change is descriptive. The release dates are reference points, and the extrapolated line is a comparison, not an estimate of what would have happened without language models. The count also does not tell us whether the additional numbers make a claim easier to verify.

## Takeaway

In our arXiv sample, the three-month average share of abstracts with at least three numbers used to report results reached 34.6% in November 2026. The increase also shows up in accepted papers at several venues. That tells us how reporting has changed, not whether the extra numbers make papers easier or harder to review.

*Source: [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) working analysis, December 2026. Figure 1 code adapted from [Chen Liu’s figures4papers](https://github.com/ChenLiu-1996/figures4papers/blob/main/figure_ophthal_review/plot_trend.py) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).*
