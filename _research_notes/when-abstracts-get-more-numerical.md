---
layout: research-notes
title: "More Numbers, a Different Kind of Abstract"
subtitle: "How AI and ML research papers report results in their abstracts"
research_collaborators: "Seunghyun Jang and Hyunsoo Oh"
research_advisor: "Sangheum Hwang"
date: 2026-12-18
kind: "Experiment Note"
summary: "How AI and ML research papers report results in their abstracts"
tags: ["arXiv", "Scientific Writing"]
permalink: /notes/when-abstracts-get-more-numerical/
---

A result-number, such as an accuracy of 85.2%, can make a claim in a research paper abstract more specific. But lately, when reading machine learning papers, I’ve often felt that the abstract packs in too many numbers that are hard to make sense of without reading the full paper. I wondered whether abstracts really were reporting more result-numbers than they used to.

By November 2026, abstracts with at least three result-numbers were **more than three times as common** in our arXiv sample as the pre-ChatGPT trend projected.

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/arxiv-result-number-thresholds.svg?v=af4f4e2c' | relative_url }}" alt="The share of sampled arXiv abstracts with at least two, three, or four result-numbers rose under all three thresholds. In November 2026, the 3-month averages were 41.5%, 32.1%, and 25.1%, respectively.">
  <figcaption><small><strong>Figure 1.</strong> Solid lines are 3-month moving averages for the 2+, 3+, and 4+ thresholds. Dots show the monthly shares for 3+ only. Each dashed line extends a linear fit to the corresponding monthly shares from June 2016 through November 2022. Release markers are shown for context.</small></figcaption>
</figure>

## Does this show up in accepted papers?

From 2022 to 2026, the share of abstracts with at least three result-numbers rose from **4.0% to 12.0% at NeurIPS** and from **5.0% to 20.6% at EMNLP**. The size and timing of the increase varied across venues.

<figure style="margin: 24px 0;" id="figure-2">
  <a href="{{ '/assets/images/research-notes/accepted-result-number-matches.png?v=911afe77' | relative_url }}"><img src="{{ '/assets/images/research-notes/accepted-result-number-matches.png?v=911afe77' | relative_url }}" alt="Nine panels compare accepted main-track abstracts in blue with field-matched arXiv abstracts in gray. Red dashed lines extend the pre-ChatGPT arXiv trends, and vertical dotted lines mark model releases."></a>
  <figcaption><small><strong>Figure 2.</strong> Each panel shows the share of abstracts with at least three result-numbers. Blue points show accepted main-track papers at their submission deadlines (estimated for some earlier years). Gray shows field-matched arXiv papers over the preceding 183 days. Red extends each pre-ChatGPT arXiv trend. Vertical dotted lines mark model releases.</small></figcaption>
</figure>

## How we measured it

From January 2016 through November 2026, we queried arXiv weekly for papers tagged cs.CV, cs.LG, or cs.CL. We sampled up to 300 records per week across three parts of that week's submission list, removed duplicates, and kept only papers whose **primary** category was one of those three. That left 117,152 abstracts for analysis.

We applied the same counting rule to abstracts from **128,931 accepted main-track papers across nine venues**. For each venue, we compared the accepted papers with arXiv abstracts from the corresponding fields in a rolling 183-day window. The accepted-paper points are positioned at the submission deadlines for their conference years.

Each month, we calculated the share of abstracts with at least two, three, or four result-numbers. Our counting rule picks up expressions such as “85.2% accuracy” but excludes model versions such as “GPT-4.1” and setup counts such as “12 benchmarks.” A number can count twice if it fits two patterns. For example, “3.1 points” counts once as a decimal and once as a points value. The counts therefore do not necessarily represent distinct numbers or experiments. The trailing average gives each of the three monthly shares equal weight and does not pad the ends.

### Sampling coverage

Submissions listed in cs.CV, cs.LG, or cs.CL grew much faster than our sample. Including cross-listings, arXiv recorded about **8,000 submissions in 2016** and **107,400 in January–November 2026**. That is more than thirteen times as many, even before December.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/arxiv-submission-volume-2016-2026.png' | relative_url }}" alt="Annual arXiv submissions matching cs.CV, cs.LG, or cs.CL from 2016 through November 2026. Submissions rose from about 8,000 to 107,400, while the retained sample grew from 5,913 to 11,193.">
  <figcaption><small><strong>Figure 3.</strong> The full bar shows submissions returned by the arXiv API, including cross-listings. The gray segment shows the retained analysis sample, restricted to papers with a primary category in cs.CV, cs.LG, or cs.CL. The 2026 bar covers January through November only.</small></figcaption>
</figure>

## FARS-Generated Abstracts vs. arXiv Abstracts

[FARS (Fully Automated Research System)](https://arxiv.org/abs/2606.31651) is an AI system developed by Analemma. Its agents propose research ideas, plan and run experiments, and write the resulting papers, including the abstracts. Using the same result-number rule, **84.3%** of the 102 abstracts in the [FARS](https://huggingface.co/datasets/analemma-ai/fars-a-reviews) February development split contained at least three result-numbers, compared with **21.3%** in our January–November 2026 arXiv sample.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/fars-arxiv-result-numbers.svg?v=7be94afe' | relative_url }}" alt="The share of abstracts with at least three result-numbers rose to 21.3% in the 2026 arXiv sample, compared with 84.3% in the FARS February development split.">
  <figcaption><small><strong>Figure 4.</strong> Gray bars show annual shares in the arXiv sample. The blue bar shows the FARS development split. Each bar pools the abstracts in its group rather than averaging monthly shares.</small></figcaption>
</figure>

The two samples were not matched by size, date, or topic. We kept all 11,193 abstracts in our existing January–November 2026 arXiv sample rather than randomly drawing 102 to match FARS. The 21.3% pools papers across those eleven months. Figure 1’s 32.1% instead gives equal weight to the monthly shares for September, October, and November.

This is one concrete example of an automated workflow producing abstracts with more result-numbers. It makes AI-assisted writing a plausible contributor to the arXiv shift, but FARS is one system, not a matched control. The comparison does not tell us how much AI contributed to the shift, or whether it did at all.

## What this does not tell us

This is a change in the share crossing a threshold, not a measure of how many numbers the average paper reports. It is also a trend in our sample. The weekly sampling cap means we cover a smaller fraction of the growing arXiv pool in later years, and shifts in the mix of fields could contribute to the pattern.

The release markers and extrapolated lines do not establish that language models caused the change. Some accepted papers also appear on arXiv, so the venue comparison is not an independent replication or evidence that reporting more numbers improves the odds of acceptance.

## Takeaway

- FARS offers one example of how AI can report results in abstracts. Its abstracts often include several result-numbers.
- We observed a shift in the same direction over time in our arXiv sample and among papers accepted at several venues. The resemblance does not establish that AI caused the shift.

## Next step

Test whether the same pattern appears in the main text and which sections show it most clearly.

*This note draws on a December 2026 working analysis from [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) and [iRAIL](https://irail.snu.ac.kr). Figure 1 code adapted from [Chen Liu’s figures4papers](https://github.com/ChenLiu-1996/figures4papers/blob/main/figure_ophthal_review/plot_trend.py) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).*
