---
layout: research-notes
title: "More Numbers, a Different Kind of Abstract"
subtitle: "How AI and ML research papers report results in their abstracts"
note_authors:
  - name: "Jeonghyeon Kim"
    url: "https://ma-kjh.github.io/"
  - name: "Seunghyun Jang"
    url: "https://kr.linkedin.com/in/seunghyun-jang-971b742a0"
  - name: "Hyunsoo Oh"
    url: "https://sites.google.com/ds.seoultech.ac.kr/daintlab/members#:~:text=Hyunsoo%20Oh"
  - name: "Sangheum Hwang"
    url: "https://sites.google.com/ds.seoultech.ac.kr/daintlab/members/director"
research_advisor: "Sangheum Hwang"
research_advisor_url: "https://sites.google.com/ds.seoultech.ac.kr/daintlab/members/director"
date: 2026-12-18
kind: "Experiment Note"
summary: "How AI and ML research papers report results in their abstracts"
tags: ["arXiv", "Scientific Writing"]
permalink: /notes/when-abstracts-get-more-numerical/
---

A result-number, such as an accuracy of 85.2%, can make a claim in an abstract more specific. But lately, when reading research papers, I’ve often felt that the abstract packs in too many numbers that are hard to make sense of without reading the full paper. I wondered whether abstracts really were reporting more result-numbers than they used to.

In November 2026, abstracts with at least three result-numbers were **more than three times as common** in our arXiv sample as the pre-ChatGPT trend projected (solid vs. dashed blue line in Figure 1).

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/arxiv-result-number-thresholds.svg?v=af4f4e2c' | relative_url }}" alt="The share of sampled arXiv abstracts with at least two, three, or four result-numbers rose under all three thresholds. In November 2026, the 3-month averages were 41.5%, 32.1%, and 25.1%, respectively.">
  <figcaption><small><strong>Figure 1.</strong> The 2+, 3+, and 4+ labels mean at least two, three, and four result-numbers per abstract, respectively. Solid lines show 3-month moving averages of the share of abstracts meeting each threshold. Dots show monthly shares for 3+ only. Each dashed line extends a linear fit to the corresponding monthly shares from June 2016 through November 2022. Release markers are shown for context.</small></figcaption>
</figure>

## Does this show up in accepted papers?

From 2022 to 2026, the share of abstracts with at least three result-numbers rose from **4.0% to 12.0% at NeurIPS** and from **5.0% to 20.6% at EMNLP**. The size and timing of the increase varied across venues, but abstracts at several conferences followed the broader upward trend we saw on arXiv.

<figure style="margin: 24px 0;" id="figure-2">
  <a href="{{ '/assets/images/research-notes/accepted-result-number-matches.png?v=911afe77' | relative_url }}"><img src="{{ '/assets/images/research-notes/accepted-result-number-matches.png?v=911afe77' | relative_url }}" alt="Nine panels compare accepted main-track abstracts in blue with field-matched arXiv abstracts in gray. Red dashed lines extend the pre-ChatGPT arXiv trends, and vertical dotted lines mark model releases."></a>
  <figcaption><small><strong>Figure 2.</strong> Each panel shows the share of abstracts with at least three result-numbers. Blue points show accepted main-track papers at their submission deadlines (estimated for some earlier years). The gray line provides an arXiv reference from the same research fields. Red extends each pre-ChatGPT arXiv trend. Vertical dotted lines mark model releases.</small></figcaption>
</figure>

## FARS-Generated Abstracts vs. arXiv Abstracts

[FARS (Fully Automated Research System)](https://arxiv.org/abs/2606.31651) is an AI system developed by Analemma. Its agents propose research ideas, plan and run experiments, and write the resulting papers, including the abstracts. In the [February FARS sample](https://huggingface.co/datasets/analemma-ai/fars-a-reviews), **84.3%** of abstracts reported at least three result-numbers, compared with **21.3%** in our January–November 2026 arXiv sample.

<figure style="margin: 24px 0;" id="figure-3">
  <img src="{{ '/assets/images/research-notes/fars-arxiv-result-numbers.svg?v=7be94afe' | relative_url }}" alt="The share of abstracts with at least three result-numbers rose to 21.3% in the 2026 arXiv sample, compared with 84.3% in the FARS February development split.">
  <figcaption><small><strong>Figure 3.</strong> Gray bars show annual shares in the arXiv sample. The blue bar shows the FARS development split. Each bar pools the abstracts in its group rather than averaging monthly shares.</small></figcaption>
</figure>

This is one concrete example of an automated workflow producing abstracts with more result-numbers. It makes AI-assisted writing a plausible contributor to the arXiv shift, but FARS is one system, not a matched control. The comparison does not tell us how much AI contributed to the shift, or whether it did at all.

## How we measured it

We sampled arXiv abstracts each week from computer vision, machine learning, and computational linguistics. We drew from different parts of each week’s submission list, removed duplicates, and kept papers whose primary category was in one of those fields. That gave us about **117,000 abstracts**.

We used the same rule on about **129,000 abstracts** from papers accepted to the main tracks of nine conferences. For each conference, the gray reference line shows roughly six months of arXiv abstracts from the same research fields.

We counted numbers that looked like reported results, such as percentages and point differences. We left out model versions and counts that describe the experimental setup. A number can fit more than one pattern and be counted twice, so this is a proxy for how often abstracts report several numerical results.

### Sampling coverage

arXiv submissions grew much faster than our sample. Because we capped how many papers we sampled each week, our sample covers a smaller share of submissions in later years.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/arxiv-submission-volume-2016-2026.png' | relative_url }}" alt="arXiv submissions in the three fields grew much faster than the sample used in this analysis.">
  <figcaption><small><strong>Figure 4.</strong> Full bars show submissions in the three fields, including cross-listings. Gray shows the abstracts we analyzed.</small></figcaption>
</figure>

## Takeaway

- Abstracts with several result-numbers became more common in our arXiv sample and among papers accepted at several venues.
- FARS offers one example of how AI can report results in abstracts. Its abstracts often include several result-numbers.
- Together, these findings suggest that AI-assisted writing may be contributing to the shift.

## What this does not tell us

This is a change in the share crossing a threshold, not a measure of how many numbers the average paper reports. It is also a trend in our sample. The weekly sampling cap means we cover a smaller fraction of the growing arXiv pool in later years, and shifts in the mix of fields could contribute to the pattern.

The release markers and extrapolated lines do not establish that language models caused the change. Some accepted papers also appear on arXiv, so the venue comparison is not an independent replication or evidence that reporting more numbers improves the odds of acceptance.

## Next step

Test whether the same pattern appears in the main text and which sections show it most clearly.

*This note draws on a December 2026 working analysis from [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) and [iRAIL](https://irail.snu.ac.kr).*
