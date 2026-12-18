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

A result-number, such as an accuracy of 85.2%, can make a claim in an abstract more specific. But recently, I’ve often felt that the abstract packs in too many numbers that are hard to make sense of without reading the full paper. I wondered whether abstracts really were reporting more result-numbers than they used to.

We started with arXiv. For each month, we measured the share of sampled abstracts that reported at least three result-numbers (Figure 1).

<figure style="margin: 24px 0;" id="figure-1">
  <img src="{{ '/assets/images/research-notes/arxiv-result-number-thresholds.svg?v=3plus' | relative_url }}" alt="The share of sampled arXiv abstracts with at least three result-numbers rose to 32.1% on a 3-month moving average in November 2026.">
  <figcaption><small><strong>Figure 1.</strong> Dots: monthly shares. Solid line: 3-month moving average. Dashed line: pre-ChatGPT trend extended.</small></figcaption>
</figure>

In November 2026, the 3-month average was **32.1%**, more than three times the value on the dashed line.

## Does this show up in accepted papers?

Figure 2 compares the share of abstracts with at least three result-numbers in accepted papers at each venue and in arXiv papers from the same research fields.

<figure style="margin: 24px 0;" id="figure-2">
  <a href="{{ '/assets/images/research-notes/venue_2016_trend_abs_num3.png' | relative_url }}"><img src="{{ '/assets/images/research-notes/venue_2016_trend_abs_num3.png' | relative_url }}" alt="Nine panels compare accepted main-track abstracts in blue with field-matched arXiv abstracts in gray. Red dashed lines extend the pre-ChatGPT arXiv trends, and vertical dotted lines mark model releases."></a>
  <figcaption><small><strong>Figure 2.</strong> Blue: accepted papers. Gray: field-matched arXiv. Red dashed: pre-ChatGPT arXiv trend.</small></figcaption>
</figure>

Abstracts with three or more result-numbers became more common at several conferences, just as they did on arXiv. NeurIPS 2026 ([May 6 submission deadline](https://neurips.cc/Conferences/2026/Dates)), EMNLP 2026 ([May 25 ARR deadline](https://2026.emnlp.org/calls/main_conference_papers/)), and ICLR 2027 all sit above the pre-ChatGPT trend line.

From 2022 to 2026, the share rose from **5.0% to 16.2%** at NeurIPS and from **5.1% to 20.6%** at EMNLP.

<figure style="margin: 24px 0;" id="figure-3">
  <a href="{{ '/assets/images/research-notes/venue_2016_trend_abs_num3_iclr.png' | relative_url }}"><img src="{{ '/assets/images/research-notes/venue_2016_trend_abs_num3_iclr.png' | relative_url }}" alt="ICLR 2027 accepted abstracts with at least three result-numbers reached 27.7%, close to the last field-matched arXiv value of 29.5%."></a>
  <figcaption><small><strong>Figure 3.</strong> ICLR and field-matched arXiv abstracts with three or more result-numbers.</small></figcaption>
</figure>

At ICLR, the share rose from **6.0% in 2022 to 27.7% in 2027**, close to the **29.5%** share in arXiv papers from the same fields.

<span id="fars-generated-abstracts-vs-arxiv-abstracts"></span>

## AI-Generated Abstracts vs. arXiv Abstracts

[FARS (Fully Automated Research System)](https://arxiv.org/abs/2606.31651) is an AI research system developed by Analemma. We looked at [papers it generated in February](https://huggingface.co/datasets/analemma-ai/fars-a-reviews). Its AI agents wrote those papers, including their abstracts, without human help. In that sample, **84.3%** of abstracts reported at least three result-numbers, compared with **21.3%** in our January–November 2026 arXiv sample.

<figure style="margin: 24px 0;" id="figure-4">
  <img src="{{ '/assets/images/research-notes/fars-arxiv-result-numbers.svg?v=7be94afe' | relative_url }}" alt="The share of abstracts with at least three result-numbers rose to 21.3% in the 2026 arXiv sample, compared with 84.3% in the FARS February development split.">
  <figcaption><small><strong>Figure 4.</strong> Gray bars show annual shares in the arXiv sample. The blue bar shows the FARS development split. Each bar pools the abstracts in its group rather than averaging monthly shares.</small></figcaption>
</figure>

Abstracts with three or more result-numbers have become more common on arXiv. They were even more common in the February FARS sample. The comparison does not tell us what drove the rise on arXiv.

## How we measured it

We sampled arXiv abstracts each week from computer vision, machine learning, and computational linguistics. We drew from different parts of each week’s submission list, removed duplicates, and kept papers whose primary category was in one of those fields. That gave us about **117,000 abstracts**.

We used the same rule on about **129,000 abstracts** from papers accepted to the main tracks of nine conferences. Figure 2 places their points at submission deadlines, estimated for some earlier years. The arXiv reference covers roughly six months in the same research fields.

We counted numbers that looked like reported results, such as “85.2% accuracy” or “an improvement of 3 percentage points.” We left out numbers that identify a model version (the “4” in “GPT-4”) or describe the experimental setup (“trained on 10,000 examples”). A number can fit more than one pattern and be counted twice, so this is a proxy for how often abstracts report several numerical results.

### Sampling coverage

arXiv submissions grew much faster than our sample. Because we capped how many papers we sampled each week, our sample covers a smaller share of submissions in later years.

<figure style="margin: 24px 0;" id="figure-5">
  <img src="{{ '/assets/images/research-notes/arxiv-submission-volume-2016-2026.png' | relative_url }}" alt="arXiv submissions in the three fields grew much faster than the sample used in this analysis.">
  <figcaption><small><strong>Figure 5.</strong> Full bars show submissions in the three fields, including cross-listings. Gray shows the abstracts we analyzed.</small></figcaption>
</figure>

## Takeaway

- Abstracts with several result-numbers became more common in our arXiv sample and among papers accepted at several venues.
- A higher share of abstracts met this threshold in the February FARS sample than in our arXiv sample.

## What this does not tell us

This is a change in the share crossing a threshold, not a measure of how many numbers the average paper reports. It is also a trend in our sample. The weekly sampling cap means we cover a smaller fraction of the growing arXiv pool in later years, and shifts in the mix of fields could contribute to the pattern.

The release markers and extrapolated lines do not establish that language models caused the change. Some accepted papers also appear on arXiv, so the venue comparison is not an independent replication or evidence that reporting more numbers improves the odds of acceptance.

## Next step

Test whether the same pattern appears in the main text and which sections show it most clearly.

*This note draws on a December 2026 working analysis from [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) and [iRAIL](https://irail.snu.ac.kr).*
