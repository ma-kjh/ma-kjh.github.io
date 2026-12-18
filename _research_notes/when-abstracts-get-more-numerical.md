---
layout: research-notes
title: "Are AI and ML Research Paper Abstracts Getting More Numerical?"
date: 2026-12-18
kind: "Experiment Note"
summary: "In a sample of 117,152 arXiv abstracts, the share reporting three or more numerical results rose sharply in 2025–2026."
tags: ["arXiv", "Scientific Writing"]
permalink: /notes/when-abstracts-get-more-numerical/
---

Lately, I’ve found peer review more tiring. The papers I review seem to report more numerical results, not just in the abstract but throughout the paper. More numbers aren’t necessarily a problem. What I find tiring is when nearly every result is presented in numerical terms, and I have to work through each one to see how it fits into the paper’s main argument.

I wondered whether this shift was visible even in the abstracts. Before asking what might be driving it, I wanted to see whether it showed up in a part of the paper I could compare consistently over time.

**Are AI and ML abstracts reporting more numerical results than they used to?**

In our sample of **117,152 arXiv abstracts**, the share reporting **at least three numerical results** stayed mostly below 10% until 2025. By November 2026, the three-month moving average reached **34.6%**. A simple extension of the pre-ChatGPT trend puts that same month at **7.6%**.

<figure style="margin: 24px 0;">
  <img src="{{ '/assets/images/research-notes/arxiv-quantitative-results-monthly.png' | relative_url }}" alt="Monthly share of sampled arXiv abstracts reporting at least three numerical results from 2016 to 2026. The three-month moving average reaches 34.6% in November 2026; the extended earlier trend reaches 7.6%.">
  <figcaption><small><strong>Figure 1.</strong> Each dot is one monthly share. The solid blue line is a centered three-month moving average. The dashed red line extends a linear fit to the monthly shares from June 2016 through November 2022. Vertical lines mark selected model releases for context.</small></figcaption>
</figure>

## How we measured it

We took a weekly sample of arXiv papers whose primary category was cs.CV, cs.LG, or cs.CL, from January 2016 through November 2026. For each submission month, we calculated the fraction of sampled abstracts in which an automated rule detected three or more numerical results. The moving average gives each month equal weight and repeats the first and last monthly values at the boundaries.

## What this does not tell us

The change is descriptive. The release dates are reference points, and the extrapolated line is a comparison, not an estimate of what would have happened without language models. The count also does not tell us whether the additional numbers make a claim easier to verify.

## Takeaway

In our arXiv sample, the three-month average share of abstracts reporting at least three numerical results reached 34.6% in November 2026. That tells us numbers are becoming more common, not whether they make papers easier or harder to review.

*Source: [DAINTLAB](https://sites.google.com/ds.seoultech.ac.kr/daintlab/) working analysis, December 2026. Figure code adapted from [Chen Liu’s figures4papers](https://github.com/ChenLiu-1996/figures4papers/blob/main/figure_ophthal_review/plot_trend.py) ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)).*
