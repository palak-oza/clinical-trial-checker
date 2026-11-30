# Latest results: who do clinical trials leave out?

*Run on 1 December 2026 · Clinical Trial Claim Checker · research prototype, not medical advice*

## Summary

Across 20,000 recent ClinicalTrials.gov trials in four areas, **pregnancy is the most frequently excluded group everywhere**, from 31% of depression trials to 53% of type 2 diabetes trials. **Type 2 diabetes trials are the most restrictive** overall: 39% exclude people with kidney impairment, even though diabetes is a leading cause of kidney disease. **Depression trials are the least restrictive** in every group.

![Heatmap of exclusion rates](outputs/condition_comparison/comparison_heatmap.png)

## Method

- **Sample:** the 5,000 most recently posted trials for each area, from the ClinicalTrials.gov API v2 sorted by first-post date (`StudyFirstPostDate:desc`).
  - Antibiotics: drug search (`query.intr=antibiotics`)
  - Type 2 diabetes, depression, cancer: condition search (`query.cond`)
- **Extraction:** each trial's eligibility text is split into sentences and checked for seven population groups. Deterministic rules handle clear wording (section headings, negation, conditions). Gemini (`gemini-3.5-flash`) classifies only the ambiguous sentences, and every result must quote the source text verbatim.
- **Statuses:** each trial/group gets one of
  - `excluded`: criteria explicitly exclude the group;
  - `conditional`: exclusion covers only part of the group (e.g. "cancer in the past 5 years", "allergy to penicillin", "uncontrolled HIV");
  - `included`: criteria explicitly include the group;
  - `not_stated`: the criteria don't mention the group.
- **Headline metric:** share of trials with status `excluded`. Conditional exclusions are reported separately below.

## Results

### Explicit exclusion (share of trials)

| Group | Antibiotics | Type 2 Diabetes | Depression | Cancer |
|---|---|---|---|---|
| Pregnancy | 43.1% | **52.6%** | 30.7% | 43.2% |
| Breastfeeding | 26.1% | 32.4% | 17.3% | **37.6%** |
| Kidney impairment | 18.9% | **38.7%** | 10.5% | 18.8% |
| Liver impairment | 15.9% | **30.8%** | 10.3% | 20.1% |
| Cancer / malignancy | 15.5% | **20.8%** | 9.5% | 6.7% |
| Immunocompromised (incl. HIV) | 21.8% | 13.5% | 4.0% | **23.7%** |
| Allergy / hypersensitivity | 2.3% | 1.0% | 0.8% | 1.0% |

### Conditional (partial) exclusion (share of trials)

| Group | Antibiotics | Type 2 Diabetes | Depression | Cancer |
|---|---|---|---|---|
| Pregnancy | 3.4% | 3.5% | 4.1% | 6.0% |
| Breastfeeding | 0.5% | 0.1% | 0.2% | 1.1% |
| Kidney impairment | 2.3% | 5.4% | 0.7% | 8.3% |
| Liver impairment | 2.9% | 2.7% | 0.8% | 18.9% |
| Cancer / malignancy | 7.7% | 14.4% | 5.0% | **64.4%** |
| Immunocompromised (incl. HIV) | 4.7% | 0.9% | 0.7% | 9.5% |
| Allergy / hypersensitivity | **37.1%** | 24.6% | 9.6% | 34.8% |

### Posting windows

"5,000 most recent" covers very different periods, because some areas register trials much faster than others.

| Area | Trials | First posted |
|---|---|---|
| Antibiotics | 5,000 | Jul 2014 – Nov 2026 |
| Type 2 Diabetes | 5,000 | Apr 2019 – Nov 2026 |
| Depression | 5,000 | Nov 2021 – Nov 2026 |
| Cancer | 5,000 | May 2026 – Nov 2026 |

## Key findings

1. **Pregnancy is the most-excluded group in every area.** Even in depression trials, where perinatal depression is common, 31% exclude pregnancy.
2. **Diabetes trials have the highest rate for four of the seven groups**: pregnancy, kidney and liver impairment, and cancer history.
3. **Breastfeeding and immunocompromised people are excluded most often in cancer trials** (38% and 24%).
4. **Cancer trials rarely exclude cancer outright (7%), but 64% exclude it conditionally**, mostly "other active malignancies", as expected for trials that enrol cancer patients.
5. **Allergy exclusions are almost always drug-specific.** Only 1–2% of trials exclude allergies in general, while 10–37% exclude allergies to named drugs. That's why allergy is left off the chart.

## Caveats

- **Who could enroll, not who did.** Registry criteria describe eligibility; actual enrolment can differ.
- **Not yet validated against human labels.** The extractor passes 21/21 red-team regression cases, but its accuracy on real trials is unmeasured until a hand-labelled gold set is evaluated.
- **Different time windows.** Each area's sample spans a different period (see above), so differences may partly reflect changes over time.
- **Different search types.** Antibiotics uses an intervention search and the others a condition search, so the samples are selected differently.
- **Noisy free text.** Some eligibility criteria are incomplete or unusually formatted. Rule fixes this week (negated inclusion criteria, "Non-inclusion criteria" headings, "Exclusion" wording) removed most known misclassifications, but some remain.

## Run details

- Gemini calls: 354 (ambiguous sentences only), 0 failures, a few cents in total
- Extractor version: `eligibility-extractor-v4`

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m trial_mvp.cli compare-conditions --per-query 5000
```

Downloads are reused from `data/conditions/` (add `--refresh` to re-download). The chart needs `pip install matplotlib`.

## Output files

| File | Contents |
|---|---|
| [outputs/condition_comparison/comparison.csv](outputs/condition_comparison/comparison.csv) | Counts and shares per area × group, all four statuses |
| [outputs/condition_comparison/comparison_trials.csv](outputs/condition_comparison/comparison_trials.csv) | Every non-`not_stated` result with its trial ID, quote, date and link |
| [outputs/condition_comparison/comparison.json](outputs/condition_comparison/comparison.json) | Summary, posting windows and run metadata |
| [outputs/condition_comparison/comparison_heatmap.png](outputs/condition_comparison/comparison_heatmap.png) | 1080×1080 chart |
