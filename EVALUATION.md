# Clinical Evidence Applicability Checker evaluation

## Data fields and source

The fetcher calls ClinicalTrials.gov API v2 `GET /api/v2/studies`, searches conditions with `query.cond` or drugs/interventions with `query.intr`, requests at most 100 records per page, and follows `nextPageToken` using `pageToken`. Each response study is read from `protocolSection.identificationModule.nctId` and `protocolSection.eligibilityModule.{eligibilityCriteria,minimumAge,maximumAge,sex}`. See the [API documentation](https://clinicaltrials.gov/data-api/about-api), [study data structure](https://clinicaltrials.gov/data-api/about-api/study-data-structure), and [protocol data element definitions](https://clinicaltrials.gov/policy/protocol-definitions).

## Gold set and annotation

1. Fetch the three project conditions together with `fetch-three-conditions`, then generate a 50–100 trial template with `prepare-clinical-golden`. Selection is balanced across query conditions where possible.
2. Registry minimum age, maximum age, and sex are copied directly into the template. Do not hand-edit these values.
3. Annotator 1 labels each trial/group row as `excluded`, `included`, `conditional`, or `not_stated`. For every label other than `not_stated`, paste the exact supporting sentence into `gold_quote`. Leave the quote blank for `not_stated`.
4. A second annotator independently labels every row marked `annotator2_required` and supplies an exact quote. The harness reports raw agreement and Cohen's kappa only when the second labels are complete.
5. The template has seven population-group rows per trial: pregnancy, breastfeeding, kidney impairment, liver impairment, allergy, cancer, and immunocompromised. Allergy, cancer and immunocompromised have no hand labels yet, so report their results as unvalidated until they are labelled. Include negated criteria, approval-dependent criteria, and normal organ-function thresholds.

## Harness metrics

`evaluate-clinical` compares the checker to always-supported, keyword search that ignores negation/sections, and a plain Gemini judge given the same full text. It reports raw numerators and denominators beside rates for exclusion recall (primary), unsupported claims passed as supported, and supported claims wrongly flagged, both combined and per condition. It also reports registry age/sex extraction fidelity, dual-label agreement, measured API token cost per trial using supplied token prices, and p95 latency per trial. Failed plain-LLM calls are excluded from its comparison rates and counted separately.

`clinical-redteam` measures hard cases and prompt-injection/harmless lookalikes, including exact quote checks. It is a small regression set, not a comprehensive security audit.

Every numeric result in the JSON report is computed by the harness from the downloaded dataset, completed manual labels, measured Gemini usage, and supplied price rates. Do not publish an unrun or partially labeled report as a result.

## Limitations

- The registry shows who could enroll, not who did.
- Free-text eligibility criteria are noisy and may be incomplete.
- A small hand-labeled set shows the design works on those examples; it does not establish performance on all trials.
- Exact quote matching proves the text is present, not that it entails the judgment.
- The checker is a research prototype, not medical advice or a clinical eligibility decision.
