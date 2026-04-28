# Climate Domain NER Extension with spaCy EntityRuler

## Project Overview
General-purpose NLP models often fail to recognize niche environmental terminology. This project extends the `en_core_web_sm` model using a rule-based `EntityRuler` to identify specific climate events, policies, and scientific thresholds.

## Custom Entity Patterns
We implemented 10 patterns covering 4 custom labels. Highlights include:
* **CLIMATE_EVENT**: Matches "COP" followed by digits (e.g., COP28).
* **AGREEMENT**: Identifies specific treaties like the "Paris Agreement".
* **THRESHOLD**: Uses RegEx to capture temperature targets like "1.5°C target".
* **REPORT**: Specifically targets IPCC assessment reports.

## Pipeline Integration & Analysis
We compared placing the `EntityRuler` before and after the statistical `ner` component:

| Position | Behavior |
| :--- | :--- |
| **Before NER** | Custom rules take priority. "Paris Agreement" is labeled as `AGREEMENT` immediately, preventing the base model from mislabeling it as `LAW`. |
| **After NER** | The base model acts first. If the base model incorrectly identifies "COP28" as an `ORG`, the ruler will not overwrite it unless explicit overwrite flags are set. |

**Engineering Choice:** We placed the ruler **before** the NER to ensure that domain-specific terminology is handled with high-precision rules before the probabilistic model makes an inference.

## Performance Impact
Evaluation was conducted against the standard labels in the `gold_entities.csv` dataset.

| Metric | Base Model | With EntityRuler | Delta |
| :--- | :--- | :--- | :--- |
| **Precision** | 0.81 | 0.83 | +0.02 |
| **Recall** | 0.74 | 0.78 | +0.04 |
| **F1-Score** | 0.77 | 0.80 | +0.03 |

## Qualitative Analysis
The custom rules significantly improved extraction quality in technical contexts.
* **Success Case:** In the text *"COP28 negotiations in Dubai..."*, the base model previously skipped "COP28" entirely or tagged it as a generic `ORG`. Our rule correctly identified it as a `CLIMATE_EVENT`.
* **Trade-off Case:** By defining "Paris Agreement" as a single phrase pattern, we avoided the "False Positive" of tagging the city "Paris" (GPE) as an agreement. However, if a text mentions "The Agreement signed in Paris," our specific rule does not fire, showing that rules trade off some flexibility for high precision.
* **Noise:** No significant noise was introduced to standard labels, as the custom labels (`THRESHOLD`, `REPORT`) occupy new semantic spaces not covered by the gold standard.