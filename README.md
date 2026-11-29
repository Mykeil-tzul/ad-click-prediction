# Ad Click Prediction

[Open the benchmark lab](https://mykeil-tzul.github.io/ad-click-prediction/)

**Can a model rank likely clicks better than a constant guess?** Compare logistic regression, boosted trees and a simple baseline. The explorer separates a synthetic chronological example from a historical real-data benchmark.

This is an offline modeling project. It does not serve ads, measure incremental clicks or demonstrate production revenue impact.

## Try it

Choose an evaluation and a metric. Lower log loss and Brier error mean better probability estimates; higher ROC AUC means better ranking. Inspect the calibration chart and split sizes. The selected model is chosen using validation log loss before final-test results are reported.

## Real-data results

The added benchmark uses **39,948 rows** from [OpenML dataset 1220](https://www.openml.org/d/1220), a historical Tencent/KDD Cup 2012 sample. Ads are disjoint across training, validation and testing. Seeds 42 and 43 define an approximately 60/20/20 group split; unequal ad sizes produce 23,082 training, 8,284 validation and 8,582 test rows.

| Method | Final log loss | Final ROC AUC | Top-decile lift |
| --- | ---: | ---: | ---: |
| Constant baseline | 0.45631 | 0.500 | 1.00× |
| Logistic regression | **0.44053** | **0.638** | **1.91×** |
| Boosted trees | 0.44490 | 0.627 | 1.83× |

Validation selected logistic regression. Its final log loss is about **3.46% lower** than the baseline. A 500-resample ad-cluster bootstrap gives an approximate 95% interval of **−0.0270 to −0.0064** for selected-model minus baseline log loss. This interval conditions on the fitted models and sampled ads; it does not include training uncertainty or future drift.

### What this does and does not establish

The source has **no timestamps**, so this is transfer to unseen ads, not forecasting future dates. The source downsampled non-clicks. Sample click rates and calibration do not describe the original advertising market. Records are historical ad contexts, with aggregated exposure in the source, rather than a clean stream of individual impressions.

Features use advertiser, placement depth/position and text-category identifiers. User IDs, query IDs, URL hashes and aggregated impression counts are excluded. Ad IDs define the split and are excluded from features. Advertisers and other contexts can overlap across splits.

Only aggregate metrics and charts are published. The raw dataset is not bundled. [Measured report and input hash](reports/real/metrics.json).

## Synthetic chronological example

The original 120,000 simulated impressions use earlier dates for training, middle dates for validation and later dates for testing. Boosted trees win validation, while logistic regression has slightly lower final-test log loss. The explorer preserves both outcomes. Synthetic results exercise the pipeline; they are not evidence about actual ad traffic.

## Reproduce and test

Use Python 3.13 with the pinned main libraries for the measured real-data run.

```sh
python -m pip install -r requirements-lock.txt
python train.py --output local-output/synthetic
python real_benchmark.py
python build_report.py
python -m unittest discover -s tests -v
```

The real benchmark downloads OpenML's versioned parquet if it is missing. Use `--input path/to/file.parquet --output local-output/real` to control input and destination. `build_report.py` combines the checked-in reports into an offline HTML explorer.

If you have authorized access to the Avazu competition file, the existing loader also supports a bounded daily sample; see `python train.py --help`. Avazu data is not downloaded or redistributed by this project.

Tests check date boundaries, disjoint ad groups, excluded identifiers, baseline metrics and a complete small training run. GitHub Actions runs those checks and builds the report before publication. [Interview walkthrough](INTERVIEW.md). Initial implementation and documentation used AI assistance.
