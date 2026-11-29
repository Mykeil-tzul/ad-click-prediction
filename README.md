# Ad Click Prediction

When an ad impression is about to happen, how likely is somebody to click? This project compares three ways to answer that question, then checks how the predictions hold up on dates the models haven’t seen.

My goal was to build one complete ML workflow I could explain from the first data row all the way to the final metric. One impression is one opportunity to show an ad. For each impression, the model predicts a number between 0 and 1. For example, a prediction of 0.15 means roughly 15 clicks per 100 similar impressions if the model is well calibrated.

## Run it

Use Python 3.10 or newer, preferably 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

Windows PowerShell activation is `.venv\Scripts\Activate.ps1`. To keep the checked-in example intact, add `--output local-output`. The default run uses **120,000 synthetic impressions** and needs no account or dataset download. See the [metrics JSON](reports/metrics.json), [model comparison CSV](reports/model_comparison.csv), and [calibration chart](reports/calibration.png).

## What happened in the default run

| Model | Validation log loss | Test log loss | Test ROC AUC | Test top-decile lift |
| --- | ---: | ---: | ---: | ---: |
| Constant baseline | 0.29909 | 0.27431 | 0.500 | 1.00× |
| Logistic regression | 0.28984 | **0.26799** | **0.628** | 1.77× |
| Boosted trees | **0.28937** | 0.26877 | 0.626 | **1.88×** |

I used validation log loss to select a model before looking at the test set. That selects **boosted trees**, although **logistic regression has slightly better test log loss**. The test result is a good reason to check more time windows before claiming either model consistently wins. The rate of clicks falls from **9.59%** in training to **7.73%** in testing. I deliberately included a shift in simulated behavior to practice explaining why results might change.

The chosen model scores **0.26877** test log loss versus **0.27431** for the constant baseline, roughly **2.0% lower**. Its highest-scoring 10% of impressions had a **14.5%** observed click rate against **7.73%** over all test impressions. This is a retrospective ranking check on synthetic impressions. It measures neither a live ad experiment nor incremental clicks.

![Calibration chart for the synthetic test set](reports/calibration.png)

## How I’d walk through the code

1. **Start with the row.** [data_source.py](data_source.py) makes a UTC timestamp, platform, placement, topic, campaign and 0/1 click label. It gives some contexts stronger click probabilities and makes certain feature combinations matter. For example, a gaming ad can behave differently in the evening. Those programmed patterns make the demo reproducible and give the models something to learn.
2. **Split by date.** In [train.py](train.py), `split_by_date` sorts by UTC time and holds out the final fifth of observed dates for test and the preceding fifth for validation, rounded down to whole days. In the default run, January 1–10 is training, January 11–12 is validation and January 13–14 is test. A random split would mix earlier and later days and would answer a different question.
3. **Choose features available before the impression outcome.** The label is removed from the model inputs. I derive hour and weekday from the timestamp, then encode the other values as categories. The pipeline doesn’t use raw record IDs, device IDs, IP addresses, future click totals or any field that depends on the outcome.
4. **Start with a constant.** Every example receives the training click rate. This gives me a benchmark before asking if any particular feature or model adds value.
5. **Fit two learned models.** Logistic regression applies additive changes in log odds based on one-hot encoded features. Boosted trees use a sequence of small trees that can learn interactions such as a placement behaving differently across devices. Encoders learn their categories from training data only; the pipelines handle unseen values at inference time.
6. **Select before testing.** Log loss is the selection metric. The validation set picks the model family, and the test set measures how that decision holds up. The test table includes all models for transparency and doesn’t change the selected winner.
7. **Check more than one number.** `metrics.json` records partition dates and rates. The comparison CSV includes proper probability scores and ranking metrics. The calibration chart compares observed click rates with predicted probabilities in equal-frequency score bins, with fewer effective bins when predictions tie.

| Metric | What it tells me |
| --- | --- |
| Log loss | How far predicted probabilities are from observed outcomes. A wrong, confident prediction is penalized heavily. Lower is better. |
| Brier score | Mean squared error of click probabilities. Lower is better. |
| ROC AUC | How well the model orders clicks above non-clicks overall. A constant tie scores 0.5. |
| Average precision | How concentrated actual clicks are among higher-ranked rows. Compare it with the click rate. |
| Top-decile lift | Observed CTR in the highest scoring 10%, divided by overall split CTR. Ties among nonconstant scores use stable input order. The constant baseline is 1.0× by construction. |

## Run on actual Avazu impressions

Get the **labeled** `train.gz` from the [Avazu Kaggle competition](https://www.kaggle.com/competitions/avazu-ctr-prediction/data) after accepting its terms. Save it locally under the ignored `data/` directory. The official competition test file does not provide the labels needed for this evaluation.

```bash
python train.py --avazu data/train.gz --per-day 12000 --output local-output/avazu
```

The loader projects only the required columns and reads 200,000 rows at a time. It assigns each row a random priority and retains at most the lowest 12,000 priorities per UTC day over the entire scan. This produces a bounded random sample per day while preserving dates for the later split. A daily cap can change how much high- and low-traffic days contribute to the pooled score. The competition data’s collection and sampling process also matters when interpreting probability calibration. The original download is large and the loader still scans the whole file even though the sampled run is much smaller. No competition data is shipped in this repository.

## Interview walkthrough

> “I started with the simplest prediction possible, the training click rate. Then I used earlier dates to train, a middle window to choose a model, and the newest dates to test the decision. The trees won validation, but logistic regression edged them on test log loss. That taught me how important it is to check whether a model win holds up across time.”

| If asked | What to explain |
| --- | --- |
| Why not accuracy? | With 7.73% test CTR, always predicting ‘no click’ is more than 92% accurate and cannot identify which impressions are most likely to get a click. |
| What does the calibration chart show? | If the model assigns a group an average probability of 10%, around 10% of those people should click if that group is well calibrated. |
| Would you ship the trees? | I’d first compare both models on several rolling holdouts and measure latency and calibration. A production experiment would track business and user outcomes alongside offline scores. |
| Is this the original Emory project? | This is an independent implementation inspired by the same kind of problem. The included results come from the synthetic run. |

**Make it yours.** Rerun with `--seed 43 --output local-output/seed-43`, write down whether the same model wins, and describe how you’d evaluate that stability with several chronological windows. The initial implementation and documentation were prepared with AI assistance. Be specific about the parts you reran, inspected and changed.
