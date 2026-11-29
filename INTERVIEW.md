# Interview walkthrough


> “I started with the simplest prediction possible, the training click rate. Then I used earlier dates to train, a middle window to choose a model, and the newest dates to test the decision. The trees won validation, but logistic regression edged them on test log loss. That taught me how important it is to check whether a model win holds up across time.”

| If asked | What to explain |
| --- | --- |
| Why not accuracy? | With 7.73% test CTR, always predicting ‘no click’ is more than 92% accurate and cannot identify which impressions are most likely to get a click. |
| What does the calibration chart show? | If the model assigns a group an average probability of 10%, around 10% of those people should click if that group is well calibrated. |
| Would you ship the trees? | I’d first compare both models on several rolling holdouts and measure latency and calibration. A production experiment would track business and user outcomes alongside offline scores. |
| Is this the original Emory project? | This is an independent implementation inspired by the same kind of problem. The included results come from the synthetic run. |

**Make it yours.** Rerun with `--seed 43 --output local-output/seed-43`, write down whether the same model wins, and describe how you’d evaluate that stability with several chronological windows. The initial implementation and documentation were prepared with AI assistance. Be specific about the parts you reran, inspected and changed.
