# Which handwritten digits need a second look?

A classifier can be wrong even when it assigns a high score. This experiment trains a logistic regression model on 8 × 8 images of handwritten digits and tests whether routing uncertain predictions to a reviewer catches most errors.

**The model made 15 errors on 360 test images. A score threshold flagged 41 images, including 14 of those errors.** A reviewer would also have to check 27 correct predictions.

![Three test examples. A 5 was correctly accepted. A 1 misread as 8 was flagged. An 8 misread as 1 was accepted.](results/examples.svg)

The heat maps show the first example of each outcome in the [prediction log](results/predictions.csv). Each square is one input feature. Brighter squares contain more handwriting.

## Results

| Measure | Test result |
| --- | ---: |
| Most frequent class baseline | 10.00% accuracy |
| Logistic regression, all 360 images | 95.83% accuracy |
| Macro F1 across ten digits | 0.9577 |
| Images sent to review | 41 / 360 (11.39%) |
| Errors sent to review | 14 / 15 (93.33%) |
| Accuracy within the 319 accepted predictions | 318 / 319 (99.69%) |

The last row covers a smaller, easier subset. The experiment makes no assumption about whether a human would correct the remaining predictions.

## Design

1. Split the 1,797 samples by class into 1,077 training, 360 validation and 360 test images with random seed 42.
2. Fit a standardizer and logistic regression on the training split only. Train a most-frequent-class baseline on the same split.
3. Use the largest predicted class probability as the score. Set the threshold at the lower tenth percentile of validation scores, using the higher observed value when the quantile falls between observations.
4. Flag test scores below the threshold of approximately 0.8412. A tie stays in the accepted set. The share of images flagged can change from validation to test.

## Reproduce the run

Tested with Python 3.12. Use a virtual environment and run the following from the repository root.

```sh
python -m pip install -r requirements.txt
python evaluate.py
python plot_examples.py
python -m unittest -v
```

The data ships with scikit-learn. The experiment runs offline after installation. The [metrics file](results/metrics.json) includes the threshold, counts and a confusion matrix with true digits in rows and predicted digits in columns. The [CSV](results/predictions.csv) records every test prediction, including the original dataset index.

## Where the rule fails

Sample 1553 is an 8 predicted as a 1 with a score of 0.908. The threshold accepted that prediction. The score is a model output and has not been calibrated as a probability of correctness. The split is by image, so writers may appear in multiple splits. A deployment study would need independent writers and a separate review of high-confidence errors.

## Data credit

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This experiment splits the subset distributed with scikit-learn, which comes from the original UCI test data. The chart recolors selected examples and adds model predictions.
