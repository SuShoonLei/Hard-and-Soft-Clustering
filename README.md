# Clustering

## Run

```bash
python -m pip install numpy scipy matplotlib scikit-learn
python clustering.py
```

Running the script produces `clustering.png`.

## Implementation

K-means is a hand-written assign/update loop using squared Euclidean distance, starting from the fixed rows `X[[119, 99, 3]]`. The GMM uses diagonal covariance and hand-written EM (E-step responsibilities, M-step weights, means, and variances), starting from the same three rows as means, variances of 1, and weights of 1/3. SciPy is used only to evaluate the Gaussian density, and scikit-learn only to load Iris. No built-in clustering routine or optimizer is used. Measurements stay in centimeters and are not centered or rescaled.

## Part 1

| | petal length (cm) | petal width (cm) |
| --- | ---: | ---: |
| mean | 3.7580 | 1.1993 |
| population std (ddof=0) | 1.7594 | 0.7597 |

Starting centers (cm):

| center | petal length | petal width |
| --- | ---: | ---: |
| 0 | 5.0000 | 1.5000 |
| 1 | 4.1000 | 1.3000 |
| 2 | 1.5000 | 0.2000 |

## Part 2

Final centers (cm) and points per cluster:

| center | petal length | petal width | points |
| --- | ---: | ---: | ---: |
| 0 | 5.5958 | 2.0375 | 48 |
| 1 | 4.2692 | 1.3423 | 52 |
| 2 | 1.4620 | 0.2460 | 50 |

Center updates: 5.

| Step | J |
| --- | ---: |
| 0 | 57.880000 |
| 1 | 34.160534 |
| 2 | 31.782610 |
| 3 | 31.642316 |
| 4 | 31.395406 |
| 5 | 31.371359 |

## Part 3

Final mixture weights: 0.3374, 0.3293, 0.3333.

| component | mean length (cm) | mean width (cm) | var length (cm²) | var width (cm²) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.5401 | 2.0256 | 0.3014 | 0.0714 |
| 1 | 4.2562 | 1.3178 | 0.2231 | 0.0350 |
| 2 | 1.4620 | 0.2460 | 0.0296 | 0.0109 |

M-steps: 14.

| Step | Mean log-likelihood |
| --- | ---: |
| 0 | -2.828371 |
| 1 | -1.552363 |
| 2 | -1.280841 |
| 3 | -1.151433 |
| 4 | -1.097864 |
| 5 | -1.092497 |
| 6 | -1.092133 |
| 7 | -1.092039 |
| 8 | -1.091995 |
| 9 | -1.091973 |
| 10 | -1.091962 |
| 11 | -1.091956 |
| 12 | -1.091953 |
| 13 | -1.091952 |
| 14 | -1.091951 |

## Part 4

![clustering](clustering.png)

**Q1.** Each fitted Gaussian sits on one K-means group. The lower-left group (K-means center 1.4620 cm by 0.2460 cm) has a Gaussian at that same mean. Its variances, 0.0296 and 0.0109 cm², are far smaller than the others, so that ellipse is tight and does not meet the other two. The middle group (center 4.2692 cm by 1.3423 cm) has a Gaussian at 4.2562 cm by 1.3178 cm, with variances 0.2231 and 0.0350 cm². The upper-right group (center 5.5958 cm by 2.0375 cm) has a Gaussian at 5.5401 cm by 2.0256 cm. Both of its variances, 0.3014 and 0.0714 cm², are the largest, so that Gaussian is the most spread out. Those two means are 1.2839 cm apart in petal length and 0.7078 cm apart in petal width, close enough that the wider 90% ellipses overlap, while the lower-left ellipse stays separate.

**Q2.** The least-certain observation has petal length 5.1000 cm and petal width 1.6000 cm. Its responsibilities are 0.6595, 0.3405, and 0.0000, in the same order as the fitted means: upper-right, middle, and lower-left. The GMM therefore splits the point between the two longer-petal components, with the leading probability only 0.6595 against 0.3405, and essentially none on the lower-left component. A K-means label would give only one cluster index and hide that split.

**Q3.** K-means J decreased, from 57.880000 to 31.371359. The GMM mean log-likelihood increased, from -2.828371 to -1.091951. J is a sum of squared distances in cm², so lower is better, and it depends only on distances to centers. The mean log-likelihood is an average log probability density under a probabilistic model, so higher is better. They are different quantities on different scales and cannot be compared to choose a winner.

## AI usage

AI chat history: https://claude.ai/share/6c666693-e326-4804-a811-1dafdca5d443