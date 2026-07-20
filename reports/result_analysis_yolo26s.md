# Result Analysis

## Overall Performance Comparison

To evaluate the efficacy of the class-balanced loss re-weighting strategy, we compared the overall validation metrics of the long-tail model against the baseline model. 

| Model | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: |
| **Baseline** | 0.748 | 0.270 |
| **Long-Tail (Class-Balanced Loss)** | 0.752 (+0.004) | 0.277 (+0.007) |

The integration of class-balanced loss yielded a marginal improvement in overall model performance. The mean Average Precision at IoU threshold 0.5 ($\text{mAP}_{50}$) increased by 0.4 percentage points (pp) from 0.748 to 0.752. A slightly higher gain of 0.7 pp was observed in $\text{mAP}_{50-95}$, which rose from 0.270 to 0.277. These overall metrics indicate that while the re-weighting scheme does not degrade global performance, its macro-level impact remains modest.

## Per-Class Performance and Re-weighting Analysis

The dataset exhibits a severe long-tail distribution with instance counts spanning across several orders of magnitude: `car` (23,275), `motorcycle` (5,348), `person` (3,363), and `hov` (1,345). Under the class-balanced loss formulation, loss weights were inversely adjusted relative to class frequencies, resulting in the following scaling factors: `hov` (1.273), `person` (0.936), `motorcycle` (0.899), and `car` (0.892).

An analysis of the per-class $\text{mAP}_{50}$ transitions reveals that the rarest classes did not uniformly experience the highest performance gains:

*   **`car` (23,275 instances, weight 0.892):** Performance remained virtually stagnant, shifting from 0.934 to 0.935 (+0.1 pp). Despite receiving a lower loss weight, the dominant class's representations were preserved.
*   **`motorcycle` (5,348 instances, weight 0.899):** This class demonstrated the largest absolute improvement, rising from 0.718 to 0.732 (+1.4 pp). 
*   **`person` (3,363 instances, weight 0.936):** Performance degraded slightly, falling from 0.451 to 0.446 (-0.5 pp), despite receiving a higher loss weight than both `car` and `motorcycle`.
*   **`hov` (1,345 instances, weight 1.273):** The rarest class in the dataset exhibited an improvement from 0.889 to 0.897 (+0.8 pp).

Contrary to expectations, the rarest class (`hov`) did not achieve the most significant performance boost; that distinction belonged to the second-most frequent class (`motorcycle`). Furthermore, the performance drop in the `person` class demonstrates that simply increasing the loss weight of an underrepresented class does not guarantee a positive margin, as it can occasionally exacerbate training instability or cause negative transfer effects when optimization resources are redistributed.

## Methodological Caveats and Statistical Significance

It is critical to interpret these results with caution. The reported metrics are derived from a single training run of each model, meaning the observed variations lie within the expected margin of stochastic variance. The performance deltas—such as the 0.4 pp increase in overall $\text{mAP}_{50}$ or the sub-percentage point fluctuations in the `person` and `hov` classes—could easily be attributed to random seed initialization, stochastic gradient descent (SGD) batch sequencing, or hardware non-determinism rather than a systemic benefit of the class-balanced loss. To establish statistical significance and verify whether the observed gains are robust, a multi-run evaluation protocol involving at least 3 to 5 independent runs with different random seeds is required to compute standard deviations and perform hypothesis testing.