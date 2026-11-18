# Experimental results and interpretation

The results comprise 19 conditions×5 seeds, totaling 95 fixed endpoints. Each condition uses a validation-selected checkpoint, the common training settings and a fixed threshold of 0.5. Overlapping probabilities are averaged before scoring each geographic pixel once within its event. The tables report mean±sample SD across five optimization seeds, in %.

## Complete comparison of published architectures

All models use the observed condition. These results compare adapted architectures on this dataset with a common loss and training from scratch. They do not reproduce the best results of the original papers using their specific training strategies or pretrained weights.

| Model | Unique-pixel IoU | F1 |
|---|---:|---:|
| SAGE-CD | 77.568±0.784 | 87.365±0.498 |
| CDMamba | 75.859±2.293 | 86.257±1.496 |
| SMOW-Net | 74.590±2.248 | 85.431±1.470 |
| SNUNet-CD | 71.022±6.008 | 82.939±4.154 |
| ChangeViT-S | 67.016±1.341 | 80.245±0.964 |
| USSFC-Net | 62.233±0.942 | 76.717±0.716 |
| CFNet | 58.753±2.352 | 73.996±1.877 |
| DMLCDNet | 57.272±0.629 | 72.830±0.509 |
| FC-EF | 51.219±1.558 | 67.730±1.361 |
| FC-Siam-conc | 50.172±1.611 | 66.807±1.447 |
| BIT | 41.659±2.076 | 58.791±2.104 |
| FC-Siam-diff | 41.448±3.608 | 58.532±3.612 |

SAGE-CD has a higher mean IoU than the 11 evaluated published architectures. Its mean difference from CDMamba is +1.709 pp, but it leads in only 3/5 seeds. This does not imply superiority for every seed, metric or event, nor does it establish statistical significance.

## Prior controls and structural deletions

| Condition | Test unique-pixel IoU (%) | SAGE-CD observed minus condition (pp) | Seeds with a positive difference |
|---|---:|---:|---:|
| SAGE-CD observed | 77.568±0.784 | — | — |
| SAGE-CD independently retrained neutral | 76.553±0.873 | +1.015 | 4/5 |
| SAGE-CD independently retrained shuffled | 77.623±1.332 | −0.055 | 2/5 |
| Delete JDR | 76.136±1.364 | +1.432 | 4/5 |
| Delete OAGI | 77.195±1.805 | +0.373 | 3/5 |
| Delete LRBP | 77.080±1.490 | +0.488 | 4/5 |

Observed P provides an average gain of approximately 1 pp over independently retrained neutral, and the mean differences against all three structural deletions are positive. These observations do not establish a large prior benefit or consistent effectiveness of every module. The deletion dependencies are described in the [protocol](protocol.md); their effects are not additive.

Observed does not outperform shuffled input, which preserves the P value distribution. The current evidence therefore does not establish an additional benefit from accurate spatial positions themselves. Shuffle still retains patch-level distribution information, so this result does not imply that susceptibility has no value. Fixed-weight prior differences and independently retrained controls answer different questions.

## Events, low P and statistical limitations

- SAGE-CD's event-macro IoU is 70.269%, versus 69.933% for CDMamba, a mean difference of only 0.336 pp. SAGE-CD has lower mean IoU than CDMamba for Arroscia and Luding.
- In low-P regions (original P<0.1), SAGE-CD's mean IoU is 72.864%, below CDMamba's 74.499%. Relative to its own neutral condition, low-P recall increases by 0.373 pp on average, but only 2 seeds improve, 2 decline and 1 is unchanged.
- n=5 denotes optimization repeats only. Overlapping patches, pixels or seed×event combinations must not be treated as independent geographic repeats; no statistically significant superiority is claimed on that basis.
- Random overlapping patches introduce dependence across splits, and patches were filtered by label proportion. Deduplication within the same split does not remove this dependence. These scores are not evidence of independent geographic generalization or full-scene false-positive performance under natural background prevalence.
- The fixed test set had already been accessed earlier in the study. These results are not a new blind evaluation or a first independent test.

## Metric source tables

The following files contain only the 95 endpoints described above and their summaries, without additional training results:

- [test_summary.csv](test_summary.csv): summaries across seeds for 19 conditions.
- [test_endpoints.csv](test_endpoints.csv): 95 endpoints, selected epochs and checkpoint SHA values.
- [paired_contrasts.csv](paired_contrasts.csv): paired differences and directions across seeds.
- [event_endpoints.csv](event_endpoints.csv): per-event metrics and confusion counts.
- [prior_bins.csv](prior_bins.csv): metrics and support for the seven original-P bins.

## Optional fast inference

Across 15 complete validation endpoints, the original and optional fast paths produce no binary prediction flips. The maximum FP32 valid-domain logit difference is 1.7166e−5, and the maximum probability difference is 2.3842e−7. On RTX5090 with fixed input shapes, B1 forward time is 7.219→6.012 ms and B8 is 14.258→12.890 ms, with essentially unchanged memory usage.

These are forward timings on a single device, excluding I/O; they do not establish training or end-to-end acceleration. The original inference path remains the default. The fast path does not provide separate prior-difference diagnostics.
