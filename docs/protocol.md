# Training and evaluation protocol

The reported historical experiments used the common settings below for the main model, published comparisons, structural deletions, and prior controls. New default builds still split patches within each event and use a nonoverlapping crop grid. Results under that split measure within-event performance. [Current dataset preparation](../tools/data_preparation/README.md#crop-and-package-aligned-training-inputs)

| Item | Setting |
|---|---|
| Data | Random overlapping patches within each event, `splits/joint`; train 903 / val 193 / test 198 |
| Seeds | 42 / 123 / 2026 / 3407 / 777; all reported |
| Input | 6 optical bands per date and 1 P slot; neutral retains 13 slots without observed P values |
| Optical normalization | Min–max within the valid domain of each patch, band and date; constant valid bands are set to 0.5 |
| Prior | Preserve the original relative scale; neutral uses the fixed training mean 0.27659374797433367; invalid pixels are set to 0 |
| Training replacement | Replace the model-input P with neutral for each training sample with probability 0.25; no random replacement during val/test |
| Loss | Masked BCE; `bce_weight=1`, `pos_weight=1`; exclude label=−100 or valid=false |
| Batch / workers | 8 / 8; pinned memory, prefetch_factor=2, persistent_workers=false |
| Budget / early stopping | At most 400 epochs; min_epochs=50; patience=20; min_delta=1e−4 |
| Optimizer | CUDA fused AdamW; lr=1e−4, wd=1e−4; no weight decay for bias or ndim≤1 parameters; gradient clipping at 1 |
| Schedule | 5-epoch linear warmup; plateau scheduling to maximize val IoU; factor=0.5, patience=8, cooldown=1, absolute threshold=1e−4, min_lr=1e−6 |
| Training precision | BF16 autocast; FP32 parameters/optimizer; no GradScaler |
| Validation / test | FP32 forward pass with TF32 allowed; matmul high; cuDNN benchmark=false |
| Checkpoint selection | Strict maximum val unique-pixel IoU; tracked separately from the min_delta improvement used for early stopping |
| Threshold | Sigmoid probability≥0.5; fixed without a threshold search |
| Overlap | Average probabilities at the same geographic pixel within each event, then threshold; score each geographic pixel once |

## Model and control conditions

SAGE-CD comprises JDR (joint difference representation), OAGI (optical affinity graph inference) and LRBP (local susceptibility basis potentials). Four finite graph updates do not constitute an exact energy solution; P is not a calibrated occurrence probability.

Each structural deletion is trained independently. Differences against individual deletions cannot be added together as module attribution:

| Condition | Deletion scope | Allocated parameters |
|---|---|---:|
| Full SAGE-CD | — | 5,012,608 |
| deleteJDR | Remove the local common-regression branch; retain the ordinary temporal backbone | 4,795,660 |
| deleteOAGI | Disable the graph and its dependent precision/edge paths; retain the LRBP unary path | 5,011,719 |
| deleteLRBP | Remove the LRBP module | 5,008,911 |

Deleting OAGI retains 1320 allocated but structurally inactive parameters for paired initialization. The deletion conditions are not fully matched in capacity and do not constitute independent functional switches.

The neutral and shuffled conditions are also retrained independently. Neutral uses the fixed training mean within the common valid domain. Shuffled applies a deterministic value-preserving bijection only within each patch's common valid domain, preserving the P distribution while changing spatial positions. These controls differ from inference-time input interventions using the same weights. See the [comparison method notes](../compare/METHOD_REFERENCES.md) for input repacking and common-loss adaptations.

## Statistical support and limitations

The evaluation domain is the union of unique valid pixels covered by the selected split's patches, rather than a full-scene census. Metrics are computed separately for each seed and then summarized by the arithmetic mean and sample SD across five seeds. Seeds represent optimization repeats, not independent event repeats. Foreground IoU, foreground/background two-class mIoU and equally weighted macro IoU across the six events are reported separately.

Susceptibility stratification reads the original observed P after prediction and uses the same bin edges for every exposure condition: 0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, with the final bin including 1; low-P is defined as P<0.1. FP/FPR for empty-foreground patches use patch observations, counting overlapping pixels repeatedly. They are not geographic unique-pixel or natural full-scene false-positive rates.

Data integrity checks verify actual file hashes and split membership. The patches were filtered by label proportion, and the random split contains spatial overlap across subsets. Deduplication within a split does not remove dependence across splits. The current scores do not establish independent geographic generalization or directly represent full-scene false-positive performance under natural background prevalence.

## Inference on new rasters

Inputs are aligned to the same grid and CRS: two dates of six-band UInt8 imagery, Float32 relative P and a UInt8 0/1 valid mask. Band order is B2/B3/B4/B8/B11/B12. Optical inputs follow the patch-level normalization described above. Training patches are 256×256, and inference uses a maximum sliding-window stride of 96; both ends are anchored to cover boundaries, with replicated context for images smaller than 256.

Probability GeoTIFFs use NoData=−9999; binary GeoTIFFs use NoData=255. Deployment of an observed condition requires P. Only a condition trained with neutral exposure may omit observed P; replacing the input alone does not constitute an independently retrained neutral control.
