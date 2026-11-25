# Supplementary experiments

For dataset preparation, see the [standalone alignment, susceptibility and cropping tools](../tools/data_preparation/README.md).

`run_supplementary.py` creates a frozen, resumable campaign from an explicit
index of existing validation-selected checkpoints. It reuses completed runs
and schedules only missing training conditions. Generated configurations,
source snapshots, probability maps, checkpoints and logs stay in the output
directory, which is excluded from Git.

The current five-seed campaign adds 140 training endpoints:

| Study | Additional conditions | Seeds | Endpoints |
| --- | ---: | ---: | ---: |
| Neutral susceptibility for nine remaining published baselines | 9 | 5 | 45 |
| Missing cells of the JDR/OAGI/LRBP factorial | 4 | 5 | 20 |
| One-factor structural sensitivity | 11 | 5 | 55 |
| Training prior dropout (0, 0.1, 0.5, 0.75) | 4 | 5 | 20 |

Structural sensitivity covers JDR windows 3/7, graph iterations 0/1/2/8,
four-neighbor graphs, 4/12 RBF bases and RBF bandwidths 0.1/0.25. Unchanged
defaults and previously completed single deletions are reused. The zero-step
study remains an explicit training condition; it is not silently replaced by
a differently parameterized deletion checkpoint. When OAGI is disabled, LRBP
retains only its unary route. The optical backbone remains present when JDR's
local common-regression branch is disabled.

The shared training recipe, patch split, loss, optimizer, batch size and
validation selection rule remain unchanged. Sensitivity curves report the
prespecified grid; the test set does not select parameters or thresholds.
Five seeds are optimizer repetitions, not independent geographic samples.
Spatial and cross-event generalization experiments are outside this campaign.

All 235 existing and additional endpoints receive unique-pixel test evidence
exports. The 12 observed-input architectures, each with five seeds, also
receive 23 fixed-weight input conditions (1,380 evaluations). Resource tests
use seed 42 of every architecture at batch sizes 1/2/4/8 and image sizes
256/512/1024 (144 cases). OOM is a recorded resource result. Larger images in a
resource test are synthetic workload shapes, not segmentation-quality tests.
Mechanism exports use all five observed-input SAGE-CD checkpoints.

Twelve additional diagnostic training profiles split the real prepared-patch
workflow into loader wait, host-to-device transfer, forward/loss, backward/clip,
and optimizer stages, followed by validation/mosaicking and temporary checkpoint
serialization. These profiles start from selected weights with a fresh optimizer
and discard their updates; they are timing measurements, not additional accuracy
endpoints or resumed legacy training runs. Explicit synchronization adds overhead
and is reported separately from ordinary training epoch throughput.

The evidence workers retain original 256-pixel inference contexts and
normalization, average overlapping probabilities, then apply threshold 0.5.
They export probability curves, calibration, support-aware connected-component
object proxies, boundary scores, size/shape/spectral strata, and seed
disagreement. Patch-derived components are not asserted to be complete
landslide inventories. Stress tests preserve the original evaluation support;
prior bins always use the original observed susceptibility. These tests
characterize fixed-weight interventions and do not train a model for each
perturbation.

Aligned unfiltered same-region images and exhaustive background labels,
verified original DEM inputs, and independent land-cover/error annotations are
tracked as pending inputs or provenance checks. The runner does not fabricate these data or substitute the
selected patch union for an unfiltered full scene.

```bash
python run_supplementary.py --dry-run --existing-index local/experiment_index.json
python run_supplementary.py --background --existing-index local/experiment_index.json
python run_supplementary.py --status
python run_supplementary.py --follow
python run_supplementary.py --resume /path/to/suite --background
```

The index contains a `runs` array with `key`, `condition`, `model`, `exposure`,
`seed`, `checkpoint`, and `checkpoint_sha256`. It must include all 12 observed
architectures at seeds 42, 123, 2026, 3407 and 777. Legacy checkpoints retain
the existing exact-SHA trust requirement. Native study checkpoints explicitly
record `model.study_options`; unknown checkpoint pickle objects are never
loaded through an unsafe fallback.

Use `--data-root`, `--output-root`, `--trust-manifest`, or the private runtime
path configuration described in the main README to relocate inputs and
outputs. A source snapshot and trust-manifest copy are frozen before launch.
Workers share a single device lock and run sequentially. A failed task is
recorded; independent tasks continue and dependent tasks are marked blocked.
`results_index.json` reports partial results honestly. The status view shows
completed tasks and training endpoints; follow mode additionally streams the
current epoch and batch progress. Ctrl+C in follow mode stops viewing only.
