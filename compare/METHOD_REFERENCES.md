# Published comparison models

SAGE-CD retains eleven published architectures representing early fusion, Siamese convolution, nested decoding, spatial–spectral cooperation, transformers, optical-flow fusion and state-space modeling. The registry is lazy: importing `compare` does not import the optional Mamba backend.

## Evaluation scope

These are multispectral, scratch-trained **architecture comparisons under one project protocol**, not reproductions of each paper's pretrained or individually tuned accuracy. The common final protocol uses the original random patch lists, the same explicit observation mask, six Sentinel-2 bands before and after the event, one susceptibility channel, masked BCE, training-only prior dropout, validation unique-pixel IoU selection and a fixed probability threshold of 0.5. The exact frozen settings are in `configs/`; source provenance metadata is not a training configuration. Overlapping patch probabilities are averaged before thresholding and each covered event pixel is scored once. The random overlapping split does not establish independent geographic generalization.

For paired-stream architectures, 13-channel input `[before(6), after(6), P(1)]` is repacked into two seven-channel streams `[before, P]` and `[after, P]`. FC-EF concatenates those streams, so its native early-fusion input has 14 channels. DMLCDNet instead receives its two six-band streams plus a separate one-band auxiliary branch. A 12-channel optical-only interface remains available for controlled experiments. Static susceptibility is a dataset adaptation; it was not proposed by the original RGB change-detection methods.

## Retained methods

| Registry key | Published method | Formal publication | Reference |
|---|---|---|---|
| `fc_ef` | FC-EF | ICIP, 2018 | [10.1109/ICIP.2018.8451652](https://doi.org/10.1109/ICIP.2018.8451652) |
| `fc_siam_conc` | FC-Siam-conc | ICIP, 2018 | [10.1109/ICIP.2018.8451652](https://doi.org/10.1109/ICIP.2018.8451652) |
| `fc_siam_diff` | FC-Siam-diff | ICIP, 2018 | [10.1109/ICIP.2018.8451652](https://doi.org/10.1109/ICIP.2018.8451652) |
| `snunet_cd` | SNUNet-CD | IEEE GRSL, 2022 | [10.1109/LGRS.2021.3056416](https://doi.org/10.1109/LGRS.2021.3056416) |
| `bit` | BIT | IEEE TGRS, 2022 | [10.1109/TGRS.2021.3095166](https://doi.org/10.1109/TGRS.2021.3095166) |
| `ussfcnet` | USSFC-Net | IEEE TGRS, 2023 | [10.1109/TGRS.2023.3261273](https://doi.org/10.1109/TGRS.2023.3261273) |
| `cfnet` | CFNet (common-loss architecture) | IEEE JSTARS, 2025 | [10.1109/jstars.2025.3574173](https://doi.org/10.1109/jstars.2025.3574173) |
| `changevit` | ChangeViT-S (scratch) | Pattern Recognition, 2026 | [10.1016/j.patcog.2025.112539](https://doi.org/10.1016/j.patcog.2025.112539) |
| `smow_net` | SMOW-Net | Pattern Recognition, 2026 | [10.1016/j.patcog.2026.113855](https://doi.org/10.1016/j.patcog.2026.113855) |
| `dmlcdnet` | DMLCDNet | JAG, 2026 | [10.1016/j.jag.2026.105116](https://doi.org/10.1016/j.jag.2026.105116) |
| `cdmamba` | CDMamba | IEEE TGRS, 2025 | [10.1109/TGRS.2025.3545012](https://doi.org/10.1109/TGRS.2025.3545012) |

SNUNet-CD and BIT use their final 2022 volume years, although their DOI strings and early-access dates contain 2021. ChangeViT uses the formal 2026 issue year; its repository uses the earlier acceptance year. Machine-readable bibliographic records are in [models.json](models.json), and BibTeX is in [baselines.bib](baselines.bib).

## Architecture and adaptation boundaries

- **FC-EF / FC-Siam-conc / FC-Siam-diff:** retain author widths 16/32/64/128, dropout, BatchNorm, transposed convolutions and the original fusion topology. Remove only parameter-free LogSoftmax and expose `z_changed - z_background`. Its sigmoid equals the original binary softmax probability.
- **SNUNet-CD:** retain fixed-width `SNUNet_ECAM`, nested residual blocks, dense decoder, transposed convolutions and ECAM. Unwrap the original output tuple and expose the equivalent two-logit difference. Pad/crop only outside the network for nonstandard dimensions.
- **BIT:** retain ResNet18-S4, four semantic tokens, encoder depth 1, decoder depth 8 and decoder head dimension 8. Expand the first convolution to six/seven bands, disable pretrained downloads and remove only unused layer4/classification parameters. Package and reshape compatibility changes preserve the active graph.
- **USSFC-Net:** retain ratio 0.5, MSDConv, CMConv, SSFC, Siamese differences and the decoder. Use a device-aware nonpersistent boolean mask and expose the existing one-class head before sigmoid. No substituted lightweight block is introduced.
- **CFNet:** retain EfficientNet-B5 four-stage features, both content decoders, cosine Focuser and four temporal Conv3d fusion stages. The native MSE/content-constraint training recipe and `tanh(z) > 0.5` decision are replaced by the common masked BCE/logit interface. This is an explicit loss/output adaptation, **not probability or decision equivalence**. Only discarded CBAM outputs and an unindexed fifth fusion stage are removed.
- **ChangeViT-S:** retain 12 ViT blocks, width 384, six attention heads, patch size 16, ResNet detail capture, feature injectors and the temporal decoder. Both ViT and detail capture train from scratch; no DINOv2, DeiT or ImageNet checkpoint is downloaded. Preserve the existing classifier pre-sigmoid head, use the fixed pure-PyTorch attention implementation and remove only unused ResNet classification paths. The unused mask token remains a frozen compatibility parameter. This comparison does not reproduce the paper's DINOv2-pretrained setting.
- **SMOW-Net:** retain the full author ResNet18-derived decomposed 3D backbone, spatiotemporal multiscale fusion, optical-flow warping and transformer. Expand only the native input stem, initialize from scratch, expose pre-sigmoid logits and derive warping interpolation size from the actual features. This equals the author's fixed size on 256×256 inputs; the lightweight SMOW variant is not included.
- **DMLCDNet:** retain the real `mamba_ssm.Mamba` architecture and CUDA selective scan. Register the auxiliary projection in `__init__` so its weights are optimized and saved, omit only the unused optical-only auxiliary attention, and bound windows for narrow nonstandard inputs. The 256×256 active graph is preserved. The supplied susceptibility branch does not reproduce unavailable deformation/topographic sensor modalities from the paper.
- **CDMamba:** retain the author AGLGF stage-2 configuration: initial filters 16; down blocks `(1,2,2,4)`; up blocks `(1,1,1)`; bidirectional local/global branches; original local query and convolution recipe; SRCM upsampling; ReLU Mamba activation; absolute difference applied later. Remove only dormant stages 3/4 and nonused residual scales. The missing Vim no-output-projection entry point is implemented with the original projection/convolution/gating formula and the genuine official `selective_scan_fn` CUDA operation. No surrogate state-space block is used.

Adapters in `compare/deep_learning` preserve the module attributes and state-dict key names used by the corresponding checkpoints. Standard 256×256 dataset tiles require no spatial adaptation. The factory does not change published widths.

## Optional CUDA backend

Nine architectures support CPU forward inference. DMLCDNet and CDMamba explicitly require CUDA inputs and the genuine compiled `mamba_ssm` selective-scan extension; they have no CPU approximation or fallback. CDMamba additionally requires `monai==1.3.0` and `einops`. Install an extension build compatible with your Python, PyTorch and CUDA versions; see [environment setup](../docs/environment.md). Importing the registry or running SAGE-CD alone does not require either optional backend.

Core comparison dependencies are `torch`, `torchvision`, `numpy`, `Pillow` and `einops`. ChangeViT uses the fixed PyTorch attention path and does not require xFormers. All models disable implicit pretrained downloads.

## Pinned source and license scope

Runtime files are listed with SHA256 in `third_party/RELEASE_MANIFEST.json`. The original `SOURCE.json` records and copyright/license notices are retained. Provenance records may describe upstream source files that are intentionally not duplicated in this runtime-only release. Raw upstream snapshots, historical backend verification logs, build artifacts, tests and unused model variants are excluded.

| Source package | Pinned upstream commit | License / supplied use terms |
|---|---|---|
| `fc_cd` | [`4dd83231f253`](https://github.com/rcdaudt/fully_convolutional_change_detection/tree/4dd83231f25319a7ebb16cbfa9912541ceabac9a) | No explicit license grant supplied |
| `snunet_cd` | [`aed3f1833f3d`](https://github.com/likyoo/Siam-NestedUNet/tree/aed3f1833f3d9d3eccba8c894fd097f358b5329e) | MIT |
| `bit_cd` | [`adcd7aea6f23`](https://github.com/justchenhao/BIT_CD/tree/adcd7aea6f234586ffffdd4e9959404f96271711) | Noncommercial research use only |
| `ussfcnet` | [`49ee4308ad6e`](https://github.com/SUST-reynole/USSFC-Net/tree/49ee4308ad6eb846390af231ae75140b0b93a9e1) | No explicit software license supplied |
| `cfnet` | [`54acadab23b9`](https://github.com/wifiBlack/CFNet/tree/54acadab23b9d9395ec6814386c2d4a1253eac5a) | Apache-2.0 |
| `changevit` | [`165422b341a5`](https://github.com/zhuduowang/ChangeViT/tree/165422b341a52b3d30c18696667900d4c9c01482) | CC BY-NC-SA 4.0; embedded DINOv2 portions retain Apache-2.0 |
| `smow_net` | [`dac94bb52beb`](https://github.com/ChundeLiao/SMOW-Net/tree/dac94bb52bebbd513bec018ce45265e28f7ee90f) | Noncommercial research use only |
| `dmlcdnet` | [`ca8d89379cc6`](https://github.com/Trifurs/DMLCDNet/tree/ca8d89379cc671f32c6ab3d6c2ee47e434054cc1) | MIT; Mamba notices retained separately |
| `cdmamba` | [`bc07c72cee78`](https://github.com/zmoka-zht/CDMamba/tree/bc07c72cee78bfe51f7ae39c84faded8f349537c) | README declares Apache-2.0, but author LICENSE file is missing; Mamba Apache-2.0 retained separately |

No project-level license overrides third-party terms, and no missing license grant is invented. The corresponding notice files are retained next to the runtime code. The BIT and CDMamba README declarations are excerpted verbatim in their `UPSTREAM_TERMS.md` files.

## References

- Rodrigo Caye Daudt et al. Fully Convolutional Siamese Networks for Change Detection. *2018 25th IEEE International Conference on Image Processing (ICIP)* (2018). [10.1109/ICIP.2018.8451652](https://doi.org/10.1109/ICIP.2018.8451652).
- Sheng Fang et al. SNUNet-CD: A Densely Connected Siamese Network for Change Detection of VHR Images. *IEEE Geoscience and Remote Sensing Letters* (2022). [10.1109/LGRS.2021.3056416](https://doi.org/10.1109/LGRS.2021.3056416).
- Hao Chen et al. Remote Sensing Image Change Detection With Transformers. *IEEE Transactions on Geoscience and Remote Sensing* (2022). [10.1109/TGRS.2021.3095166](https://doi.org/10.1109/TGRS.2021.3095166).
- Tao Lei et al. Ultralightweight Spatial–Spectral Feature Cooperation Network for Change Detection in Remote Sensing Images. *IEEE Transactions on Geoscience and Remote Sensing* (2023). [10.1109/TGRS.2023.3261273](https://doi.org/10.1109/TGRS.2023.3261273).
- Fan Wu et al. CFNet: Optimizing Remote Sensing Change Detection Through Content-Aware Enhancement. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing* (2025). [10.1109/jstars.2025.3574173](https://doi.org/10.1109/jstars.2025.3574173).
- Duowang Zhu et al. ChangeViT: Unleashing plain vision transformers for change detection in remote sensing images. *Pattern Recognition* (2026). [10.1016/j.patcog.2025.112539](https://doi.org/10.1016/j.patcog.2025.112539).
- Chunde Liao et al. Remote sensing change detection via spatiotemporal multi-scale fusion and optical flow warping. *Pattern Recognition* (2026). [10.1016/j.patcog.2026.113855](https://doi.org/10.1016/j.patcog.2026.113855).
- Bo Liu et al. Enhancing Sentinel-2 landslide change detection by integrating multispectral, deformation, and topographic information. *International Journal of Applied Earth Observation and Geoinformation* (2026). [10.1016/j.jag.2026.105116](https://doi.org/10.1016/j.jag.2026.105116).
- Haotian Zhang et al. CDMamba: Incorporating Local Clues Into Mamba for Remote Sensing Image Binary Change Detection. *IEEE Transactions on Geoscience and Remote Sensing* (2025). [10.1109/TGRS.2025.3545012](https://doi.org/10.1109/TGRS.2025.3545012).
