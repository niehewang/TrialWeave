# Sources and dependencies

The code operates on supplied arrays. No script here fetches data or model parameters. Obtain the listed materials from their providers under the applicable terms. Keep the source recordings, speaker identifiers, derived embeddings and model parameters separate from software intended for onward distribution. A public download address does not determine redistribution rights.

## Optional speech dependencies

The score-only interface and tests need only the two packages in `requirements.txt`. The acoustic feature and training stages used CPython 3.10, NumPy 2.2.6 and SciPy 1.15.1 with the following additional versions.

| Component | Version | Purpose |
|---|---|---|
| [SoundFile](https://pypi.org/project/soundfile/) | 0.13.1 | Audio decoding |
| [PyArrow](https://arrow.apache.org/docs/python/) | 18.1.0 | Reading Parquet audio containers |
| [kaldi-native-fbank](https://pypi.org/project/kaldi-native-fbank/) | 1.21.2 | Acoustic features |
| [ONNX Runtime](https://onnxruntime.ai/) | 1.20.1 | CPU inference |
| [PyTorch](https://pytorch.org/) | 2.5.1+cu121 | Residual-head fitting and evaluation on CPU |

The PyTorch build identifier records the installed distribution. The experiment did not use GPU execution. Different builds, numerical libraries, batching and solver tolerances can change low-order digits. Recheck all witnesses and report boundary cases. For optional feature checks, `python -B src/frontend.py` uses synthetic waveforms and the acoustic dependencies. No encoder weights are needed for that command.

## Speech corpora

| Corpus and provider | Source used |
|---|---|
| [LibriSpeech](https://www.openslr.org/12/) | train-clean-100 and test-clean archives |
| [Google Speech Commands](https://huggingface.co/datasets/google/speech_commands/tree/a751309c0fd613e8a5d30d77900f30e8b42bc2da/v0.02) | Version 0.02 test Parquet, revision pinned in the link |
| [AISHELL-1](https://www.openslr.org/33/) | [Speaker archives](https://huggingface.co/datasets/AISHELL/AISHELL-1/tree/bbe295d530192a4cd41644b711c9aecd087df653/data_aishell/wav) |
| [VCTK 0.92](https://doi.org/10.7488/ds/2645) | [Third-party Parquet packaging](https://huggingface.co/datasets/thelarryproject/vctk/tree/0492fa00cf72afb16e753e95d0ec3439eebb07a6/train), both microphones |

Archive and model SHA-256 values below identify the upstream bytes used for these files. For the speaker and microphone containers, the revisions above and selection instructions in [PROTOCOL.md](PROTOCOL.md) identify the source subsets.

```text
d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2  train-clean-100.tar.gz
39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23  test-clean.tar.gz
6446af16af8ef28423c57aac7ec0faf091905e2580afcaca5e7733188b6ee85a  test-00000-of-00001.parquet
9fea6516d7ad6bf0a76c7689f5a49b65d330fad6dde96c91bb4435ffbfe056a1  voxceleb_resnet34.onnx
f901ae3571912bad4e11e157744cb8b7d77a0b46923b83c410bdbb6c77d69736  voxceleb_ECAPA512.onnx
b50810498b5bcf5773d086f6993d344476bd0c88b566a41e8d801aaf8461efad  voxceleb_CAM++.onnx
```

## Encoders

Use the VoxCeleb ONNX models in the [WeSpeaker pretrained model list](https://github.com/wenet-e2e/wespeaker/blob/master/docs/pretrained.md) and compare the file digests. The ordered encoders are [ResNet34](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34), [ECAPA-TDNN512](https://huggingface.co/Wespeaker/wespeaker-voxceleb-ecapa-tdnn512), and [CAM++](https://huggingface.co/Wespeaker/wespeaker-voxceleb-campplus). The [inference example](https://github.com/wenet-e2e/wespeaker/blob/master/wespeaker/bin/infer_onnx.py) describes the input feature convention.

## Method references

- Matějka et al. describe symmetric normalization and its two adaptive variants in [equations 5–8](https://www.isca-archive.org/interspeech_2017/matejka17_interspeech.pdf#page=2).
- Guan et al. give [sample correlation](https://proceedings.neurips.cc/paper_files/paper/2022/file/ed189de2611f200bd4c2ab30c576e99e-Paper-Conference.pdf) and [a verification setting with reference images](https://doi.org/10.1007/s11263-024-02254-w). This package uses continuous speech responses.
- Li et al. describe the [ModelDiff decision-distance vector](https://doi.org/10.1145/3460319.3464816).
- Maho, Furon and Le Merrer describe fingerprinting classifiers with benign inputs. The local vote follows their [unannotated variant](https://arxiv.org/pdf/2208.03169#page=9).
- Zhang et al. describe POSTER in *Rotation, Scale, and Translation Resilient Black-Box Fingerprinting for Intellectual Property Protection of EaaS Models*. The response-profile adaptation fixes the scale to one.
- Statistical controls follow [linear CKA](https://proceedings.mlr.press/v97/kornblith19a.html), [representational similarity analysis](https://doi.org/10.3389/neuro.06.004.2008), and [distance correlation](https://doi.org/10.1214/009053607000000505).
- Godinot et al. distinguish [query choice, representation and detection](https://doi.org/10.1609/aaai.v39i16.33848). This distinction matters when interpreting fixed-query comparisons.

The implementations in this package are score-level adaptations. The citations identify the sources of the ideas. No third-party library, pretrained model, dataset or license grant for those assets is bundled here.
