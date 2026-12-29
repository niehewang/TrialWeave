# Running the speech experiments

Use the [source list](SOURCES.md) to obtain the inputs independently. The programs read local files. Their output directories must be outside the checkout, and each output must be new.

## Software

The numerical path needs only the pinned NumPy and SciPy packages. For feature extraction and residual training use Python 3.10 and install

```sh
python -m pip install -r configs/speech.txt
python -B src/frontend.py
```

The PyTorch requirement pins the upstream version. [Sources](SOURCES.md) records the exact build used with CPU computation. Platform-specific wheels and BLAS libraries can change low-order digits. Use a single CPU thread per numerical library for evaluation. The encoder interface sets three intra-operator threads. On a POSIX shell the following settings limit common numerical libraries.

```sh
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

## Local inputs

Create a sibling directory called `speech-inputs` and place the original files directly in it. Preserve their names. The [source configuration](../configs/sources.json) has 16 named SHA-256 digests plus an ordered array for the 40 input archives numbered 2 through 41.

| Input | Files |
|---|---|
| LibriSpeech | `train-clean-100.tar.gz`, `test-clean.tar.gz` |
| Speech Commands 0.02 | `test-00000-of-00001.parquet` |
| AISHELL-1 | `S0002.tar.gz` through `S0041.tar.gz` |
| VCTK 0.92 | `train-00000-of-00022.parquet` and the corresponding shards 1–4 and 6–10 |
| WeSpeaker | `voxceleb_resnet34.onnx`, `voxceleb_ECAPA512.onnx`, `voxceleb_CAM++.onnx` |

Run the first command for input verification alone. The second repeats verification, decodes and checks the crops, constructs the bandwidth controls and writes three local NumPy archives. The third trains and evaluates the residual heads and writes aggregate JSON.

```sh
python -B experiments/build_features.py ../speech-inputs ../speech-embeddings --verify-only
python -B experiments/build_features.py ../speech-inputs ../speech-embeddings
python -B experiments/evaluate.py ../speech-embeddings ../speech-summary.json
```

Each feature archive contains 7,904 rows, including derived audio paths. Treat every row as sensitive. Use the specified file revisions, including the Parquet containers. A repackaged recording can differ in identity, byte digest and ordering despite sounding identical. If the source digests differ, resolve the mismatch before comparing measurements.

## What is computed

For each encoder the driver trains four banks of 24 heads. Each bank contains eight registered heads, eight independent evaluation controls and eight controls reserved for calibration. The heads are shared across both residual strengths. See [the protocol](PROTOCOL.md) for the full sampling design and numerical conventions.

The evaluation crosses both strengths with 16 and 25 scalar responses per service. A condition includes 9,216 member and 9,216 nonmember observations, with repeated models and speakers. It computes the following quantities.

- Counts for verified interval decisions, 16 ranking methods with three calibration/readout rules, the residual ball and two absolute-residual rules.
- True exclusions and omissions where the decision rule retains a candidate set. For the absolute top-score rule this field counts all unselected true candidates.
- The mean of the correct member singleton rate and the complete nonmember rejection rate. The endpoints of `paired_percentiles` use 2,000 shared, stratified draws at the 2.5th and 97.5th percentiles.
- Equal error rates for raw, normalized and displayed scores, averaged over the 16 evaluated heads per bank and over encoders and corpora.

All rates are fractions. The paired intervals describe variability for the given encoder and corpus collection. No independence across repeated trials is assumed. An in-domain exclusion of the generating candidate stops the interval evaluation for investigation.

The full run depends on external data and trained representations. The small offline tests validate numerical behavior, channel construction, decision counting and aggregation separately. They do not run the full speech study. The command above does not generate comparative figures, recover past score records or automate every diagnostic.

## Other methods

- `src/sparse_cert.py` supports Boolean observation masks, including rectangular panels, for fixed raw cosines on an ordinary tenth-step display. `src/censor.py` implements one-sided clipping on complete square panels. A combined sparse and clipped solver is outside this interface.
- `src/cover.py` and `src/design.py` provide the proxy-based and candidate-only selectors. `src/extensions.py` contains follow-up conditioning, nested galleries and a shrinkage discriminant head.
- `src/shift.py` provides crossed reference selection and perturbations of the adaptation weights. Model these separately from changes in display precision.

## Software checks

Use `python -B scripts/check.py` to compile the Python files in memory and run the synthetic suite. Use `python -B scripts/release_audit.py` for a strict file manifest check and `python -B scripts/release_audit.py --history` in a complete Git checkout to inspect locally reachable commits and references. Keep an isolated environment and generated artifacts outside the source directory.
