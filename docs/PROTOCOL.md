# Score model and replication protocol

## What is observable

A candidate is a local speaker encoder with an adaptation head. The service exposes one scalar for each enrollment–test pair. The verifier sees the recorded query order, each candidate's five-decimal cosine matrix X and the displayed service matrix Y. It has no access to the service embeddings, reference speakers, normalization statistics, trained head or internal scores. Evaluation uses controlled simulations with recorded speech. The assumptions below are part of the measurement model.

Each row i and column j has an offset and a gain. Their contributions to the predicted unrounded score are

```text
g(i,j) = b[i] + b[n+j]
z(i,j) = a[i] + a[n+j] + X(i,j) g(i,j)
0 <= b <= 500
```

For a known display step h, an ordinary edge requires |z−Y| ≤ h/2. With raw cosine uncertainty δ, require |z−Y| ≤ h/2 + δg. This is an edgewise relaxation. The offsets are unconstrained, and the model need not recover a common physical speaker cohort. An interior fit only establishes consistency with these inequalities. The main condition has h = 0.1 and δ = 0.

Each service uses same-end adaptive symmetric normalization. For each endpoint separately take the 20 highest unrounded cosine scores against 64 speaker centroids, breaking ties by lower cohort index. Compute the population mean μ and standard deviation σ, flooring σ at 0.001. Round the trial cosine to five decimals before subtracting either mean. Average the two standardized scores and round the result to one decimal. This gives each endpoint b = 1/(2σ) and a = −μ/(2σ). The public upper bound 500 follows from the standard-deviation floor. The service simulation uses NumPy rounding. The verifier conservatively admits both neighboring closed intervals at a half-step.

### Why an exclusion can be checked without fitting a model

Take a nonzero integer matrix w with all row sums and all column sums zero. It cancels every offset. Let X₅ = round(100000 X) and Y₁ = round(10 Y). Let c be the list of row and column totals of X₅ multiplied elementwise by w. For the ordinary tenth-step display with δ = 0 the integer test computes

```text
mass = sum(abs(w))
signal = sum(w * Y₁)
margin = 100000 (2 signal − mass) − 10000 sum(max(0, c))
```

The last term bounds the effect of all admissible gains. A strictly positive margin proves exclusion. Dividing it by 2000000 times mass gives the certified excess in score units. For h = p/q, replace 100000 by 100000p and 10000 by 1000q, using integer display indices Y/h. With δ > 0 the endpoint support also includes an upward-rounded bound on 100000δ times the incident absolute weight. See `independent.py` for integer replay. The value is a lower bound and need not equal the optimal minimax gap.

The fast routine double-centers Y to remove additive row and column effects. It projects onto the complement of the centered signed-gain design, with singular values retained above 10⁻¹⁰ times the largest. It normalizes the residual to unit absolute mass, rounds a leading submatrix at scale 10⁸ and restores the final row and column to exact balance. The projection only proposes a direction. A negative decision requires the integer inequality. Feasible candidates can be accepted by direct substitution of bounded gains and offsets with a strict numerical guard. The remaining pairs use linear programming. The first fallback uses nonnegative gains with no upper limit and checks the returned witnesses against the physical cap. A compatible point violating the cap after a gauge shift and recheck can trigger an explicit bounded solve. Unverified or numerical boundary cases remain unresolved. The procedure is conservative and need not classify every mathematically feasible or infeasible input.

For a display clipped at ±3 before rounding, +3 means an unrounded score at least 2.95 and −3 means at most −2.95. On those cells w must be nonnegative and nonpositive respectively. The same integer formula applies. `censor.py` uses directed cycles to preserve signs. For an ordinary, unclipped service a displayed 3.0 still denotes a two-sided interval. The clipping rule must be known.

## Reconstructing the speech inputs

Use the pinned [source descriptions](SOURCES.md). The optional speech pipeline implements the following preparation steps. Source manifests with individual utterance and speaker identifiers are excluded. Comparability requires checking the original packaging, decoded data and group boundaries before training.

Use ascending SHA-256 digest order for all hash sorts. The standard ordering key hashes a fixed six-byte prefix (hexadecimal `54 57 37 31 32 3a`) followed by the UTF-8 bytes of the exact source identifier. Retain the original identifier spelling, path separators and extension where a path is specified. `prepare.ordering_key` computes these digests. `prepare.crop` and `prepare.bandwidth` operate on decoded waveforms. The optional input builder reads the pinned source containers and checks duplicates. Keep all input assets outside the software directory.

| Input | Selection and decoding |
|---|---|
| LibriSpeech | Use mono 16 kHz FLAC utterances at least 32,000 frames long. Within speaker sort by the digest of the UTF-8 string formed by `952:` followed by the full archive member path. Take the first 16 eligible clips per training speaker and the first 12 per test speaker. Order eligible speakers by the standard key on their speaker ID. From train-clean-100 take 224 speakers, the first 128 for adaptation and the next 96 as a separate reference pool. Use 40 speakers from test-clean for testing and calibration. |
| Speech Commands | Use version 0.02 test records with a speaker ID, a matching filename prefix and the `_nohash_` separator. Decode mono float32 at 16 kHz, length 12,800–16,000 samples, standard deviation at least 10⁻⁵ before padding. Center with zeros to exactly 16,000 samples. Sort each speaker's files by the standard key on the supplied file path and retain the earliest member of each duplicate source-byte group. Reject duplicates across speakers. Among speakers with at least 12 remaining clips use the first 40 by the standard speaker key and their first 12 clips. |
| AISHELL-1 | Use the 40 numbered speaker archives 2 through 41 in numeric order. Within each, sort WAV members by the standard key on the archive member path. Keep the first 12 distinct valid source recordings. Decode 16 kHz mono. |
| VCTK | Use shards 0–4 and 6–10 of the 22-shard training container. Require a duration field of at least 2.01 seconds on both microphones for each paired utterance. Sort speakers with at least 14 pairs by the standard key and take 40. For each, sort utterance IDs by the standard key, inspect the first 14 and retain the first 12 decodable, non-silent pairs. Decode 48 kHz mono and downsample by 3 after cropping. Use microphone 1 for the main panels and microphone 2 only for the paired mismatch control. |

Except for the one-second commands, take the central two seconds at the source rate with start index floor((frames−2 × sample_rate)/2). Use SoundFile float32 decoding. For VCTK use SciPy `resample_poly(x,1,3)`, clipping the result to [−1,1]. Require finite data, unique source-byte and decoded-waveform digests, and final waveform standard deviation at least 10⁻⁵. The 2,048 adaptation, 1,536 reference and five sets of 480 other waveforms total 5,984 crops, counting the paired microphone separately. A bandwidth control additionally applies 16→8→16 kHz polyphase resampling to the four primary query sets using ratios 1/2 then 2/1, clips to [−1,1] and retains float32. This yields 7,904 feature rows per encoder. The reference audio remains at its original bandwidth.

### Features and adaptation

`frontend.fbank` multiplies float32 samples by 32768 and computes 80 log Mel power bands from 20 Hz to Nyquist, with a 25 ms Hamming window, a 10 ms shift, zero dither, frame DC removal, 0.97 pre-emphasis, a 512-point FFT, no appended energy and only complete frames. Subtract the within-utterance mean per band. One and two seconds yield 98 and 198 frames. `frontend.batch_encode` passes equal-length batches of 16 through CPU ONNX Runtime, three intra-operator threads, one inter-operator thread. Process at most 128 utterances in an outer chunk. Use the export's internal operations unchanged and unit-normalize its returned vectors with float64 norm accumulation before storing float32. Encoder order is ResNet34, ECAPA-TDNN512 and CAM++, with dimensions 256, 192 and 512.

Each encoder has four independently seeded banks. For each bank train 24 heads on the same 128 speakers × 16 utterances, grouped by speaker. For encoder e, bank b and head j, all zero-based, use seed 140000 + 10000e + 100b + j. The first 8 are registered, the next 8 are outside versions for testing and the last 8 are outside versions used only during calibration. The same backbone and training recordings make the held-out versions close controls.

```python
import numpy as np
import torch
from adapt import train, set_gain, make_pool

def fit_bank(train_vectors, reference_vectors, e, b):
    torch.set_num_threads(1)
    x = torch.from_numpy(np.asarray(train_vectors, dtype=np.float32))
    heads = [train(x, 128, 16, 140000 + 10000*e + 100*b + j)[0]
             for j in range(24)]
    pool = make_pool({"Cohort": np.asarray(reference_vectors, dtype=np.float32)}, heads, .25)
    return heads, pool
```

The bias-free residual map is a linear layer to 64 dimensions, ReLU, then a linear layer back to the encoder dimension. Normalize the sum of the input and residual. Train with a bias-free cosine classifier, additive target margin 0.1, logit scale 24 and cross entropy. Apply full-batch AdamW for 60 updates at learning rate 0.003 and weight decay 0.001 using the recorded PyTorch defaults and deterministic algorithms. The training residual multiplier is 1. At evaluation use normalized input plus residual scaled by 0.25 or 1, then renormalize. `set_gain` also repeats row normalization in float64. Build reference centroids by averaging the 16 adapted unit vectors per reference speaker and normalizing the mean. Use the first 64 centroids in the primary service.

## Trial panels and evaluation

Corpus order is LibriSpeech, Speech Commands, AISHELL-1, VCTK. The first 8 of each corpus's 40 speakers form calibration group 0. The next four groups of 8 form test groups 1 to 4. Use 12 calibration rounds and 6 test rounds per group, both starting with round zero. `channel.samples(c,g,r)` initializes PCG64 from `[38291,c,g,r]`, permutes the 8 speakers, then independently draws an enrollment index from 0–5 and a test index from 6–11 for each. Use the leading n speakers on both sides in the primary experiment. The 4 × 4 panel is a prefix of the 5 × 5 panel. Keep the same ordering across candidates, methods and paired conditions.

The main condition uses multiplier 0.25 and 25 scalar responses. The other three conditions cross both multipliers with n in {4,5}. Each condition has 3 × 4 × 4 × 4 × 6 × 8 = 9,216 member observations and equally many outside observations. The number counts repeated measurements of a smaller set of heads. For speaker-verification utility, cross all 32 test speakers' first six utterances with the last six, yielding 1,152 target and 35,712 non-target scores per head and corpus. `channel.verify_eer` groups equal scores and linearly interpolates the equal-error crossing.

The member endpoint requires the only compatible candidate to be the generating candidate with no unresolved competitor. The outside endpoint requires every registered candidate to have an exclusion. Average the two rates with equal weight. Report wrong singletons, ambiguous and unresolved decisions, and true exclusions separately. When combining evidence across repeated service panels, state whether the assumed audio path must remain fixed.

### Comparison rules

`panel.rankings` expects complete square panels with n ≥ 4 and returns 16 scores plus an informative-response flag. Comparisons use both row and column orientations where directional. `SAC_normal` is negative mean absolute error on the observed cross block. `SAC_FRI` compares cosine Grams of continuous response profiles. They share a sample-correlation family. `ModelDiff_DDV` compares vectors of all off-diagonal profile cosine distances. `FBI_NMI` compares induced pairwise choices against a common local majority, using half votes on ties and normalizing mutual information by the smaller entropy. It depends on the full candidate bank. `POSTER_Align` compares centered clouds of unit response profiles after orthogonal alignment at fixed scale. The score interface and identical query panel change the original access conditions. There is no claim to reproduce original input generation, embeddings, thresholds or ownership tests.

Other controls use linear CKA, rank-based representational similarity, distance correlation, Pearson, cosine, Spearman, two-way centering, one-sided nonnegative fits and local standardization. Profile is the signed projection ablation. Shrink penalizes departures from the common slope with strength 0.02. Zero-norm conventions and tolerance handling are explicit in the source and synthetic fixtures.

For each score, encoder, bank, corpus, gain and n, calibrate using informative responses from group 0 only. `panel.calibrate` takes an array shaped [12,16,8] and the [12,16] informative mask. The member truth is on the first eight diagonal positions of each panel. `set_min` keeps every candidate scoring at least the minimum informative true score. `max_min` applies that threshold to the maximum. `max_bal` chooses the highest threshold maximizing the calibration sum of correct unique member accepts and outside rejections. The candidates are observed informative maxima plus infinity. An uninformative panel retains all candidates for set decisions and is unresolved under maximum rules. Values within 10⁻¹⁰ of the maximum constitute a tie, including when a threshold straddles the tie. Closed rankings divide credit equally among tied leaders.

`panel.crossed_weights` returns 2,000 draws using seed 712905. Average heads and rounds first. For each draw resample four banks within each encoder and four groups within each corpus, independently with replacement. Cross the counts and reuse them for every method and primary condition. Hold a strongest comparison fixed once selected by its primary balanced score. Use paired differences and percentile endpoints 0.025 and 0.975. These descriptive ranges address repeated structure and do not bound rare errors in an unseen model population.

## Additional conditions

- **Ordinary sensitivity.** Use the 5 × 5 test panel from round zero. Vary the display step across 0.01, 0.1, 0.2, 0.5 and 1.0. Change same-end selection to 5 or all 64, or replace the pool with the last 32 reference speakers and select 20. The direct-cosine control uses a 0.01 grid. Other conditions change one factor at a time, including crossed reference selection, clipping at ±3, bandwidth or microphone. Crossed selection is implemented in `shift.cross`. It permits trial-specific endpoint statistics and lies outside the ordinary endpoint model.
- **Weight changes.** `shift.perturb` operates on both residual matrices. Test per-output-channel symmetric 8-bit fake quantization and smallest-magnitude pruning of the nearest integer to 20% of positions per matrix, ties by row-major index. Rebuild all service-side centroids and query representations with the changed head. Test raw cosine bounds 0, 0.001 and 0.005. A bound protects only panels whose maximum raw error is within it. Outside the bound, survival is empirical.
- **Small-panel choice.** `design.select` compares six 4 × 4 alternatives from rounds 100–105 with step 0.2. Criteria use candidate data only. A separate speaker-overlap control uses round 100 and compares same-speaker diagonals with disjoint speaker lists at steps 0.1 and 0.2. The sensitivity resampling seed is 712906.
- **Extra edges.** Start with matching prefixes of a 6 × 6 panel. The sequence 16, 20, 25, 28, 30 and 36 queries uses 4 × 4, 5 × 4, 5 × 5, three edges of row six, all of row six through column five, then all columns. `extensions.lift` computes the cost of all ten possible triples. Minimize the maximum cost across surviving candidates, breaking ties by the first lexicographic triple. The fixed alternative takes columns 0,1,2. Only a set already emptied by exclusions supports stopping under this protocol.
- **Finite input paths.** Use round 207 on 5 × 5 and 6 × 6 same-speaker layouts, testing native and 8 kHz round-trip input separately with and without known clipping. The candidate union applies across whole-panel paths. A deployed path that is absent from this finite family has no guarantee.
- **Gallery growth.** Combine the four banks per encoder into 32 registered and 32 outside heads on the same trials. `extensions.masks` selects contiguous subgalleries of 2, 4, 8, 16 or 32 registered versions. Each outside control uses the subgallery of its corresponding member slot. Query counts stay fixed.
- **Alternate mapping.** `extensions.lda` uses seed 2911000 + 1000e + 100b + j for each of 16 heads per bank. Choose 12 of 16 inputs per training speaker without replacement, shrink the within-speaker covariance by 10% toward the isotropic matrix of equal trace, and retain 64 leading generalized eigenvectors. Center on the training mean, project and unit-normalize. Evaluate the first three rounds of each test group with 25 scores.

### Choosing trials for a known clipped display

This diagnostic uses **disjoint speaker groups**. Compare the methods within this layout. Group g supplies 48 enrollment options (8 speakers × first six utterances). Group g modulo 4 plus one supplies 48 test options (8 different speakers × last six utterances). Permit at most one utterance per speaker on each side. Use `cover.make_choices(P,Q,C,91190+10*c+g,n)` with n equal to 6 or 7. The first two arrays have shape [2,8,48,d] for two local audio paths, eight registered versions, available recordings and embedding dimension. C has shape [8,32,d]. Its 32 proxy speakers are disjoint from the 64 service speakers in this condition. They also supplied the separate reference-replacement control.

With each registered version and each local path, estimate a score z using the same-end normalization recipe with 10 of the 32 proxy centroids. For each edge, average the following quantity over the 16 version–path combinations.

```text
u(z) = 1 / (1 + exp(clip((abs(z) - 2.7) / 0.4, -40, 40)))
```

Choose rows and columns to maximize the sum of these edge utilities. Given the opposite set, keep the highest-scoring utterance for each speaker and the top n speakers, breaking ties stably. Alternate for at most 12 updates using eight initializations, the marginal column means and seven seeded random starts. Keep an improved total only if the gain exceeds 10⁻¹². This is a heuristic. The controls use the same procedure with mean raw cosine, and a single seeded random draw. All choices precede service evaluation. The service uses 64 speakers and top 20. One method uses n² service responses per trial. The local work includes scoring all 48 × 48 options. Because neighboring groups overlap, resample banks within encoders with the full set of groups kept together, using seed 771. This study varies speaker layout as well as selection relative to the same-speaker diagnostics.
