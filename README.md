
### Replicating MixGoP

**Paper:** K. Choi, E. Yeo, K. Chang, S. Watanabe, D. Mortensen. _Leveraging Allophony in Self-Supervised Speech Models for Atypical Pronunciation Assessment._ NAACL 2025.  

#### 1. Summary

We reproduced the original paper's full pipeline at a smaller scale It covers:
- phone-segment preparation for four datasets
- feature extraction (MFCC, Mel spectrogram, WavLM-Large)
- all eight pronunciation-scoring methods, with saved checkpoints
- the ANMI allophony analysis, a WavLM layer sweep, a mixture-size ablation, the learnable phoneme attention,

Main findings:
- **Self-supervised features beat hand-crafted ones.** WavLM outperforms MFCC in 31 of 32 dataset × method cells.
- **WavLM captures more phonetic-environment information than MFCC.** ANMI on TORGO healthy speech is 0.792 vs 0.710. The paper reports ≈0.80 vs ≈0.68.
- **MixGoP is the best method on TORGO** (|τ| = 0.640), as in the paper.
- **NN-GoP is the best method on L2-ARCTIC**, also as in the paper. 

#### 2. The paper in brief

Goodness of Pronunciation (GoP) scores how well a speech segment matches its intended phoneme. Classical GoP uses a phoneme classifier's posterior P(p|s). That assumes each phoneme forms a single cluster, and through the softmax it assumes test speech is in-distribution.

MixGoP instead fits one Gaussian mixture per phoneme on frozen self-supervised (S3M) features and scores the log-likelihood log P(s|p). The idea is that mixture components capture allophones, the context-dependent variants of a phoneme. The likelihood also acts as an out-of-distribution (OOD) detector for atypical speech.

Baselines:

- **Four classifier GoPs** (GMM-, NN-, DNN-, MaxLogit-GoP). All share one linear classifier on frozen features.
- **Three OOD detectors:** kNN, one-class SVM (oSVM), and per-phoneme oSVM (p-oSVM).

An utterance's score is the mean of its phone scores. Kendall τ against severity or proficiency labels measures quality; L2-ARCTIC is scored at the phone level instead. The paper also defines ANMI: the mutual information between per-phoneme k-means cluster indices and the phonetic environment, normalised by the environment entropy. It measures how much allophonic structure a feature space has.

#### 3. Dataset

**Datasets and splits.** Training data is typical speech only; test data is atypical speech.
Since the data is very large (25 GB) and publicly available, I did not upload it and share a link. The checkpoints were also too large (~11) GB but I have uploaded a few here: https://drive.google.com/drive/folders/184lcGkjDsTbBit1FAUcWX_KP1FMY2HwS?usp=sharing

| Dataset        | Type                     | Train                              | Test                   | Label                                   |
| -------------- | ------------------------ | ---------------------------------- | ---------------------- | --------------------------------------- |
| UASpeech       | dysarthric, single words | 11 control speakers                | 14 dysarthric speakers | intelligibility 1 (very low) – 4 (high) |
| TORGO          | dysarthric, sentences    | healthy speakers                   | dysarthric speakers    | severity 1 mild – 3 severe              |
| speechocean762 | non-native (Mandarin L1) | total score 9–10                   | total score 0–8        | total score                             |
| L2-ARCTIC      | non-native (6 L1s)       | 18 speakers, error-free utterances | 6 speakers, one per L1 | per phone 0/1                           |

Training utterances were sampled at random. Test utterances were stratified by label, except for L2-ARCTIC, where they were random.

**Features:** one vector per phone segment, taken from the segment's centre frame.

- MFCC: 20-dim, librosa defaults
- Mel spectrogram: 128-dim
- WavLM-Large: 1024-dim, last layer; layers 6/12/18 for the sweep

**Methods and hyperparameters**

| Parameter                         | Value                                               |
| --------------------------------- | --------------------------------------------------- |
| MixGoP training samples per phone | all available (≤ ~200)                              |
| Phoneme classifier                | linear, Adam, 500 iterations                        |
| kNN score                         | max distance to the nearest 10 % of training points |
| oSVM / p-oSVM                     | scikit-learn defaults, RBF                          |
| Phoneme attention                 | 5-fold CV, pairwise-sigmoid soft rank               |

**Evaluation:** |Kendall τ| between utterance scores and labels. Phone-level for L2-ARCTIC.

#### 4. What reproduced

1. S3M features beat MFCC across datasets and methods. 
2. WavLM carries more phonetic-environment (allophonic) information than MFCC, with similar ANMI values to the paper.
3. MixGoP is the best method on TORGO.
4. On L2-ARCTIC, the classifier GoPs (NN-GoP best) beat the OOD detectors. This supports the paper's argument that non-native test speech is less out-of-distribution than dysarthric speech.
5. MixGoP performs poorly on MFCC in both studies (e.g. UASpeech 0.179 vs the paper's 0.182). This is consistent with the paper's point that S3M features, unlike MFCC, store information as relative distances, which suits Mahalanobis-style scoring.
6. Phoneme accuracy falls with severity, which confirms the test sets are out-of-distribution.

