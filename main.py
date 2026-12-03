import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import kendalltau
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.svm import OneClassSVM
from tqdm import tqdm

import joblib
def _save(name, obj):
    if args.ckpt_dir:
        args.ckpt_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, args.ckpt_dir / f"{name}.joblib", compress=3)
def _get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_pkl", type=Path, help="Dataset to evaluate")
    parser.add_argument("--n_components", type=int, default=32, help="Number of Gaussian components")
    parser.add_argument("--n_init", type=int, default=1, help="Number of Gaussian components")
    parser.add_argument("--n_sample", type=int, default=512, help="Number of samples to train the Gaussian mixture")
    parser.add_argument("--covariance_type", type=str, default="full", help="Covariance type for the Gaussian mixture")
    parser.add_argument("--knn_ratio", type=float, default=0.1, help="Ratio w.r.t. samples for kNN")
    parser.add_argument("--normalize_features", action="store_true", help="Normalize SSL features")
    parser.add_argument("--skip_gop", action="store_true", help="Skip GoP calculation")
    parser.add_argument("--skip_gm", action="store_true", help="Skip GM calculation")
    parser.add_argument("--skip_knn", action="store_true", help="Skip kNN calculation")
    parser.add_argument("--skip_svm", action="store_true", help="Skip one-class SVM calculation")
    parser.add_argument("--skip_psvm", action="store_true", help="Skip one-class phoneme-wise SVM calculation")
    parser.add_argument("--evaluate_phonewise", action="store_true", help="Evaluate setting when each phone has a label")
    parser.add_argument("--store_scores", type=Path, default=None, help="Path to store the resulting scores per method per phone")
    parser.add_argument("--min_count", type=int, default=100)
    parser.add_argument("--ckpt_dir", type=Path, default=None)
    return parser.parse_args()


def gmm_gop(logits, labels, prior):
    preds = softmax(logits, -1)
    probs = preds[np.arange(len(labels)), labels]
    return np.log(probs)


def nn_gop(logits, labels, prior):
    preds = softmax(logits, -1)
    probs = preds[np.arange(len(labels)), labels]
    return np.log(probs) - np.log(preds.max(-1))


def dnn_gop(logits, labels, prior):
    preds = softmax(logits, -1) / prior
    probs = preds[np.arange(len(labels)), labels]
    return probs


def maxlogit_gop(logits, labels, prior):
    logits -= np.log(prior)
    return logits[np.arange(len(labels)), labels]


gops = {
    "GMM": gmm_gop,
    "NN": nn_gop,
    "DNN": dnn_gop,
    "MaxLogit": maxlogit_gop,
}


def _train_gm(embs, n_components, n_init, n_sample, covariance_type, seed):
    if len(embs) > n_sample:
        indices = np.arange(len(embs))
        np.random.default_rng(seed=seed).shuffle(indices)
        embs = embs[indices[:n_sample]]

    gm = GaussianMixture(
        n_components = max(1, min(n_components, len(embs) // 5)),
        covariance_type=covariance_type,
        random_state=seed,
        n_init=n_init,
        reg_covar=1e-5,
    )
    gm.fit(embs)

    return gm


def _evaluate(test_df, methods, evaluate_phonewise):
    if evaluate_phonewise:
        dys_scores = test_df[methods + ["label"]]
    else:
        print("Calculating samplewise scores...")
        dys_scores = []
        for audio in tqdm(test_df.audio.unique()):
            # Single sample
            phones = test_df[test_df.audio == audio]

            # # Filter out infrequent phones
            # phones = phones[phones.phone.isin(vocab)]

            # Calculate scores
            results = {
                method: phones[method].mean(skipna=True)
                for method in methods
            }

            # Sum up results
            dys_label = phones.label.unique()
            assert len(dys_label) == 1
            results["label"] = dys_label[0]
            dys_scores.append(results)
        dys_scores = pd.DataFrame(dys_scores)

    return {
        method: kendalltau(dys_scores[method], dys_scores.label, nan_policy='omit').statistic
        for method in methods
    }

def _stack(frame):
    return np.stack(frame.feat.tolist())


if __name__ == "__main__":
    args = _get_args()
    print(args)

    methods = [] if args.skip_gop else list(gops.keys())
    methods += [] if args.skip_gm else ["GM"]
    methods += [] if args.skip_knn else ["kNN"]
    methods += [] if args.skip_svm else ["SVM"]
    methods += [] if args.skip_psvm else ["PSVM"]

    print("Load data...")
    df = pd.read_pickle(args.dataset_pkl)
    if args.normalize_features:
        df.feat = df.feat.apply(lambda emb: emb / np.linalg.norm(emb))

    _vc = df[df.split == "train"].phone.value_counts()
    vocab = set(_vc[_vc >= args.min_count].keys()) - {"(...)"}
    if not vocab:
        raise SystemExit(f"No phone has >= {args.min_count} training samples; lower --min_count or add train utterances.")
    index_to_vocab = dict(enumerate(sorted(vocab)))
    vocab_to_index = {v: i for i, v in index_to_vocab.items()}
    print(f"Vocab ({len(vocab)}): {sorted(vocab)}")
    _save("config", {"args": vars(args), "index_to_vocab": index_to_vocab})

    train_df = df[df.phone.isin(vocab) & (df.split == "train")].copy()
    train_x = _stack(train_df)
    train_y = train_df.phone.map(vocab_to_index).to_numpy()
    prior = pd.Series(train_y).value_counts(normalize=True).sort_index().to_numpy()
    test_df = df[df.split == "test"].copy()
    scorable = test_df[test_df.phone.isin(vocab)]   # test phones that have a model

    # Phoneme-classifier GoPs (GMM-/NN-/DNN-/MaxLogit-GoP share one classifier)
    if not args.skip_gop:
        print("Train phoneme recognizer model...")
        mlp = MLPClassifier(random_state=42, hidden_layer_sizes=(), max_iter=500)
        mlp.fit(train_x, train_y)
        _save("mlp", mlp)
        _save("vocab_prior", (index_to_vocab, prior))

        for label in sorted(df.label.unique()):
            _df = df[(df.label == label) & df.phone.isin(vocab)]
            if len(_df):
                acc = (mlp.predict(_stack(_df)) == _df.phone.map(vocab_to_index).to_numpy()).mean()
                print(f"Phoneme accuracy on label {label}: {acc:.4f}")

        print("Calculating GoP scores...")
        log_post = mlp.predict_log_proba(_stack(scorable))
        labels = scorable.phone.map(vocab_to_index).to_numpy()
        for name, func in gops.items():
            test_df[name] = np.nan
            test_df.loc[scorable.index, name] = func(log_post.copy(), labels, prior)

    # kNN
    if not args.skip_knn:
        print("Train kNN...")
        knns = {}
        for phone in tqdm(sorted(vocab)):
            embs = _stack(train_df[train_df.phone == phone])
            knns[phone] = NearestNeighbors(n_neighbors=max(int(args.knn_ratio * len(embs)), 1)).fit(embs)
        _save("knn", knns)
        test_df["kNN"] = np.nan
        for phone, phones in scorable.groupby("phone"):
            dist, _ = knns[phone].kneighbors(_stack(phones))
            test_df.loc[phones.index, "kNN"] = -dist[:, -1]

    # MixGoP
    if not args.skip_gm:
        print("Train Gaussian mixtures...")
        gms = {}
        for seed, phone in enumerate(tqdm(sorted(vocab))):
            embs = _stack(train_df[train_df.phone == phone]).astype(np.float64)
            gm = _train_gm(embs, n_components=args.n_components, n_init=args.n_init,
                           n_sample=args.n_sample, covariance_type=args.covariance_type, seed=seed)
            # score_samples() only uses means_, weights_, precisions_cholesky_;
            # dropping the other two D x D matrices per component cuts RAM/checkpoint size ~3x
            for attr in ("covariances_", "precisions_"):
                if hasattr(gm, attr):
                    delattr(gm, attr)
            gms[phone] = gm
        _save("mixgop_gmms", gms)
        test_df["GM"] = np.nan
        for phone, phones in scorable.groupby("phone"):
            test_df.loc[phones.index, "GM"] = gms[phone].score_samples(_stack(phones).astype(np.float64))

    # One-class SVM over all phones (scores every test segment, as in the original)
    if not args.skip_svm:
        print("Train one-class SVM...")
        osvm = OneClassSVM().fit(train_x)
        _save("osvm", osvm)
        test_df["SVM"] = osvm.score_samples(_stack(test_df))

    # Phoneme-wise one-class SVMs
    if not args.skip_psvm:
        print("Train one-class SVM per phoneme...")
        svms = {p: OneClassSVM().fit(_stack(train_df[train_df.phone == p])) for p in tqdm(sorted(vocab))}
        _save("psvm", svms)
        test_df["PSVM"] = np.nan
        for phone, phones in scorable.groupby("phone"):
            test_df.loc[phones.index, "PSVM"] = svms[phone].score_samples(_stack(phones))

    if args.store_scores:
        args.store_scores.parent.mkdir(parents=True, exist_ok=True)
        test_df.drop(["feat"], axis=1).to_pickle(args.store_scores)

    results = _evaluate(test_df, methods, args.evaluate_phonewise)
    _save("results", results)
    for m, kt in results.items():
        print(f"{m}: {kt:.4f}")