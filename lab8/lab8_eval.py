"""Lab #8 - offline quality evaluation of Cornac's BPR against the MostPop baseline.

Run from the repository root (after the fork is built and installed):

    python lab8/lab8_eval.py

What it does, for each split seed (123 = main run, 456 and 789 = robustness):
  1. MovieLens 100K is loaded with the fork's own loader (cornac.datasets.movielens).
  2. RatioSplit 80/20, rating_threshold=4.0, exclude_unknowns=True.
  3. BPR (same configuration as the model served in Lab #7) and MostPop are fit
     on the train split only.
  4. Recall@10 and NDCG@10 are computed with the fork's own
     cornac.eval_methods.base_method.ranking_eval (official numbers).
  5. The top-10 lists are rebuilt with exactly the same candidate rule to compute
     additional observations: coverage@10, users with zero hits, paired per-user
     comparison, and how many top-10 places are used by movies the user has already
     rated in the train set with 1-3 stars (validity risk of the candidate rule).
     The rebuilt Recall@10 / NDCG@10 must equal the ranking_eval values, otherwise
     the job fails (cross-check of the script).
  6. Sensitivity: the same metrics with ALL train movies of the user removed from
     the candidates (like the remove_seen rule of the Lab #7 server).

Outputs: lab8_results.json, lab8_results.md (also printed to the log).
"""
import hashlib
import json
import platform
import sys
import time

import numpy as np

import cornac
from cornac.datasets import movielens
from cornac.eval_methods import RatioSplit
from cornac.eval_methods.base_method import ranking_eval
from cornac.metrics import NDCG, Recall
from cornac.models import BPR, MostPop
from cornac.utils import cache

K = 10
THRESHOLD = 4.0
TEST_SIZE = 0.2
SPLIT_SEEDS = [123, 456, 789]  # 123 = main run
BPR_PARAMS = dict(k=10, max_iter=100, learning_rate=0.01, lambda_reg=0.01, seed=123)


def make_models():
    return [BPR(**BPR_PARAMS), MostPop()]


def dataset_info():
    ml = movielens.ML_DATASETS["100K"]
    path = cache(url=ml.url, unzip=ml.unzip, relative_path=ml.path)
    with open(path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    return {"url": ml.url, "local_path": path, "sha256": sha}


def rows_of(csr, threshold=None):
    """items of each user (optionally only rating >= threshold), like ranking_eval."""
    def items(u):
        if u >= csr.shape[0]:
            return []
        row = csr.getrow(u)
        if threshold is None:
            return list(row.indices)
        return [i for i, r in zip(row.indices, row.data) if r >= threshold]
    return items


def evaluate_lists(model, split, exclude_all_seen):
    """Rebuild candidates + top-K lists. exclude_all_seen=False reproduces ranking_eval."""
    train_set, test_set = split.train_set, split.test_set
    test_mat, train_mat = test_set.csr_matrix, train_set.csr_matrix
    test_pos = rows_of(test_mat, THRESHOLD)
    test_all = rows_of(test_mat)
    train_pos = rows_of(train_mat, THRESHOLD)
    train_all = rows_of(train_mat)
    recall_m, ndcg_m = Recall(k=K), NDCG(k=K)

    per_user = {}
    for u in sorted(set(test_set.uir_tuple[0])):
        pos = test_pos(u)
        if len(pos) == 0:
            continue
        pos_mask = np.zeros(test_set.num_items, dtype="int")
        pos_mask[pos] = 1
        neg_mask = np.ones(test_set.num_items, dtype="int")
        removed = train_all(u) if exclude_all_seen else train_pos(u)
        neg_mask[list(pos) + list(removed)] = 0
        if split.exclude_unknowns:
            pos_mask = pos_mask[: train_set.num_items]
            neg_mask = neg_mask[: train_set.num_items]
        item_indices = np.nonzero(pos_mask + neg_mask)[0]
        gt_pos = np.nonzero(pos_mask)[0]
        ranked, _ = model.rank(user_idx=u, item_indices=item_indices, k=K)
        top = [int(i) for i in ranked[:K]]

        train_low = set(train_all(u)) - set(train_pos(u))  # seen in train, 1-3 stars
        test_low = set(test_all(u)) - set(pos)  # seen in test, 1-3 stars
        per_user[int(u)] = {
            "recall": float(recall_m.compute(gt_pos=gt_pos, pd_rank=np.array(top))),
            "ndcg": float(ndcg_m.compute(gt_pos=gt_pos, pd_rank=np.array(top))),
            "hits": int(len(set(top) & set(gt_pos.tolist()))),
            "n_relevant": int(len(gt_pos)),
            "train_low_in_top": int(len(set(top) & train_low)),
            "test_low_in_top": int(len(set(top) & test_low)),
            "top": top,
        }
    return per_user


def summarize(per_user, n_train_items):
    n = len(per_user)
    vals = per_user.values()
    distinct = set(i for v in vals for i in v["top"])
    return {
        "users": n,
        "recall@10": float(np.mean([v["recall"] for v in vals])),
        "ndcg@10": float(np.mean([v["ndcg"] for v in vals])),
        "hits_total": int(sum(v["hits"] for v in vals)),
        "relevant_total": int(sum(v["n_relevant"] for v in vals)),
        "users_zero_hits": int(sum(v["hits"] == 0 for v in vals)),
        "coverage@10": len(distinct) / n_train_items,
        "distinct_items_in_top10": len(distinct),
        "slots_train_disliked": int(sum(v["train_low_in_top"] for v in vals)),
        "users_with_train_disliked_in_top10": int(sum(v["train_low_in_top"] > 0 for v in vals)),
        "slots_test_disliked": int(sum(v["test_low_in_top"] for v in vals)),
        "slots_total": n * K,
    }


def run_seed(data, seed):
    split = RatioSplit(
        data=data, test_size=TEST_SIZE, rating_threshold=THRESHOLD,
        exclude_unknowns=True, seed=seed, verbose=False,
    )
    tr, te = split.train_set, split.test_set
    test_users = set(te.uir_tuple[0])
    info = {
        "seed": seed,
        "train_ratings": int(len(tr.uir_tuple[0])),
        "test_ratings_after_exclude_unknowns": int(len(te.uir_tuple[0])),
        "train_users": int(tr.num_users),
        "train_items": int(tr.num_items),
        "test_users": len(test_users),
        "test_ratings_relevant(>=4)": int(np.sum(te.uir_tuple[2] >= THRESHOLD)),
        "models": {},
    }
    per_user_main = {}
    for model in make_models():
        t0 = time.time()
        model.fit(tr)
        fit_s = time.time() - t0
        t0 = time.time()
        avg, _ = ranking_eval(
            model=model, metrics=[Recall(k=K), NDCG(k=K)], train_set=tr, test_set=te,
            rating_threshold=THRESHOLD, exclude_unknowns=True,
        )
        eval_s = time.time() - t0
        pu = evaluate_lists(model, split, exclude_all_seen=False)
        s = summarize(pu, tr.num_items)
        # cross-check: rebuilt lists must give exactly the ranking_eval numbers
        if not (np.isclose(s["recall@10"], avg[0]) and np.isclose(s["ndcg@10"], avg[1])):
            sys.exit(f"CROSS-CHECK FAILED for {model.name} seed {seed}: "
                     f"ranking_eval {avg} vs rebuilt {s['recall@10']}, {s['ndcg@10']}")
        strict = summarize(evaluate_lists(model, split, exclude_all_seen=True), tr.num_items)
        info["models"][model.name] = {
            "ranking_eval": {"recall@10": avg[0], "ndcg@10": avg[1]},
            "observations": s,
            "all_seen_excluded": {k: strict[k] for k in
                                  ["users", "recall@10", "ndcg@10", "users_zero_hits", "coverage@10"]},
            "fit_seconds": round(fit_s, 2),
            "eval_seconds": round(eval_s, 2),
        }
        per_user_main[model.name] = pu
    info["skipped_test_users_without_relevant"] = len(test_users) - info["models"]["BPR"]["observations"]["users"]

    b, m = per_user_main["BPR"], per_user_main["MostPop"]
    paired = {"bpr_better": 0, "equal": 0, "mostpop_better": 0}
    for u in b:
        d = b[u]["recall"] - m[u]["recall"]
        paired["bpr_better" if d > 1e-12 else "mostpop_better" if d < -1e-12 else "equal"] += 1
    info["paired_recall@10_per_user"] = paired
    # short example for the record: one user, both lists (raw item ids)
    iid = list(tr.item_ids)
    uid = list(tr.user_ids)
    ex = sorted(b)[0]
    info["example_user"] = {
        "user_id": uid[ex],
        "bpr_top10": [iid[i] for i in b[ex]["top"]],
        "mostpop_top10": [iid[i] for i in m[ex]["top"]],
        "bpr_hits": b[ex]["hits"], "mostpop_hits": m[ex]["hits"], "n_relevant": b[ex]["n_relevant"],
    }
    return info


def markdown(results):
    L = []
    L.append(f"### Lab 8 - BPR vs MostPop on MovieLens 100K (K={K}, relevant = rating >= {THRESHOLD:g})")
    L.append("")
    L.append("| Split seed | Model | Users evaluated | Recall@10 | NDCG@10 | Coverage@10 | Users with 0 hits | Top-10 slots with train movies rated 1-3 | Recall@10 / NDCG@10 with all seen excluded |")
    L.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results["runs"]:
        for name, v in r["models"].items():
            o, s = v["observations"], v["all_seen_excluded"]
            L.append(
                f"| {r['seed']} | {name} | {o['users']} | {o['recall@10']:.4f} | {o['ndcg@10']:.4f} | "
                f"{o['coverage@10']:.3f} ({o['distinct_items_in_top10']}) | "
                f"{o['users_zero_hits']} ({o['users_zero_hits'] / o['users']:.1%}) | "
                f"{o['slots_train_disliked']} / {o['slots_total']} | {s['recall@10']:.4f} / {s['ndcg@10']:.4f} |"
            )
    L.append("")
    L.append("| Split seed | Train ratings | Test ratings | Relevant test ratings | Test users | Skipped (no relevant) | Paired Recall@10: BPR better / equal / MostPop better |")
    L.append("|---:|---:|---:|---:|---:|---:|---|")
    for r in results["runs"]:
        p = r["paired_recall@10_per_user"]
        L.append(f"| {r['seed']} | {r['train_ratings']} | {r['test_ratings_after_exclude_unknowns']} | "
                 f"{r['test_ratings_relevant(>=4)']} | {r['test_users']} | {r['skipped_test_users_without_relevant']} | "
                 f"{p['bpr_better']} / {p['equal']} / {p['mostpop_better']} |")
    rec = {n: [r["models"][n]["observations"]["recall@10"] for r in results["runs"]] for n in ["BPR", "MostPop"]}
    L.append("")
    L.append("Mean +- std over split seeds: " + ", ".join(
        f"{n} Recall@10 {np.mean(v):.4f} +- {np.std(v):.4f}" for n, v in rec.items()))
    return "\n".join(L)


def main():
    data = movielens.load_feedback(variant="100K")
    env = {
        "cornac_version": cornac.__version__,
        "cornac_file": cornac.__file__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "dataset": dataset_info(),
        "n_ratings_loaded": len(data),
        "K": K, "rating_threshold": THRESHOLD, "test_size": TEST_SIZE,
        "bpr_params": BPR_PARAMS,
    }
    print(json.dumps(env, indent=1))
    results = {"environment": env, "runs": [run_seed(data, s) for s in SPLIT_SEEDS]}
    with open("lab8_results.json", "w") as f:
        json.dump(results, f, indent=1)
    md = markdown(results)
    with open("lab8_results.md", "w") as f:
        f.write(md + "\n")
    print(md)
    print(json.dumps(results["runs"][0]["example_user"], indent=1))


if __name__ == "__main__":
    main()
