#!/usr/bin/env python3
"""Build leakage-controlled train/val/test splits.

The raw hand dataset is a set of video-like sequences: 84% of the official
test frames have a near-identical frame (aHash distance < 4/256) in the
official train split, which inflates PCK to ~0.99.  We therefore group
near-duplicate frames with an average hash + union-find, then assign whole
groups to train/val/test (70/10/20) so that no near-duplicate pair straddles
two splits.

The original official split is kept as `splits_official`.  `splits` is
overwritten with the grouped split, so all existing training/export scripts
use the clean split by default.

Outputs
  datasets/<name>.json          adds: splits(grouped), splits_official, groups,
                                group_threshold, split_audit
  datasets/splits/<name>_<split>.txt    one line per image: relpath<TAB>group
  datasets/splits/SPLITS.md    human-readable audit
"""
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"
SPLITDIR = DATASETS / "splits"
SPLITDIR.mkdir(exist_ok=True)

THRESH = {"hand": 6, "face": 6, "ear": 6}   # hamming distance on 16x16 aHash (256 bit)
FRACS = {"train": 0.70, "val": 0.10, "test": 0.20}
# Strict cross-session split for hand: at 20/256 the data collapses into ~26
# visual clusters; the second-largest cluster (383 frames, both hand sides) is
# held out entirely as test, the rest is train/val.
STRICT_THRESH = 20
STRICT_TEST_RANK = 1   # second-largest cluster


def ahash(path, s=16):
    im = Image.open(path).convert("L").resize((s, s), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32)
    return (a > a.mean()).flatten()


def union_find_groups(H, th):
    N = H.shape[0]
    S = H.sum(1)
    D = S[:, None] + S[None, :] - 2 * (H @ H.T)     # hamming distance
    np.fill_diagonal(D, 0)
    par = np.arange(N)

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    ii, jj = np.where(np.triu(D <= th, 1))
    for a, b in zip(ii.tolist(), jj.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[rb] = ra
    roots = np.array([find(i) for i in range(N)])
    # canonical group ids by first member
    uniq = {}
    gid = np.zeros(N, dtype=np.int64)
    for i in range(N):
        r = int(roots[i])
        if r not in uniq:
            uniq[r] = len(uniq)
        gid[i] = uniq[r]
    return gid, D


def stratum_of(sample):
    p = sample["image"]
    if "/dorsum" in p:
        return "dorsum"
    if "/palm" in p:
        return "palm"
    return "all"


def assign_groups(samples, gid, seed=0):
    """Greedy group assignment, stratified by side, target 70/10/20."""
    rng = np.random.RandomState(seed)
    # group membership
    groups = defaultdict(list)
    for i in range(len(samples)):
        groups[int(gid[i])].append(i)

    splits = {k: [] for k in FRACS}
    # per stratum targets
    strata = Counter(stratum_of(s) for s in samples)
    for st in sorted(strata):
        gids = [g for g, members in groups.items()
                if stratum_of(samples[members[0]]) == st]
        # large groups first, random tie-break (deterministic)
        order = rng.permutation(gids)
        order = sorted(order, key=lambda g: -len(groups[g]))
        n_total = strata[st]
        target = {k: FRACS[k] * n_total for k in FRACS}
        got = {k: 0 for k in FRACS}
        for g in order:
            n = len(groups[g])
            # never put the single largest group in val/test if that would
            # overshoot the target by >25%
            def score(k):
                over = (got[k] + n) / max(target[k], 1e-9)
                return -(over if k == "train" else over + 0.15)  # prefer train for huge
            # fill the split with the largest relative deficit
            k = max(FRACS, key=lambda k: (target[k] - got[k]) / max(target[k], 1e-9))
            if k != "train" and (got[k] + n) > target[k] * 1.35:
                k = "train"
            splits[k].extend(groups[g])
            got[k] += n
    for k in splits:
        splits[k] = sorted(splits[k])
    return splits


def audit(samples, splits, D, gid, th):
    idx2split = {}
    for k, ids in splits.items():
        for i in ids:
            idx2split[i] = k
    # cross-split near-duplicate pairs below threshold (should be zero)
    bad = []
    ids = sorted(idx2split)
    for a in ids:
        for b in ids:
            if b <= a:
                continue
            if idx2split[a] != idx2split[b] and D[a, b] <= th:
                bad.append((a, b, int(D[a, b])))
    # min cross-split distance
    mind = 1 << 30
    for a in ids:
        for b in ids:
            if b > a and idx2split[a] != idx2split[b]:
                mind = min(mind, int(D[a, b]))
    stats = {}
    for k, ids in splits.items():
        st = Counter(stratum_of(samples[i]) for i in ids)
        stats[k] = {"n": len(ids), "groups": len({int(gid[i]) for i in ids}),
                    "by_side": dict(st)}
    return {"cross_split_pairs_le_th": len(bad), "min_cross_split_distance": mind,
            "stats": stats}


def strict_split(samples, gid, seed=0):
    """Hold out one entire visual cluster; stratified val from the remainder."""
    groups = defaultdict(list)
    for i in range(len(samples)):
        groups[int(gid[i])].append(i)
    order = sorted(groups, key=lambda g: -len(groups[g]))
    test_g = order[STRICT_TEST_RANK]
    test = sorted(groups[test_g])
    rest = [i for g in order if g != test_g for i in groups[g]]
    rng = np.random.RandomState(seed)
    train, val = [], []
    for st in sorted({stratum_of(samples[i]) for i in rest}):
        ids = [i for i in rest if stratum_of(samples[i]) == st]
        rng.shuffle(ids)
        nval = max(1, int(round(len(ids) * FRACS["val"])))
        val += ids[:nval]
        train += ids[nval:]
    return {"train": sorted(train), "val": sorted(val), "test": test}, test_g


def main():
    md = ["# Split audit (leakage-controlled)\n",
          f"Generated by `scripts/build_splits.py`. aHash 16x16, union-find groups, "
          f"group-level split 70/10/20.\n"]
    for name in ["hand", "face", "ear"]:
        m = json.load(open(DATASETS / f"{name}.json"))
        samples = m["samples"]
        H = np.stack([ahash(s["image"]) for s in samples]).astype(np.int16)
        th = THRESH[name]
        gid, D = union_find_groups(H, th)
        splits = assign_groups(samples, gid)
        a = audit(samples, splits, D, gid, th)
        m["splits_official"] = m.get("splits_official", m["splits"])
        m["splits"] = splits
        m["groups"] = gid.tolist()
        m["group_threshold"] = th
        m["split_audit"] = a

        if name == "hand":
            gid20, D20 = union_find_groups(H, STRICT_THRESH)
            ss, test_g = strict_split(samples, gid20)
            a2 = audit(samples, ss, D20, gid20, STRICT_THRESH)
            # the audit above also counts train-val pairs (val deliberately shares
            # sessions with train, it is only used for model selection). Report
            # the test-isolation numbers separately.
            tset = set(ss["test"])
            rest = [i for i in range(len(samples)) if i not in tset]
            tbad, tmin = 0, 1 << 30
            for i in tset:
                for j in rest:
                    d = int(D20[i, j])
                    tmin = min(tmin, d)
                    if d <= STRICT_THRESH:
                        tbad += 1
            a2["test_cross_pairs_le_th"] = tbad
            a2["test_min_distance"] = tmin
            a2["note"] = "train/val share clusters (model selection only); test is a held-out cluster"
            m["splits_strict"] = ss
            m["groups_strict"] = gid20.tolist()
            m["strict_threshold"] = STRICT_THRESH
            m["strict_test_group"] = int(test_g)
            m["strict_audit"] = a2
            for k, ids in ss.items():
                with open(SPLITDIR / f"{name}_strict_{k}.txt", "w") as f:
                    for i in ids:
                        rel = Path(samples[i]["image"]).resolve().relative_to(ROOT)
                        f.write(f"{rel}\t{int(gid20[i])}\n")
            md.append("### hand — strict cross-session split\n")
            md.append(f"- clusters at threshold {STRICT_THRESH}: {len(set(gid20.tolist()))}; "
                      f"held-out test cluster id {int(test_g)}")
            md.append(f"- test-vs-train/val near-dup pairs: **{a2['test_cross_pairs_le_th']}** "
                      f"(min distance {a2['test_min_distance']}); train/val share sessions "
                      f"and are only used for model selection")
            for k in ["train", "val", "test"]:
                st = a2["stats"][k]
                md.append(f"- {k}: {st['n']} images / {st['groups']} groups, sides={st['by_side']}")
            md.append("")
            print("  strict:", {k: len(v) for k, v in ss.items()},
                  "cross-dup", a2["cross_split_pairs_le_th"],
                  "minD", a2["min_cross_split_distance"])

        json.dump(m, open(DATASETS / f"{name}.json", "w"))

        for k, ids in splits.items():
            with open(SPLITDIR / f"{name}_{k}.txt", "w") as f:
                for i in ids:
                    rel = Path(samples[i]["image"]).resolve().relative_to(ROOT)
                    f.write(f"{rel}\t{int(gid[i])}\n")

        md.append(f"## {name}\n")
        md.append(f"- groups: {len(set(gid.tolist()))} (N={len(samples)}, threshold={th}/256)")
        md.append(f"- cross-split near-dup pairs: **{a['cross_split_pairs_le_th']}** "
                  f"(min distance {a['min_cross_split_distance']})")
        for k in ["train", "val", "test"]:
            st = a["stats"][k]
            md.append(f"- {k}: {st['n']} images / {st['groups']} groups, sides={st['by_side']}")
        md.append("")

        print(f"== {name}: groups={len(set(gid.tolist()))} th={th} "
              f"cross-dup={a['cross_split_pairs_le_th']} minD={a['min_cross_split_distance']}")
        for k in ["train", "val", "test"]:
            print("  ", k, a["stats"][k])

    (SPLITDIR / "SPLITS.md").write_text("\n".join(md) + "\n")
    print("wrote", SPLITDIR / "SPLITS.md")


if __name__ == "__main__":
    main()
