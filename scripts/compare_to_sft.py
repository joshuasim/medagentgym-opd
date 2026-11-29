"""Per-task comparison of eval results against a reference (default: the SFT start). Read-only, counts only.

For each model and prompt format: solved on all/valid/clean, tasks gained and lost vs the reference split by
subset (clean / overlap = valid but shares a function with training / invalid), an exact two-sided sign test
on the changed tasks, and the turn on which each task was first solved.
Usage: python scripts/compare_to_sft.py opd_multi_coder32b_lr3e5_s1_step26 grpo_multi_lr3e5_s2_step26 [--ref sft_multi_e2]
"""
import argparse, collections, json, math, os


def sign_test(a, b):  # exact two-sided binomial test, p = 0.5
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument("--ref", default="sft_multi_e2")
    a = ap.parse_args()
    S = json.load(open("data/checks/test_valid_subsets.json"))
    V, C = set(S["valid_idx"]), set(S["valid_clean_idx"])
    sub = lambda i: "clean" if i in C else "overlap" if i in V else "invalid"
    for fmt in ("system_prompt", "merged_prompt"):
        load = lambda t: {x["idx"]: x for x in map(json.loads, open(os.path.join("results", t, fmt, "per_task.jsonl")))}
        ref = load(a.ref)
        sr = {i for i, x in ref.items() if x["solved"]}
        print(f"\n===== {fmt} (reference {a.ref}: {len(sr)} / {len(sr & V)} / {len(sr & C)})")
        for t in [a.ref] + a.tags:
            try:
                m = load(t)
            except FileNotFoundError:
                print(f"{t}: missing"); continue
            s = {i for i, x in m.items() if x["solved"]}
            turns = collections.Counter(m[i]["turns"] for i in s)
            first = turns.get(1, 0)
            line = f"{t:40s} {len(s):3d} / {len(s & V):2d} / {len(s & C):2d}   turn-1 {first:2d}, later {len(s) - first:2d}"
            if t != a.ref:
                g, l = s - sr, sr - s
                gs, ls = collections.Counter(map(sub, g)), collections.Counter(map(sub, l))
                line += (f"   gained {len(g):2d} {dict(gs)}  lost {len(l):2d} {dict(ls)}  sign-test p={sign_test(len(g), len(l)):.3f}")
            print(line)


if __name__ == "__main__":
    main()
