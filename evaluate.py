"""Compare embedding similarity, a single prompt and the pipeline on labelled data."""
import argparse, json, time
import matcher as m

def embedding(resume, reqs, usage, met, partial):
    best = m.similarities([r.text for r in reqs], m.chunk(resume)).max(axis=1)
    return ["met" if s >= met else "partial" if s >= partial else "missing" for s in best]

def single_prompt(resume, reqs, usage):
    listing = "\n".join(f"{i}. {r.text}" for i, r in enumerate(reqs))
    ids = list(range(len(reqs)))
    def check(b):
        if sorted(x.id for x in b.results) != ids:
            raise ValueError(f"need exactly one result for each id in {ids}")
    task = (f'{m.RUBRIC}\nLabel every requirement. Format: '
            '{"results":[{"id":0,"label":"met","evidence":"..."}]}')
    out = m.call_json(task, {"requirements": listing, "resume": resume}, m.Batch, usage, check)
    return [x.label for x in sorted(out.results, key=lambda x: x.id)]

def pipeline(resume, reqs, usage):
    return [r["label"] for r in m.label_requirements(resume, reqs, usage)]

def kappa(gold, pred):
    n = len(gold)
    po = sum(g == p for g, p in zip(gold, pred)) / n
    pe = sum(gold.count(c) * pred.count(c) for c in m.VALUE) / n**2
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", nargs="?", default="data/test_set.json")
    ap.add_argument("--met", type=float, default=0.55)
    ap.add_argument("--partial", type=float, default=0.35)
    args = ap.parse_args()
    with open(args.file, encoding="utf-8") as f:
        cases = json.load(f)
    m.similarities(["warm up"], ["warm up"])  # keep model loading out of the timings
    methods = {"embedding": lambda *a: embedding(*a, args.met, args.partial),
               "single_prompt": single_prompt, "pipeline": pipeline}
    stats = {k: {"gold": [], "pred": [], "sec": 0.0, "usage": m.Usage(), "failed": 0}
             for k in [*methods]}
    extract_usage, extract_sec = m.Usage(), 0.0
    for case in cases:
        resume = m.redact(case["resume"])
        reqs = [m.Requirement(text=r["text"], priority=r["priority"]) for r in case["requirements"]]
        gold = [r["label"] for r in case["requirements"]]
        for name, fn in methods.items():
            s, t = stats[name], time.perf_counter()
            try:
                pred = fn(resume, reqs, s["usage"])
            except Exception as e:
                print(f"{case['id']} / {name} failed: {e}")
                pred, s["failed"] = ["error"] * len(gold), s["failed"] + 1
            s["sec"] += time.perf_counter() - t
            s["gold"] += gold
            s["pred"] += pred
        t = time.perf_counter()
        try:
            m.extract_requirements(case["job"], extract_usage)
        except Exception as e:
            print(f"{case['id']} / extraction failed: {e}")
        extract_sec += time.perf_counter() - t

    n = len(cases)
    print(f"\nModel: {m.MODEL} | cases: {n} | requirements: {len(stats['pipeline']['gold'])}")
    print(f"{'method':<15}{'agree':>8}{'kappa':>8}{'sec/case':>10}{'in tok':>9}{'out tok':>9}{'failed':>8}")
    for name, s in stats.items():
        agree = sum(g == p for g, p in zip(s["gold"], s["pred"])) / len(s["gold"])
        print(f"{name:<15}{agree:>8.1%}{kappa(s['gold'], s['pred']):>8.2f}{s['sec']/n:>10.2f}"
              f"{s['usage'].input:>9}{s['usage'].output:>9}{s['failed']:>8}")
    print(f"\nExtraction step (add to pipeline for end-to-end cost): {extract_sec/n:.2f} sec/case, "
          f"{extract_usage.input} in / {extract_usage.output} out tokens")

if __name__ == "__main__":
    main()
