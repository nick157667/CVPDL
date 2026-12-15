"""Check the released JSONL pairs and reproduce all seven per-fold scores."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
METHODS = "local_only mg local_semantic cycle cycle_gate cycle_semantic cycle_semantic_gate".split()


def verify_fold(row):
    suffix = "{dataset}_s{seed}_f{fold}.jsonl".format(**row)
    with (ROOT / "local_only" / ("local_" + suffix)).open() as a, (ROOT / "final_eval" / suffix).open() as b:
        header = json.loads(next(a))
        totals = {c: [[0, 0] for _ in METHODS] for c in header["classes"]}
        count = 0
        for local, final in zip(map(json.loads, a), map(json.loads, b), strict=True):
            key, cls, scores, gated, choice = final
            assert re.fullmatch("[0-9a-f]{16}", key) and type(cls) is int
            assert local[:2] == final[:2] and len(local) == 3
            assert len(local[2]) == 1 and len(scores) == 6
            assert type(gated) is bool and type(choice) is int and -1 <= choice <= 8
            assert scores[5] == scores[2 if gated else 4]
            for total, (inter, union) in zip(totals[cls], local[2] + scores):
                assert type(inter) is type(union) is int and 0 <= inter <= union
                total[0] += inter
                total[1] += union
            count += 1
        assert count == header["n"] == int(row["episodes"])
    for i, method in enumerate(METHODS):
        score = 100 * mean(v[i][0] / max(1, v[i][1]) for v in totals.values())
        assert abs(score - float(row[method])) < 1e-6, (suffix, method, score)
    return count


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation")
    files = sorted(ROOT.glob("*/*.jsonl"))
    hashes = "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}\n" for p in files)
    assert hashes == (ROOT / "SHA256SUMS").read_text()
    with (ROOT.parent / "fold.csv").open() as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(files) == 2 * len(rows) == 122
    assert sum(map(verify_fold, rows)) == 133943
    print("OK: 122 files, 133943 paired episodes, 61 folds x 7 methods")
