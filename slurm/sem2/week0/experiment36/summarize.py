"""Summarize full and equal-count interventions without mixing their denominators."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
import sys


def summarize(folder):
    groups = defaultdict(list)
    with (folder/'layers.csv').open() as fp:
        for row in csv.DictReader(fp):
            groups[int(row['gap']), row['source']].append(row)
    results = []
    for (gap, name), rows in sorted(groups.items()):
        if len(rows) != 180:
            raise ValueError("Expected three anchors, two CFG branches and 30 layers")
        stats = {key: mean(float(r[key]) for r in rows) for key in
                 ('n_source','n_query','cfg_mae','k_rel','v_rel','attention_mae','attention_rel')}
        cross = [float(r['opposite_rel']) for r in rows if r['opposite_rel']]
        stats['opposite_rel'] = mean(cross) if cross else None
        results.append(dict(gap=gap, source=name, **stats))
        print(f"{gap:2d} {name:20} K {stats['k_rel']:.2%} V {stats['v_rel']:.2%} "
              f"attention {stats['attention_rel']:.2%}")
    with (folder/'summary.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    return results


if __name__ == '__main__':
    summarize(Path(sys.argv[1]))
