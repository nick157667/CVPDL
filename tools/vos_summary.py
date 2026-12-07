"""Print a table of J for every output/vos/*.json (train tuning or val results)."""
import glob, json, sys
pat = sys.argv[1] if len(sys.argv) > 1 else 'output/vos/*.json'
print('| run | videos/objects | J |\n|---|---|---|')
for f in sorted(glob.glob(pat)):
    r = json.load(open(f)); n = len(r['J_per_object'])
    vids = len({k.split('/')[0] for k in r['J_per_object']})
    print(f"| {f.split('/')[-1][:-5]} | {vids}/{n} | {100 * r['J_mean']:.1f} |")
