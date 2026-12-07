"""Parallel HTTP range download (for slow per-connection servers such as the ISIC S3 bucket).
Usage: python tools/range_download.py <url> <out file> [n_parallel] [chunk_MB]
Resumable: finished chunks are kept in <out>.parts/ and skipped on restart."""
import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor

url, out = sys.argv[1], sys.argv[2]
npar = int(sys.argv[3]) if len(sys.argv) > 3 else 48
chunk = (int(sys.argv[4]) if len(sys.argv) > 4 else 32) * 2**20
size = int([l for l in subprocess.run(['curl', '-sIL', url], capture_output=True, text=True).stdout.lower().splitlines()
            if l.startswith('content-length')][-1].split(':')[1])
parts = f'{out}.parts'; os.makedirs(parts, exist_ok=True)
ranges = [(i, s, min(s + chunk, size) - 1) for i, s in enumerate(range(0, size, chunk))]

def get(r):
    i, a, b = r; p = f'{parts}/{i:06d}'
    if os.path.exists(p) and os.path.getsize(p) == b - a + 1: return
    for _ in range(10):
        subprocess.run(['curl', '-s', '--max-time', '1800', '-r', f'{a}-{b}', '-o', p + '.tmp', url])
        if os.path.exists(p + '.tmp') and os.path.getsize(p + '.tmp') == b - a + 1:
            os.replace(p + '.tmp', p); return
    raise RuntimeError(f'chunk {i} failed')

with ThreadPoolExecutor(npar) as ex:
    for n, _ in enumerate(ex.map(get, ranges), 1):
        if n % 20 == 0: print(f'{n}/{len(ranges)} chunks', flush=True)
with open(out, 'wb') as fo:
    for i, _, _ in ranges:
        with open(f'{parts}/{i:06d}', 'rb') as fi: fo.write(fi.read())
assert os.path.getsize(out) == size
print('done', out, size)
