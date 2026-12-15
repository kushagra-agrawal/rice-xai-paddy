"""Rebuild the full-size PNGs that are stored on GitHub as lossless strips.

GitHub copy only: figures larger than the web upload limit are kept as
<name>_parts/<name>_partKofN.png. This script stitches every such folder back
into <name>.png next to it (pixel-identical to the notebook output, RGB).

    python scripts/join_parts.py [results_r2]
"""
import glob, os, re, sys
from PIL import Image

root = sys.argv[1] if len(sys.argv) > 1 else 'results_r2'
for d in sorted(glob.glob(os.path.join(root, '**', '*_parts'), recursive=True)):
    base = os.path.basename(d)[:-len('_parts')]
    parts = sorted(glob.glob(os.path.join(d, base + '_part*of*.png')),
                   key=lambda q: int(re.search(r'_part(\d+)of', q).group(1)))
    tiles = [Image.open(q).convert('RGB') for q in parts]
    out = Image.new('RGB', (tiles[0].width, sum(t.height for t in tiles))); y = 0
    for t in tiles:
        out.paste(t, (0, y)); y += t.height
    target = os.path.join(os.path.dirname(d), base + '.png')
    out.save(target)
    print('rebuilt', target, f'from {len(parts)} parts')
