"""Fixed metadata draws and source-disjoint basket construction."""
import hashlib
import math
from collections import defaultdict

SEEDS = (104729, 104743, 104759)


def draw(image_id, field):
    digest = hashlib.sha256(f'laundry-final-v1|{image_id}|{field}'.encode()).digest()
    return int.from_bytes(digest[:8], 'big') / 2**64


def assign_metadata(image_id, materials):
    choices = sorted(materials)
    color_draw = draw(image_id, 'color')
    color = 'white' if color_draw < .25 else 'light' if color_draw < .60 else 'dark'
    temp = draw(image_id, 'preferred_temp')
    return dict(material=choices[min(int(draw(image_id, 'material') * len(choices)), len(choices)-1)],
                color=color, preferred_temp=30 if temp < .55 else 40 if temp < .90 else 50,
                prefer_bleach=color == 'white' and draw(image_id, 'prefer_bleach') < .20)


def panel_members(images, n=8):
    groups = defaultdict(list)
    for image, group in images.items():
        groups[group].append(image)
    if len(groups) < n:
        raise ValueError('Fewer groups than panels')
    panels = [[] for _ in range(n)]
    for group in sorted(groups, key=lambda g: (-len(groups[g]), g)):
        smallest = min(range(n), key=lambda i: (len(panels[i]), i))
        panels[smallest].extend(sorted(groups[group]))
    return panels


def baskets(panels, seed):
    for panel, ids in enumerate(panels):
        ordered = sorted(ids, key=lambda i: hashlib.sha256(f'{seed}|{i}'.encode()).digest())
        n = math.ceil(len(ids)/12)
        size, extra = divmod(len(ids), n)
        start = 0
        for basket in range(n):
            end = start + size + int(basket < extra)
            yield panel, f'{seed}-{panel:02d}-{basket:03d}', ordered[start:end]
            start = end
