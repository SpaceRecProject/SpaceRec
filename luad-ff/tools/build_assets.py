"""Build coordinate-aligned, full-resolution H&E / Cellpose type tile pyramids.

Run on an allocated compute node. Existing successful sections are resumable.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import csv
import json
import math
import os
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SPACEREC_ROOT', str(HERE.parents[2])))
sys.path.insert(0, str(HERE / 'runtime'))
import cv2
import ijson
import numpy as np
from PIL import Image
import tifffile

RESULTS = ROOT / 'experiment/MOE_phi_rctd_ref_singlel_finetune_mu/results/luad_ff'
SITE = Path(os.environ.get('SPACEREC_SITE', str(HERE / 'publish/luad-ff')))
TILE = 1024
cv2.setNumThreads(1)


def dump(path, data):
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(data, separators=(',', ':'), allow_nan=False) + '\n')
    temporary.replace(path)


def pyramid(image, destination, kind, palette=None):
    h, w = image.shape[:2]
    max_level = max(0, math.ceil(math.log2(max(w, h) / TILE)))
    levels = [None] * (max_level + 1)
    for level in range(max_level, -1, -1):
        hh, ww = image.shape[:2]
        folder = destination / str(level)
        folder.mkdir(parents=True, exist_ok=True)
        levels[level] = dict(width=ww, height=hh, columns=math.ceil(ww/TILE), rows=math.ceil(hh/TILE))
        for y in range(0, hh, TILE):
            for x in range(0, ww, TILE):
                tile = Image.fromarray(image[y:y+TILE, x:x+TILE])
                path = folder / f'{x//TILE}_{y//TILE}'
                if kind == 'he':
                    tile.save(path.with_suffix('.jpg'), quality=84, subsampling=2)
                else:
                    tile = tile.convert('P')
                    tile.putpalette(palette)
                    tile.save(path.with_suffix('.png'), transparency=0, compress_level=6)
        if level:
            size = (math.ceil(w / 2**(max_level-level+1)), math.ceil(h / 2**(max_level-level+1)))
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if kind == 'he' else cv2.INTER_NEAREST)
    return levels


def build(sample, source):
    start = time.monotonic()
    summary = json.loads((source/'summary.json').read_text())
    assert summary['complete'] and summary['validated']
    colors = json.loads((source/'cell_type_colors.json').read_text())
    image_path = ROOT / f'resources/luad_ff/{sample}/he/he.tif'
    target = SITE / 'assets' / sample
    target.mkdir(parents=True, exist_ok=True)
    record_path = target / 'slide.json'
    signature = dict(source=str(source.resolve().relative_to(ROOT)), summary_mtime=(source/'summary.json').stat().st_mtime_ns,
                     geojson_mtime=(source/'cell_types.geojson').stat().st_mtime_ns,
                     he_mtime=image_path.stat().st_mtime_ns, version=2)
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get('signature') == signature:
            print(f'{sample}: already built', flush=True)
            return record
    image = tifffile.memmap(image_path, mode='r')
    h, w = image.shape[:2]
    assert image.dtype == np.uint8 and image.shape[2] == 3
    print(f'{sample}: H&E {w}x{h}, {summary["n_polygons"]} polygons', flush=True)
    thumbnail = cv2.resize(image, (round(w*min(1,512/w)), round(h*min(1,512/w))), interpolation=cv2.INTER_AREA)
    Image.fromarray(thumbnail).save(target/'thumbnail.jpg', quality=85)
    levels = pyramid(image, target/'he', 'he')
    image._mmap.close()
    overlay = np.zeros((h, w), dtype=np.uint8)
    color_indices = {label: i for i, label in enumerate(colors, 1)}
    palette = [0, 0, 0] + [channel for color in colors.values() for channel in bytes.fromhex(color.lstrip('#'))]
    palette += [0] * (768-len(palette))
    counts = {}
    with (source/'cell_types.geojson').open('rb') as handle:
        for i, feature in enumerate(ijson.items(handle, 'features.item', use_float=True), 1):
            props = feature['properties']
            label = props['predicted_label']
            counts[label] = counts.get(label, 0) + 1
            color = color_indices[label]
            geometry = feature['geometry']
            assert geometry['type'] in ('Polygon', 'MultiPolygon')
            polygons = [geometry['coordinates']] if geometry['type'] == 'Polygon' else geometry['coordinates']
            for rings in polygons:
                points = [np.rint(np.asarray(ring)).astype(np.int32) for ring in rings]
                cv2.fillPoly(overlay, points[:1], color)
                for hole in points[1:]:
                    cv2.fillPoly(overlay, [hole], 0)
    assert i == summary['n_polygons'] and counts == summary['type_counts'], (sample, i, counts)
    assert levels == pyramid(overlay, target/'types', 'types', palette)
    del overlay
    record = dict(id=sample, width=w, height=h, tileSize=TILE, levels=levels,
                  nCells=summary['n_polygons'], nPredicted=summary['n_predicted'],
                  counts=counts, colors=colors, signature=signature,
                  sourceType='SpaceRec Stage1 type probabilities averaged over Cellpose nuclear polygons',
                  coordinateSystem='original H&E full-resolution XY pixels')
    dump(record_path, record)
    print(f'{sample}: complete in {time.monotonic()-start:.1f}s', flush=True)
    return record


def main():
    SITE.mkdir(parents=True, exist_ok=True)
    candidates = []
    excluded = []
    for path in sorted(RESULTS.iterdir(), key=lambda p: p.name):
        if not path.is_dir():
            continue
        source = path/'type/cellpose_cells'
        if (source/'summary.json').exists() and json.loads((source/'summary.json').read_text()).get('complete'):
            candidates.append((path.name, source))
        else:
            excluded.append(path.name)
    records = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as executor:
        for record in executor.map(build_pair, candidates):
            records.append(record)
    dump(SITE/'manifest.json', dict(version=1, slides=records, excluded=excluded))
    print(f'COMPLETE: {len(records)} sections, {sum(r["nCells"] for r in records):,} nuclei', flush=True)


def build_pair(pair):
    return build(*pair)


if __name__ == '__main__':
    main()
