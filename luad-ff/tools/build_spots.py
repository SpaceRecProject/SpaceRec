"""Export original RCTD proportions and full-resolution Visium spot circles."""
from pathlib import Path
import csv
import json
import math
import os

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('SPACEREC_ROOT', str(HERE.parents[2])))
SITE = Path(os.environ.get('SPACEREC_SITE', str(HERE/'publish/luad-ff')))


def main():
    manifest = json.loads((SITE/'manifest.json').read_text())
    results = []
    for slide in manifest['slides']:
        sample = slide['id']
        source = ROOT/f'experiment/MOE_phi_rctd_ref_singlel_finetune_mu/results/luad_ff/{sample}/rctd/proportions.csv'
        visium = ROOT/f'resources/luad_ff/{sample}/visium'
        with (visium/'tissue_positions.csv').open() as f:
            rows = list(csv.DictReader(f))
        positions = {r['barcode']: r for r in rows}
        assert len(rows) == len(positions)
        scale = json.loads((visium/'scalefactors_json.json').read_text())
        radius = float(scale['spot_diameter_fullres'])/2
        assert math.isfinite(radius) and radius > 0
        with source.open() as f:
            reader = csv.reader(f)
            types = next(reader)[1:]
            rows = list(reader)
        assert len(types) == 13 and set(types) == set(slide['colors'])-{'No grid prediction'}
        spots = []
        sums = []
        barcodes = set()
        for row in rows:
            barcode = row[0]
            assert barcode not in barcodes
            barcodes.add(barcode)
            xy = positions[barcode]
            assert xy['in_tissue'] == '1'
            x, y = float(xy['pxl_col_in_fullres']), float(xy['pxl_row_in_fullres'])
            assert 0 <= x < slide['width'] and 0 <= y < slide['height']
            values = list(map(float,row[1:]))
            assert len(values) == len(types) and all(math.isfinite(v) and v >= 0 for v in values)
            total = sum(values)
            assert abs(total-1) < 1e-8
            sums.append(total)
            # Preserve every original double-precision proportion; the viewer normalizes
            # only floating-point roundoff when mapping a complete circle to 2*pi.
            spots.append([barcode,x,y,values])
        qc = json.loads((source.parent/'qc_summary.json').read_text())
        assert len(spots) == qc['retained_spots']
        data = dict(sample=sample, method='RCTD', radius=radius, cellTypes=types,
                    colors=[slide['colors'][t] for t in types], spots=spots,
                    source=str(source.relative_to(ROOT)),
                    coordinates='original H&E full-resolution XY pixels')
        target = SITE/'assets'/sample/'spots.json'
        target.write_text(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
        results.append(dict(sample=sample,spots=len(spots),radius=radius,
                            rowSumMin=min(sums),rowSumMax=max(sums),bytes=target.stat().st_size))
        print(f'{sample}: {len(spots)} spots, radius={radius:.4f}px',flush=True)
    result = dict(sections=len(results),spots=sum(r['spots'] for r in results),
                  bytes=sum(r['bytes'] for r in results),slides=results,
                  checks=['unique barcode join','in-tissue coordinates','original spot diameter',
                          '13 original palette colors','nonnegative finite source proportions',
                          'row sums equal one','RCTD QC count match'])
    (SITE/'spot_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(f'TOTAL: {result["sections"]} sections, {result["spots"]} spots, {result["bytes"]} bytes')


if __name__ == '__main__':
    main()
