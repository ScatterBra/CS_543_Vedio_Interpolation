# Pack the two input frames (I0, I2) of every gap-1 group into one uint8 memory map per shot, so that training can
# read 256x256 crops without decoding 720p PNGs. The groups and their order are those of the fusion export
# (<shot>_index.csv), so row n here is row n of <shot>_u8.npy / <shot>_f16.npy (GT, concat v3 offset, depth, ...).
# Run in WSL:  ~/rife/.venv/bin/python pack_city_frames.py [shot ...] [--fusion ~/fusion_data] [--png /mnt/c/MyApps/CS543/PNG]
#              [--out ~/finetune_data]
# Writes <out>/<shot>_ends.npy  (N, 720, 1280, 6) uint8, RGB: 0:3 = I0, 3:6 = I2.
# Every 10th group the GT PNG is compared with channels 12:15 of <shot>_u8.npy and must be identical.
import argparse, csv, os, time, numpy as np, cv2
from multiprocessing import Pool

NAMES = {'cloversweep': 'CloverSweep', 'highwaysweep': 'HighwaySweep', 'slowsidewalkpan': 'SlowSidewalkPan',
         'streettoskyline': 'StreetToSkyline', 'skylinetostreet': 'SkylineToStreet', 'straightawaysweep': 'StraightawaySweep',
         'carcrash': 'CarCarsh'}
ap = argparse.ArgumentParser()
ap.add_argument('shots', nargs='*', default=list(NAMES))
ap.add_argument('--fusion', default=os.path.expanduser('~/fusion_data'))
ap.add_argument('--png', default='/mnt/c/MyApps/CS543/PNG')
ap.add_argument('--out', default=os.path.expanduser('~/finetune_data'))
ap.add_argument('--workers', type=int, default=8)
A = ap.parse_args()
os.makedirs(A.out, exist_ok=True)


def rgb(path):
    for k in range(5):  # reads from /mnt/c occasionally fail; try again
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is not None: return im[..., ::-1]
        time.sleep(1 + k)
    raise IOError(path)


def load(job):
    shot, n, a, b, c = job
    d = f'{A.png}/City_{NAMES[shot]}'
    ends = np.concatenate([rgb(f'{d}/{a:04d}.png'), rgb(f'{d}/{c:04d}.png')], -1)
    gt = rgb(f'{d}/{b:04d}.png') if n % 10 == 0 else None
    return n, ends, gt


for shot in A.shots:
    rows = [(int(r['row']), int(r['i0']), int(r['gt']), int(r['i2'])) for r in csv.DictReader(open(f'{A.fusion}/{shot}_index.csv'))]
    assert [r[0] for r in rows] == list(range(len(rows)))
    U = np.load(f'{A.fusion}/{shot}_u8.npy', mmap_mode='r'); assert U.shape[0] == len(rows)
    H, W = U.shape[1:3]
    tmp = f'{A.out}/{shot}_ends.npy.part'
    E = np.lib.format.open_memmap(tmp, 'w+', np.uint8, (len(rows), H, W, 6))
    t0 = time.time(); bad = 0
    with Pool(A.workers) as pool:
        for n, ends, gt in pool.imap_unordered(load, [(shot, *r) for r in rows], chunksize=4):
            E[n] = ends
            if gt is not None and not np.array_equal(gt, U[n, :, :, 12:15]): bad += 1; print(f'  GT MISMATCH {shot} row {n}', flush=True)
    E.flush(); del E
    if bad: raise SystemExit(f'{shot}: {bad} GT mismatches, not renaming {tmp}')
    os.replace(tmp, f'{A.out}/{shot}_ends.npy')
    print(f'{shot}: {len(rows)} groups packed, GT checked on {len(rows[::10])} groups, {time.time() - t0:.0f}s', flush=True)
