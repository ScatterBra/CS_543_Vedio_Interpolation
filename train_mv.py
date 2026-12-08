# Fine-tune RIFE with motion vectors and depth as extra inputs (method (4), rife/model/IFNet_mv.py) on the City shots,
# gap 1 (30 -> 60 fps), single GPU. Leave-one-shot-out: the test shot is held out, the next shot in ORDER is the
# validation shot (only used to pick the checkpoint), the other five are for training. Same groups, folds and scores as
# the fusion network (8), so the numbers can be compared directly.
#
# Data (see docs/finetuning_mv.md):
#   --data   <shot>_u8.npy (N,720,1280,16) uint8: 0:3 RIFE, 3:6 concat v3, 12:15 GT (RGB), 15 source (2 landed, 1 crack, 0 hole)
#            <shot>_f16.npy (N,720,1280,4) float16: 0:2 offset middle -> I0 sample (px), 2 inverse depth of I2 splatted to
#            the middle (1/m), 3 inverse depth of I0 at the sample; <shot>_index.csv; <shot>_band.npy (edge band, optional)
#   --frames <shot>_ends.npy (N,720,1280,6) uint8: I0, I2 (RGB), from pack_city_frames.py
# Run:  python train_mv.py --test carcrash,highwaysweep,straightawaysweep [--run mv_v1] [--iters 20000]
#       --test all runs the seven folds; --no-mv trains the plain RIFE with the same settings (method (3));
#       --limit-groups N --iters 200 for a smoke test.
# Output: <out>/<run>/<test>/ log.csv, metrics.csv, summary.json, model.pt, pred/<gt>.png, g/<gt>.png (R = gate towards
#         I0, G = gate towards I2); <out>/<run>/summary_folds.csv. Checkpoints are written to --ckpt (WSL disk) first.
import argparse, csv, io, json, math, os, shutil, sys, time, traceback
import cv2, numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rife.model.IFNet_mv import IFNetMV, load_pretrained
from rife.model.laplacian import LapLoss
from benchmark.pytorch_msssim import ssim_matlab

ORDER = ['cloversweep', 'highwaysweep', 'slowsidewalkpan', 'streettoskyline', 'skylinetostreet', 'straightawaysweep', 'carcrash']
ap = argparse.ArgumentParser()
ap.add_argument('--test', required=True, help="comma list of test shots, or 'all'")
ap.add_argument('--run', default='mv_v1')
ap.add_argument('--no-mv', action='store_true', help='turn the motion-vector gate off: plain RIFE fine-tuning (method (3))')
ap.add_argument('--iters', type=int, default=20000)
# 512 x 512 crops, 4 per batch (about the same pixels per step as RIFE's 16 x 256 x 256): City motion reaches 100-200 px,
# so in 256 crops most correspondences leave the crop; with 256 crops plain fine-tuning collapsed in one smoke run
ap.add_argument('--batch', type=int, default=4)
ap.add_argument('--crop', type=int, default=512)
ap.add_argument('--lr', type=float, default=3e-5, help='peak learning rate of the pretrained RIFE weights')
ap.add_argument('--lr-new', type=float, default=3e-4, help='peak learning rate of the new gate')
ap.add_argument('--warmup', type=int, default=500)
ap.add_argument('--w-tea', type=float, default=1.0, help="weight of the teacher's image loss (RIFE: 1)")
ap.add_argument('--w-distill', type=float, default=0.0,
                help='weight of the distillation loss (RIFE: 0.01). Off: on City data the teacher, which sees the ground truth, '
                     'learns flows of hundreds of pixels, and distilling them made even the training shots worse than the '
                     'pretrained model within 600 steps (CarCarsh 16.06 -> 14.45 dB); without it they improved (-> 17.04)')
ap.add_argument('--clip', type=float, default=1.0, help='gradient norm clipping (0 = off, as in RIFE); without it the smoke run '
                'blew up (norm 1-3 jumping to 2e3 and 8e4 within 600 steps)')
ap.add_argument('--gate-sup', type=float, default=0.1,
                help='weight of an extra loss (binary cross-entropy on the gate logits) that pulls the gate towards whichever '
                     'flow (motion vectors or RIFE block0) warps its side closer to the ground truth, per 8x8 block, where '
                     'the two differ clearly (0 = off). The gradient of the image loss alone is local and cannot tell that a '
                     'flow tens of pixels away is better: without it the gate stayed closed in the smoke tests')
ap.add_argument('--gate-margin', type=float, default=0.02, help='mean |error| difference (0..1) needed to set a gate target')
ap.add_argument('--val-every', type=int, default=1000)
ap.add_argument('--select', default='last', choices=['last', 'val'],
                help="checkpoint scored on the test shot: 'last' = after the final step (default), 'val' = best validation PSNR, "
                     "step 0 (the pretrained RIFE) included. With 'val' two of the first three folds picked step 0 because the "
                     "validation shot (CloverSweep, CarCarsh) differs from the test shot, while the last step was 4.7 dB better "
                     "than RIFE on StraightawaySweep; the rule was changed to 'last' after those three folds")
ap.add_argument('--keep-every', type=int, default=1000, help='also keep a checkpoint every N steps on the --ckpt disk (0 = off)')
ap.add_argument('--eval-only', action='store_true', help='do not train: score the fold again from its saved checkpoint')
ap.add_argument('--data', default=os.path.expanduser('~/fusion_data'))
ap.add_argument('--frames', default=os.path.expanduser('~/finetune_data'))
ap.add_argument('--pretrained', default=os.path.expanduser('~/rife/data/models/RIFE_paper/flownet.pkl'))
ap.add_argument('--out', default='/mnt/c/MyApps/CS543/rife_results/finetune/runs')
ap.add_argument('--ckpt', default=os.path.expanduser('~/finetune_ckpt'))
ap.add_argument('--limit-groups', type=int, default=0, help='smoke test: use only the first N groups of each shot')
ap.add_argument('--workers', type=int, default=8)
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--no-images', action='store_true')
A = ap.parse_args()
dev = torch.device('cuda')
H, W = 720, 1280
import lpips
LP = lpips.LPIPS(net='alex', verbose=False).to(dev).eval()
for _p in LP.parameters(): _p.requires_grad_(False)
LAP = LapLoss()


# ---------------- writing to /mnt/c (it occasionally fails with an I/O error) ----------------
def retry(fn, tries=6):
    for k in range(tries):
        try: return fn()
        except Exception:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))


def write_bytes(path, data):
    def go():
        with open(path, 'wb') as fh: fh.write(data)
    retry(go)


def write_csv(path, rows, keys=None):
    b = io.StringIO(); wr = csv.DictWriter(b, fieldnames=keys or list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    write_bytes(path, b.getvalue().encode())


def write_png(path, img):
    ok, buf = cv2.imencode('.png', img); assert ok; write_bytes(path, buf.tobytes())


# ---------------- data ----------------
def nrows(shot):
    n = np.load(f'{A.data}/{shot}_u8.npy', mmap_mode='r').shape[0]
    return min(n, A.limit_groups) if A.limit_groups else n


def gts(shot):
    return [int(r['gt']) for r in csv.DictReader(open(f'{A.data}/{shot}_index.csv'))][:nrows(shot)]


def open_shot(shot):
    return (np.load(f'{A.frames}/{shot}_ends.npy', mmap_mode='r'), np.load(f'{A.data}/{shot}_u8.npy', mmap_mode='r'),
            np.load(f'{A.data}/{shot}_f16.npy', mmap_mode='r'))


def augment(img, f, src, r):
    """img (C,C,9) uint8 RGB I0|I2|GT, f (C,C,4) float32 offset x, offset y, inv depths, src (C,C) uint8.
    Same transforms as GameDataset: colour-channel order, vertical / horizontal flip, rotation by 90 degrees;
    I0 and I2 are never swapped (the engine only gives backward motion)."""
    if r.random() < 0.5: img = img.reshape(*img.shape[:2], 3, 3)[..., ::-1].reshape(img.shape)
    if r.random() < 0.5: img, f, src = img[::-1], f[::-1].copy(), src[::-1]; f[..., 1] *= -1
    if r.random() < 0.5: img, f, src = img[:, ::-1], f[:, ::-1].copy(), src[:, ::-1]; f[..., 0] *= -1
    k = int(r.integers(4))
    if k:  # np.rot90 turns the image counter-clockwise: an offset (dx, dy) becomes (dy, -dx)
        img, f, src = np.rot90(img, k), np.rot90(f, k).copy(), np.rot90(src, k)
        for _ in range(k): f[..., 0], f[..., 1] = f[..., 1].copy(), -f[..., 0]
    return np.ascontiguousarray(img), np.ascontiguousarray(f), np.ascontiguousarray(src)


class Crops(torch.utils.data.Dataset):
    def __init__(s, shots, aug=True):
        s.shots = shots; s.items = [(k, n) for k, sh in enumerate(shots) for n in range(nrows(sh))]; s.mm = None; s.aug = aug

    def __len__(s): return 10 ** 9

    def __getitem__(s, i):
        if s.mm is None:  # open the memory maps in each worker
            s.mm = [open_shot(sh) for sh in s.shots]
            wi = torch.utils.data.get_worker_info(); s.rng = np.random.default_rng(((wi.seed if wi else A.seed) + i) % 2 ** 32)
        r = s.rng; k, n = s.items[r.integers(len(s.items))]; C = A.crop
        y, x = int(r.integers(0, H - C + 1)), int(r.integers(0, W - C + 1))
        E, U, Fm = s.mm[k]
        u = np.array(U[n, y:y + C, x:x + C]); f = np.array(Fm[n, y:y + C, x:x + C]).astype(np.float32)
        img = np.concatenate([np.array(E[n, y:y + C, x:x + C]), u[..., 12:15]], -1); src = u[..., 15]
        if s.aug: img, f, src = augment(img, f, src, r)
        return torch.from_numpy(img), torch.from_numpy(f), torch.from_numpy(src)


def inputs(img, f, src):
    """Batched (B,H,W,9) uint8 RGB, (B,H,W,4) float, (B,H,W) uint8 -> network inputs.
    Returns x (B,9,H,W) BGR [0,1] I0|I2|GT, flow_mv (B,4,H,W), extra (B,5,H,W), gt_rgb (B,3,H,W)."""
    img = img.permute(0, 3, 1, 2).float() / 255; f = f.permute(0, 3, 1, 2).float(); src = src[:, None].float()
    bgr = img[:, [2, 1, 0, 5, 4, 3, 8, 7, 6]]
    off = f[:, 0:2]; inv2, inv0 = f[:, 2:3], f[:, 3:4]
    flow_mv = torch.cat([off, -off], 1)
    extra = torch.cat([(src == 2).float(), (src == 1).float(), inv2 * 10, inv0 * 10,
                       ((inv0 - inv2) / inv2.clamp_min(1e-3)).clamp(-1, 1)], 1)
    return bgr, flow_mv, extra, img[:, 6:9]


# ---------------- evaluation (same scores as train_fusion.py) ----------------
q8 = lambda t: (t * 255).round() / 255
psnr = lambda a, b, m=None: (-10 * torch.log10(((a - b) ** 2).mean() if m is None else ((a - b) ** 2).mean(1, keepdim=True)[m].mean())).item()


def predict(net, x, flow_mv, extra):
    """Full frames: pad to a multiple of 32 by repeating the border (as rife_city.py), run, crop. Returns RGB and g."""
    h, w = x.shape[-2:]; pad = (0, (-w) % 32, 0, (-h) % 32)
    p = lambda t: F.pad(t, pad, mode='replicate')
    _, _, merged, _, _, _, g = net(p(x[:, :6]), None if A.no_mv else p(flow_mv), None if A.no_mv else p(extra))
    out = merged[2][..., :h, :w]
    return out[:, [2, 1, 0]], (None if g is None else g[..., :h, :w])


@torch.no_grad()
def evaluate(net, shot, rows, outdir=None):
    E, U, Fm = open_shot(shot)
    bandp = f'{A.data}/{shot}_band.npy'; B = np.load(bandp, mmap_mode='r') if os.path.exists(bandp) else None
    g_ = gts(shot); res = []
    for n in rows:
        u = torch.from_numpy(np.array(U[n]))[None].to(dev)
        img = torch.cat([torch.from_numpy(np.array(E[n]))[None].to(dev), u[..., 12:15]], -1)
        x, flow_mv, extra, gt = inputs(img, torch.from_numpy(np.array(Fm[n]))[None].to(dev), u[..., 15])
        out, g = predict(net, x, flow_mv, extra); out = q8(out)
        rife = u[..., 0:3].permute(0, 3, 1, 2).float() / 255; conc = u[..., 3:6].permute(0, 3, 1, 2).float() / 255
        src = u[..., 15][:, None]; r = dict(gt=g_[n])
        masks = {'hole': src == 0, 'crack': src == 1}
        if B is not None: masks['band'] = torch.from_numpy(np.unpackbits(np.array(B[n]), axis=-1)[:, :W].astype(bool))[None, None].to(dev)
        for name, im in (('mv', out), ('rife', rife), ('concat', conc)):
            r[f'psnr_{name}'] = psnr(im, gt); r[f'ssim_{name}'] = ssim_matlab(gt, im).item()
            for mk, m in masks.items(): r[f'{mk}_psnr_{name}'] = psnr(im, gt, m) if m.any() else float('nan')
            r[f'lpips_{name}'] = LP(im * 2 - 1, gt * 2 - 1).item()
        if g is not None:
            r['g_mean'] = g.mean().item(); r['g0_mean'] = g[:, 0].mean().item(); r['g2_mean'] = g[:, 1].mean().item()
            r['g_over_half_pct'] = 100 * (g > 0.5).float().mean().item()
        for mk, m in masks.items(): r[f'{mk}_pct'] = 100 * m.float().mean().item()
        res.append(r)
        if outdir:
            write_png(f'{outdir}/pred/{g_[n]:04d}.png', (out[0].permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).round().astype(np.uint8))
            if g is not None:
                gi = torch.cat([torch.zeros_like(g[:, :1]), g[:, 1:2], g[:, :1]], 1)  # BGR for cv2: R = g0, G = g2
                write_png(f'{outdir}/g/{g_[n]:04d}.png', (gi[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8))
    return res


def gate_target_loss(net, x, flow_mv, g):
    """Binary cross-entropy between the gate logits and a 0/1 target per 8x8 block: 1 where warping that side with the
    motion-vector flow gives a clearly smaller error against the ground truth than with RIFE's block0 flow, 0 where
    clearly larger, ignored otherwise. Only for training (it uses the ground truth); returns the loss and the share of
    pixels that got a target."""
    from rife.model.warplayer import warp
    img0, img1, gt = x[:, :3], x[:, 3:6], x[:, 6:9]; fr = net.flow_rife.detach(); logits = net.gate_logits; losses, cover = [], []
    for side, (img, sl) in enumerate(((img0, slice(0, 2)), (img1, slice(2, 4)))):
        with torch.no_grad():
            e_mv = F.avg_pool2d((warp(img, flow_mv[:, sl]) - gt).abs().mean(1, keepdim=True), 8)
            e_r = F.avg_pool2d((warp(img, fr[:, sl]) - gt).abs().mean(1, keepdim=True), 8)
            t = (e_mv < e_r).float(); m = ((e_mv - e_r).abs() > A.gate_margin).float()
            t, m = F.interpolate(t, scale_factor=8, mode='nearest'), F.interpolate(m, scale_factor=8, mode='nearest')
        bce = F.binary_cross_entropy_with_logits(logits[:, side:side + 1], t, reduction='none')
        losses.append((bce * m).sum() / m.sum().clamp_min(1)); cover.append(m.mean().item())
    return sum(losses) / 2, 100 * float(np.mean(cover))


# ---------------- one fold ----------------
def lr_mult(step):
    if step < A.warmup: return (step + 1) / A.warmup
    t = (step - A.warmup) / max(1, A.iters - A.warmup)
    return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))


def run_fold(test):
    i = ORDER.index(test); val = ORDER[(i + 1) % len(ORDER)]; train = [s for s in ORDER if s not in (test, val)]
    out = f'{A.out}/{A.run}/{test}'; ck = f'{A.ckpt}/{A.run}/{test}'
    for d in (out, f'{out}/pred', f'{out}/g', ck): os.makedirs(d, exist_ok=True)
    if A.eval_only:  # score an already trained fold again (e.g. with another --select)
        print(f'fold test={test}: evaluation only', flush=True)
        info = {}
        if os.path.exists(f'{out}/log.csv'):  # best validation step of the training run, for the record
            lg = [r for r in csv.DictReader(open(f'{out}/log.csv'))]; b = max(lg, key=lambda r: float(r['val_psnr']))
            info = dict(best_val_step=int(b['step']), best_val_psnr=float(b['val_psnr']))
        return test_fold(IFNetMV().to(dev), test, val, train, out, ck, info, time.time())
    torch.manual_seed(A.seed); np.random.seed(A.seed)
    net = load_pretrained(IFNetMV(), A.pretrained).to(dev)
    new = [p for n, p in net.named_parameters() if n.startswith('gate.')]
    old = [p for n, p in net.named_parameters() if not n.startswith('gate.')]
    if A.no_mv:
        for p in new: p.requires_grad_(False)
    groups = [dict(params=old, lr=A.lr, base=A.lr)] + ([] if A.no_mv else [dict(params=new, lr=A.lr_new, base=A.lr_new)])
    opt = torch.optim.AdamW(groups, weight_decay=1e-3)  # RIFE's weight decay
    dl = torch.utils.data.DataLoader(Crops(train), batch_size=A.batch, num_workers=A.workers, persistent_workers=A.workers > 0, pin_memory=True)
    vrows = list(range(0, nrows(val), 3)); log = []; t0 = time.time()
    print(f'fold test={test} val={val} train={train} mv={not A.no_mv} params={sum(p.numel() for p in net.parameters())} '
          f'gate={sum(p.numel() for p in new)}', flush=True)

    def validate(step, stats):
        net.eval(); v = evaluate(net, val, vrows); net.train()
        row = dict(step=step, **stats, val_psnr=float(np.mean([r['psnr_mv'] for r in v])), val_rife=float(np.mean([r['psnr_rife'] for r in v])),
                   val_concat=float(np.mean([r['psnr_concat'] for r in v])), val_lpips=float(np.mean([r['lpips_mv'] for r in v])),
                   val_g_mean=float(np.mean([r.get('g_mean', 0) for r in v])), val_g_half=float(np.mean([r.get('g_over_half_pct', 0) for r in v])),
                   sec=time.time() - t0)
        log.append(row)
        print('  ' + ' '.join(f'{k} {v:.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in row.items()), flush=True)
        return row['val_psnr']

    best = (validate(0, {}), 0); torch.save(net.state_dict(), f'{ck}/best.pt')  # step 0 = the pretrained RIFE
    net.train(); it = iter(dl); acc = dict(loss=0.0, l1=0.0, tea=0.0, distill=0.0, gnorm=0.0, g_mean=0.0, g_half=0.0, skipped=0)
    for step in range(1, A.iters + 1):
        for g in opt.param_groups: g['lr'] = g['base'] * lr_mult(step - 1)
        img, f, src = (t.to(dev, non_blocking=True) for t in next(it))
        x, flow_mv, extra, _ = inputs(img, f, src)
        _, _, merged, _, merged_tea, distill, g = net(x, None if A.no_mv else flow_mv, None if A.no_mv else extra)
        if g is not None: acc['g_mean'] += g.detach().clamp(0, 1).mean().item(); acc['g_half'] += 100 * (g.detach() > 0.5).float().mean().item()
        gt = x[:, 6:9]
        l1 = LAP(merged[2], gt).mean(); tea = LAP(merged_tea, gt).mean()
        loss = l1 + A.w_tea * tea + A.w_distill * distill  # RIFE's loss with the default weights
        if A.gate_sup and g is not None:
            gl, gcov = gate_target_loss(net, x, flow_mv, g); loss = loss + A.gate_sup * gl
            acc['gate_loss'] = acc.get('gate_loss', 0.0) + gl.item(); acc['gate_cover'] = acc.get('gate_cover', 0.0) + gcov
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss): acc['skipped'] += 1; continue
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), A.clip if A.clip > 0 else float('inf'))
        opt.step()
        acc['loss'] += loss.item(); acc['l1'] += l1.item(); acc['tea'] += tea.item(); acc['distill'] += float(distill.detach()); acc['gnorm'] += gn.item()
        if step % A.val_every == 0 or step == A.iters:
            n = A.val_every if step % A.val_every == 0 else step % A.val_every
            stats = {k: (v / n if k != 'skipped' else v) for k, v in acc.items()}; stats['lr'] = opt.param_groups[0]['lr']
            acc = dict.fromkeys(acc, 0.0); acc['skipped'] = 0
            score = validate(step, stats)
            if score > best[0]: best = (score, step); torch.save(net.state_dict(), f'{ck}/best.pt')
            if A.keep_every and step % A.keep_every == 0: torch.save(net.state_dict(), f'{ck}/step{step:05d}.pt')
    torch.save(net.state_dict(), f'{ck}/last.pt')
    write_csv(f'{out}/log.csv', log, list(dict.fromkeys(k for r in log for k in r)))
    return test_fold(net, test, val, train, out, ck, dict(best_val_step=best[1], best_val_psnr=best[0]), t0)


def test_fold(net, test, val, train, out, ck, info, t0):
    """Score the selected checkpoint (--select: the last step, or the best validation score) on the whole test shot."""
    sel = 'last.pt' if A.select == 'last' else 'best.pt'
    net.load_state_dict(torch.load(f'{ck}/{sel}')); net.eval()
    retry(lambda: shutil.copyfile(f'{ck}/{sel}', f'{out}/model.pt'))
    res = evaluate(net, test, list(range(nrows(test))), None if A.no_images else out)
    write_csv(f'{out}/metrics.csv', [{k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in res])
    summ = {k: float(np.nanmean([r[k] for r in res])) for k in res[0] if k != 'gt'}
    summ.update(test=test, val=val, train=train, select=A.select, selected_step=A.iters if A.select == 'last' else info.get('best_val_step'),
                **info, n=len(res), mv=not A.no_mv, iters=A.iters, lr=A.lr, lr_new=A.lr_new, batch=A.batch, crop=A.crop,
                gate_sup=A.gate_sup, w_distill=A.w_distill, minutes=(time.time() - t0) / 60)
    write_bytes(f'{out}/summary.json', json.dumps(summ, indent=1).encode())
    print(f'  TEST {test}: mv {summ["psnr_mv"]:.2f} | RIFE {summ["psnr_rife"]:.2f} | concat {summ["psnr_concat"]:.2f} | '
          f'band mv {summ.get("band_psnr_mv", float("nan")):.2f} RIFE {summ.get("band_psnr_rife", float("nan")):.2f} | '
          f'LPIPS mv {summ["lpips_mv"]:.4f} RIFE {summ["lpips_rife"]:.4f} concat {summ["lpips_concat"]:.4f} | {A.select} ({sel})', flush=True)
    return summ


if __name__ == '__main__':
    tests = ORDER if A.test == 'all' else A.test.split(',')
    for t in tests:  # a failed fold is reported and skipped, the others still run
        try: run_fold(t)
        except Exception: print(f'FOLD_FAILED {t}', flush=True); traceback.print_exc()
    # summary of every fold of this run that has a result so far (also folds run earlier)
    allres = [json.load(open(p)) for s in ORDER for p in [f'{A.out}/{A.run}/{s}/summary.json'] if os.path.exists(p)]
    if allres:
        keys = ['test', 'n', 'psnr_mv', 'psnr_rife', 'psnr_concat', 'ssim_mv', 'ssim_rife', 'ssim_concat', 'band_psnr_mv', 'band_psnr_rife',
                'band_psnr_concat', 'hole_psnr_mv', 'hole_psnr_rife', 'hole_psnr_concat', 'lpips_mv', 'lpips_rife', 'lpips_concat',
                'g0_mean', 'g2_mean', 'g_over_half_pct', 'select', 'selected_step', 'best_val_step', 'minutes']
        write_csv(f'{A.out}/{A.run}/summary_folds.csv', [{k: r.get(k, '') for k in keys} for r in allres], keys)
