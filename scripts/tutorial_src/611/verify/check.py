"""Verification for design.md (No.611 MoLT). Same algorithms the page uses. Run: python3 check.py"""
import math

# ---------- paper arithmetic ----------
def paper():
    r = {}
    r['tok_speedup_700M'] = 400 / 232.8
    r['flop_ratio'] = 4.918 / 2.446
    r['compute_to_match'] = 232.8 / 400 * r['flop_ratio']
    r['equal_compute_tokens'] = 400 / r['flop_ratio']
    r['T6_kv_h1'] = 1 - 16.786 / 31.510; r['T6_kv_h2'] = 1 - 16.852 / 31.510
    r['T6_u_h1'] = 1 - 16.053 / 23.430;  r['T6_u_h2'] = 1 - 16.873 / 23.430
    r['T7_kv_h1'] = 1 - 0.9895 / 1.9801; r['T7_kv_h2'] = 1 - 1.0066 / 1.9801
    r['T7_u_h1'] = 1 - 0.9895 / 1.4675;  r['T7_u_h2'] = 1 - 0.9966 / 1.4675
    r['HkvH_S'] = 3.540e6 / 12 / (2 * 768)      # 推定: memory proj params per layer = 2 D Hkv h
    r['qwen_param_pct'] = (755.54 - 752.39) / 752.39
    for k, v in r.items(): print(f'{k:22s} {v:.4f}')
    assert abs(r['equal_compute_tokens'] - 198.9) < 0.05
    assert abs(r['HkvH_S'] - 192) < 0.5
    return r

# ---------- C1 visibility ----------
L1, T1 = 4, 6
def visible(variant, depth, r1, l, t):
    """Return list of (panel, row, j, kind). panel: 'cur'|'prev'; row: layer int or 'z'.
    variant: loop|R|KV|UD ; depth: none|cur|xlayer|xloop ; r1: True if loop 1."""
    out = []
    if variant == 'UD':                                   # U-MoLT decoder query (Eq. 6)
        return [('cur', 'z', j, 'dec') for j in range(t + 1)]
    if variant in ('loop', 'R'):
        out += [('cur', l, j, 'seq') for j in range(t + 1)]               # S_X, j<=t
        if variant == 'R':
            if depth in ('xlayer', 'xloop'): out += [('cur', k, t, 'dcur') for k in range(l)]   # D_cur^{<l}
            if depth == 'xloop' and not r1: out += [('prev', k, t, 'dprev') for k in range(L1)]
        return out
    # KV (= U-MoLT encoder)
    if r1: out += [('cur', l, j, 'seq') for j in range(t)]               # loop 1: current-loop seq KV j<t
    else:  out += [('prev', 'z', j, 'mem') for j in range(t)]             # S_mem from z^{r-1}, j<t
    if depth == 'cur': out += [('cur', l, t, 'dcur')]
    if depth in ('xlayer', 'xloop'): out += [('cur', k, t, 'dcur') for k in range(l + 1)]
    if depth == 'xloop' and not r1: out += [('prev', k, t, 'dprev') for k in range(L1)]
    return out

def same_pos_dep(variant, depth):     # evaluated for feedback loops r>1
    if variant in ('loop', 'R'): return True            # residual: X^{r,0}_t = z^{r-1}_t
    return depth == 'xloop'          # KV and UD (UD: depth = encoder setting)
def mol_ok(variant, depth): return variant in ('KV', 'UD') and depth != 'xloop'

def c1():
    print('\nC1 counts (L=4,T=6), r>1')
    cfg = [('loop', 'none'), ('R', 'xlayer'), ('R', 'xloop'), ('KV', 'none'), ('KV', 'cur'), ('KV', 'xlayer'), ('KV', 'xloop'), ('UD', 'cur'), ('UD', 'xlayer'), ('UD', 'xloop')]
    for v, d in cfg:
        print(f'{v:4s} {d:7s}', [len(visible(v, d, False, 2, 3)), len(visible(v, d, False, 0, 0)), len(visible(v, d, False, 3, 5))],
              'r1:', len(visible(v, d, True, 2, 3)), 'samepos', same_pos_dep(v, d), 'MoL', mol_ok(v, d))
    assert len(visible('R', 'xloop', False, 2, 3)) == 10 and len(visible('KV', 'xlayer', False, 2, 3)) == 6
    assert len(visible('KV', 'none', False, 0, 0)) == 0      # empty KV set guard

# ---------- C2 recurrence toy ----------
E = [0.27, -0.12, 0.09, 0.36, -0.24, 0.15, -0.33, 0.06, 0.21, -0.18]   # scalar "embeddings" e_t
G, BETA, LAM = 1.5, 1.0, 1.0
EPS = 1e-12                       # numeric check mark threshold (page uses the same)      # output gain, own-KV logit offset, recency bias per step
def attn(q, src):                 # src: list of (key, bias, value); one softmax over all sources
    s = [q * k + b for k, b, _ in src]; m = max(s); w = [math.exp(x - m) for x in s]
    return sum(wi * v for wi, (_, _, v) in zip(w, src)) / sum(w)
def step(e_t, t, prefix, own):    # z = tanh(e_t + G * attn); prefix values j<t, own KV at t
    src = [(prefix[j], -LAM * (t - 1 - j), prefix[j]) for j in range(t)] + [(own, -BETA, own)]
    return math.tanh(e_t + G * attn(e_t, src))
def F(t, e, mem):                 # loop-KV feedback map F_t (Eq. 9): memory z^{r-1}_{j<t} + own KV e_t
    return step(e[t], t, mem, e[t])
def loop1(e):                     # first loop: current-loop sequence KV e_{j<t} + own
    return [step(e[t], t, e, e[t]) for t in range(len(e))]
def resid(e, z):                  # Loop Model loop r>1: input z^{r-1}_t, sequence KV z^{r-1}_{j<=t}
    return [math.tanh(z[t] + G * attn(z[t], [(z[j], -LAM * (t - 1 - j), z[j]) for j in range(t)] + [(z[t], -BETA, z[t])])) for t in range(len(z))]
def mol(e):
    s = []
    for t in range(len(e)): s.append(F(t, e, s))
    return s
def unroll(e, z1, R):
    rows = [z1]
    for _ in range(2, R + 1): rows.append([F(t, e, rows[-1]) for t in range(len(e))])
    return rows
def hybrid(e, P, k):
    pre = unroll(e[:P], loop1(e[:P]), k)[-1]          # parallel k-loop prefill
    z = list(pre)
    for t in range(P, len(e)): z.append(F(t, e, z))   # Eq. 10
    return pre, z
def cont_unroll(e, P, pre, S):
    rows = [list(pre) + [0.0] * (len(e) - P)]
    for _ in range(2, S + 1):
        prev = rows[-1]; rows.append(list(pre) + [F(t, e, prev) for t in range(P, len(e))])
    return rows

def c2(T=8):
    e = E[:T]; star = mol(e)
    print(f'\nC2 T={T} z*:', [round(v, 3) for v in star])
    for name, z1 in (('zero', [0.0] * T), ('model', loop1(e))):
        rows = unroll(e, z1, T + 1)
        first = [next(r + 1 for r in range(T + 1) if all(abs(rows[q][t] - star[t]) <= EPS for q in range(r, T + 1))) for t in range(T)]
        maxdiff = [max(abs(rows[r][t] - star[t]) for r in range(first[t] - 1)) if first[t] > 1 else 0 for t in range(T)]
        print(f'  init={name:5s} first stabilized loop per t:', first)
        print('    |z^(first-1)-z*|:', ['%.1e' % (abs(rows[f - 2][t] - star[t]) if f > 1 else 0) for t, f in enumerate(first)])
        for r in range(min(4, T + 1)): print(f'    z^{r+1}:', [round(v, 3) for v in rows[r]])
        if name == 'zero': assert first == [t + 2 for t in range(T)]
        else: assert first == [t + 1 for t in range(T)]
    rows = [loop1(e)]
    for _ in range(T): rows.append(resid(e, rows[-1]))
    print('  Loop Model z^r_3 r=1..T+1:', [round(rw[3], 3) for rw in rows])
    print('  Loop Model max_t |z^r - z^{r-1}| r=2..T+1:', ['%.1e' % max(abs(a - b) for a, b in zip(rows[r], rows[r - 1])) for r in range(1, T + 1)])
    for P in (3,):
        for k in (1, 2):
            pre, zh = hybrid(e, P, k)
            cr = cont_unroll(e, P, pre, T - P + 1)
            first = [next(s + 1 for s in range(len(cr)) if all(abs(cr[q][t] - zh[t]) <= EPS for q in range(s, len(cr)))) for t in range(P, T)]
            assert first == [m + 2 for m in range(T - P)]
            print(f'  hybrid P={P} k={k}: z_hyb cont', [round(v, 3) for v in zh[P:]], ' |z_hyb - z*| max all=%.3f cont=%.3f' % (max(abs(a - b) for a, b in zip(zh, star)), max(abs(a - b) for a, b in zip(zh[P:], star[P:]))),
                  'prompt max |z^k - z*| = %.1e' % max(abs(a - b) for a, b in zip(pre, star[:P])), 'first s per m', first)

# ---------- C3 costs ----------
def costs(L, LE, N, k, P, dlt):
    LD = L - LE
    rows = [  # name, prefill(str), decode blocks, KV ratio (x non-looped), path depth
        ('OLMo3 非迴圈', f'{L}', L, 1, L),
        ('Loop Model 固定 N', f'{N*L}', N * L, N, N * L),
        ('MoLT-R 固定 N', f'{N*L}', N * L, N, N * L),
        ('MoLT-KV 固定 N', f'{N*L}', N * L, N, N * L),
        ('MoLT-KV MoL', f'{P}x{L} 循序', L, 1, (dlt + 1) * L),
        (f'MoLT-KV MoL-Hybrid-{k}', f'{k*L}', L, 1, None),   # path: paper gives none for Hybrid
        ('U-MoLT 固定 N', f'{N*LE}+{LD}@P-1', N * LE + LD, (N * LE + LD) / L, N * LE + LD),
        ('U-MoLT MoL', f'{P}x{LE} 循序 +{LD}@P-1', LE + LD, 1, (dlt + 1) * LE + LD),
        (f'U-MoLT MoL-Hybrid-{k}', f'{k*LE}+{LD}@P-1', LE + LD, 1, None),
    ]
    return rows
T7NAMES = ['OLMo3 非迴圈', 'Loop Model 固定 N', 'MoLT-R 固定 N', 'MoLT-KV 固定 N', 'MoLT-KV MoL', 'MoLT-KV MoL-Hybrid-1', 'MoLT-KV MoL-Hybrid-2',
           'U-MoLT 固定 N', 'U-MoLT MoL', 'U-MoLT MoL-Hybrid-1', 'U-MoLT MoL-Hybrid-2']
T7 = {128: dict(zip(T7NAMES, [.9776, 1.9617, 1.8707, 1.8290, .9370, .9542, .9650, 1.4291, .9509, .9674, .9675])),   # Table 7 decode (s)
      4096: dict(zip(T7NAMES, [.9825, 1.9396, 1.9412, 1.9439, .9592, .9702, .9688, 1.4430, .9633, .9712, .9701]))}
def t7dev(P):   # max_rows |measured ratio - block ratio| / block ratio, S-size L=12, LE=6, N=2
    blocks = dict(zip(T7NAMES, [12, 24, 24, 24, 12, 12, 12, 18, 12, 12, 12]))
    return max(abs(T7[P][n] / T7[P]['OLMo3 非迴圈'] - blocks[n] / 12) / (blocks[n] / 12) for n in T7NAMES)
def c3():
    print('\nC3 max rel. deviation measured vs block ratio: 4096 %.3f, 128 %.3f' % (t7dev(4096), t7dev(128)))
    print('LO7: L=12 dlt=3 MoLT-KV MoL path', 4 * 12, ' U-MoLT 6+6:', 4 * 6 + 6)
    for args in ((12, 6, 2, 2, 4096, 1), (38, 19, 2, 2, 4096, 1), (12, 6, 3, 1, 128, 4), (12, 6, 2, 1, 128, 1)):
        print('\nC3', dict(zip('L LE N k P dlt'.split(), args)))
        for name, pf, dec, kv, path in costs(*args):
            path = '—' if path is None else path
            meas = ''
            P = args[4]
            if args[:3] == (12, 6, 2) and name in T7[P]: meas = f'  T7[{P}] ratio {T7[P][name]/T7[P]["OLMo3 非迴圈"]:.3f} vs blocks {dec/args[0]:.3f}'
            print(f'  {name:22s} prefill {pf:22s} decode {dec:3d}  KV {kv:.3f}x  path {path}{meas}')

# ---------- C4 token vs compute ----------
T10 = [('C4', 240.4), ('Books', 277.1), ('Common Crawl', 242.6), ('peS2o', 239.2), ('Reddit', 240.0), ('Stack', 249.9), ('Wiki', 250.5),
       ('ICE', 187.9), ('M2D2-S2ORC', 217.1), ('Pile', 236.5), ('WikiText-103', 201.6), ('Equal-domain mean', 232.8)]
def c4(rho):
    print(f'\nC4 rho={rho:.4f}')
    for n, m in T10: print(f'  {n:18s} M={m:6.1f} speedup={400/m:.3f} compute={m*rho/400:.3f} rho_at_ratio1={400/m:.3f}')
    print(f'  train CE (Fig.6, 1.5x rounded): compute={rho/1.5:.3f}')

if __name__ == '__main__':
    paper(); c1(); c2(8); c2(10); c3(); c4(4.918 / 2.446); c4(1.5)
    print('\nall asserts passed')
