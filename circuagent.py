
"""CircuAgent-AI: multi-agent framework for waste valorisation and circular manufacturing.
Benchmark generator, agents, baselines and realised-outcome evaluator."""
import numpy as np, time
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
import scipy.sparse as sp
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

FAMILIES = ["Fly ash","Steel slag","Waste gypsum","Glass cullet","Plastic scrap","Wood residue",
            "Spent solvent","Food-processing residue","Metal swarf","Paper sludge"]
K = len(FAMILIES)
# landfill/disposal fee $/t, disposal emissions tCO2e/t, basic proc $/t, basic proc em, intensive proc $/t,
# intensive proc em, mean contaminant, mean moisture, mean supply t/month, supply share weight
FAM = np.array([
 [ 60, .01,  8, .005,  25, .020, .15, .15, 400, 1.2],
 [ 50, .01, 10, .008,  30, .025, .15, .05, 500, 1.0],
 [ 55, .02,  6, .004,  22, .015, .12, .20, 250, 0.8],
 [ 70, .01, 15, .010,  40, .030, .18, .05, 150, 0.8],
 [ 90, .04, 40, .050, 110, .120, .20, .10,  80, 1.2],
 [ 80, .45, 12, .010,  35, .030, .12, .30, 200, 1.0],
 [250, .90, 60, .080, 160, .200, .20, .05,  40, 0.6],
 [ 85, .55, 10, .010,  30, .030, .10, .70, 300, 1.0],
 [ 70, .01, 20, .020,  55, .050, .15, .10,  60, 0.8],
 [ 75, .35, 10, .010,  30, .030, .15, .60, 220, 0.8]])
LF_FEE, LF_EM, CB, EB, CI, EI, C_MEAN, M_MEAN, S_MEAN, S_W = FAM.T
PROC_C = np.stack([CB, CI], 1); PROC_E = np.stack([EB, EI], 1)
ROUTE_C_RED = np.array([0.0, 0.6]); ROUTE_M_RED = np.array([0.0, 0.5])
# consumer types: accepted families {k: substitution ratio}, virgin price $/t, virgin EF tCO2e/t,
# max substitution share sigma, contaminant limit, moisture limit, mean virgin demand t/month, weight
CONS = [
 ("Cement (SCM)",        {0:.95,1:.90,2:.90},             65, .85, .35, .25, .30, 2500, 1.0),
 ("Cement kiln fuel",    {4:.90,5:.45,6:.80,9:.25},      130, 2.40, .50, .25, .40,  400, 1.0),
 ("Plasterboard",        {2:1.0},                          30, .10, .60, .18, .25,  800, 0.8),
 ("Glass container",     {3:1.15},                         85, .55, .60, .15, .10,  600, 0.8),
 ("Plastic compounding", {4:.85},                        1100, 2.00, .30, .15, .15,  150, 1.0),
 ("Particleboard",       {5:.90,9:.30},                    70, .20, .70, .20, .40,  500, 0.8),
 ("Foundry",             {8:.95},                         380, 1.90, .80, .20, .15,  150, 0.8),
 ("Anaerobic digestion", {7:.80,9:.35},                    40, .30, .80, .20, .90,  600, 0.8),
 ("Chemical (solvent)",  {6:.75},                         900, 1.60, .50, .15, .10,   60, 0.6),
 ("Road aggregate",      {0:.60,1:.95,3:.70},              18, .01, .40, .30, .30, 3000, 0.8)]
NT = len(CONS)
R_TYPE = np.zeros((NT, K))
for t_, c_ in enumerate(CONS):
    for k_, r_ in c_[1].items(): R_TYPE[t_, k_] = r_
SIMILAR = {0:1, 1:0, 2:0, 3:1, 4:6, 5:9, 6:4, 7:9, 8:1, 9:5}
TAU, EPS_T = 0.12, 9e-5          # $/t-km, tCO2e/t-km
F_LINK, LAB, REJ, SPOT, PEN = 800., 1500., 25., 1.2, 120.

def _beta(rng, mean, conc, size):
    return rng.beta(mean*conc, (1-mean)*conc, size)

DEMAND_SCALE = 0.6

def make_instance(n_streams, n_gen, n_cons, T=6, rho=0.2, seed=0, feat_noise=0.5, q_noise=0.06):
    rng = np.random.default_rng(seed)
    gxy = rng.uniform(0, 200, (n_gen, 2)); cxy = rng.uniform(0, 200, (n_cons, 2))
    fam = rng.choice(K, n_streams, p=S_W/S_W.sum())
    gen = rng.integers(0, n_gen, n_streams)
    base = S_MEAN[fam]*rng.lognormal(0, 0.5, n_streams)
    s = base[:, None]*np.clip(1+0.2*rng.standard_normal((n_streams, T)), 0.4, 1.8)
    c = _beta(rng, C_MEAN[fam], 8, n_streams); m = _beta(rng, M_MEAN[fam], 10, n_streams)
    w = np.array([x[8] for x in CONS]); ctype = np.concatenate([np.arange(min(NT, n_cons)),
            rng.choice(NT, max(0, n_cons-NT), p=w/w.sum())])
    rng.shuffle(ctype)
    scale = (n_streams/n_cons)/(100/35)
    Dbase = np.array([CONS[t][7] for t in ctype])*rng.lognormal(0, 0.4, n_cons)*scale*DEMAND_SCALE
    D = Dbase[:, None]*np.clip(1+0.1*rng.standard_normal((n_cons, T)), 0.6, 1.4)
    pV = np.array([CONS[t][2] for t in ctype]); eV = np.array([CONS[t][3] for t in ctype])
    sig = np.array([CONS[t][4] for t in ctype])
    cmax = np.array([CONS[t][5] for t in ctype])*rng.uniform(.8, 1.2, n_cons)
    mmax = np.minimum(np.array([CONS[t][6] for t in ctype])*rng.uniform(.8, 1.2, n_cons), 0.95)
    R = R_TYPE[ctype]                                  # (n_cons, K)
    dist = 1.25*np.linalg.norm(gxy[gen][:, None, :]-cxy[None], axis=2)
    # declared labels (generator self-reporting with error rate rho; errors biased to similar families)
    declared = fam.copy()
    err = rng.random(n_streams) < rho
    for i in np.where(err)[0]:
        declared[i] = SIMILAR[fam[i]] if rng.random() < 0.6 else rng.choice([k for k in range(K) if k != fam[i]])
    dc = np.clip(c+rng.normal(0, q_noise, n_streams), 0, 1); dm = np.clip(m+rng.normal(0, 1.3*q_noise, n_streams), 0, 1)
    # sensor signatures (12-d spectroscopic proxy) and a labelled historical library
    frng = np.random.default_rng(12345)              # signature physics shared across instances
    mu = frng.normal(0, 1.0, (K, 12))
    for a, b in [(1, 0), (9, 5), (7, 9), (6, 4)]:
        mu[a] = mu[b]+frng.normal(0, 0.45, 12)
    W = frng.normal(0, 0.8, (12, 2))
    def feats(k, cc, mm):
        return mu[k]+2*np.stack([cc, mm], 1)@W.T+rng.normal(0, feat_noise, (len(k), 12))
    X = feats(fam, c, m)
    lk = np.repeat(np.arange(K), 30)
    lc = _beta(rng, C_MEAN[lk], 8, len(lk)); lm = _beta(rng, M_MEAN[lk], 10, len(lk))
    LX = feats(lk, lc, lm)
    return dict(n=n_streams, nc=n_cons, T=T, fam=fam, gen=gen, s=s, c=c, m=m, ctype=ctype, D=D, pV=pV,
                eV=eV, sig=sig, cmax=cmax, mmax=mmax, R=R, dist=dist, declared=declared, dc=dc, dm=dm, q_noise=q_noise, X=X,
                LX=LX, Ly=lk, Lc=lc, Lm=lm, rho=rho, seed=seed)

# ---------------------------------------------------------------- agents
class IdentificationAgent:
    """Waste identification: sensor classifier + Bayesian fusion with declared label + VOI lab testing."""
    def __init__(self, inst, rho_hat=0.2, seed=0):
        self.clf = RandomForestClassifier(200, random_state=seed, n_jobs=1).fit(inst["LX"], inst["Ly"])
        self.reg = RandomForestRegressor(200, random_state=seed, min_samples_leaf=2, n_jobs=1).fit(
            inst["LX"], np.stack([inst["Lc"], inst["Lm"]], 1))
        self.rho_hat = rho_hat
    def identify(self, inst, fusion=True, testing=True, z=1.0, budget_frac=0.10):
        """Returns pre-test beliefs, and a VOI-ranked lab-test schedule (results usable one period later)."""
        P = self.clf.predict_proba(inst["X"])
        self.acc_clf = float((P.argmax(1) == inst["fam"]).mean())
        tp = np.stack([t.predict(inst["X"]) for t in self.reg.estimators_])
        mu_, sd = tp.mean(0), np.maximum(tp.std(0), 1e-3)
        if fusion:
            L = np.full_like(P, self.rho_hat/(K-1)); L[np.arange(len(P)), inst["declared"]] = 1-self.rho_hat
            P = P*L; P /= P.sum(1, keepdims=True)
            sq = np.array([inst["q_noise"], 1.3*inst["q_noise"]])
            dq = np.stack([inst["dc"], inst["dm"]], 1)
            w1, w2 = 1/sd**2, 1/sq[None]**2
            mu_ = (mu_*w1+dq*w2)/(w1+w2); sd = np.sqrt(1/(w1+w2))
        fam_b = P.argmax(1); pmax = P.max(1)
        c_b = np.clip(mu_[:, 0]+z*sd[:, 0], 0, 1); m_b = np.clip(mu_[:, 1]+z*sd[:, 1], 0, 1)
        schedule = []
        if testing:
            from scipy.stats import norm
            acc = inst["R"][:, fam_b].T > 0
            cref = np.array([np.median(inst["cmax"][a]) if a.any() else 1.0 for a in acc])
            p_q = 1-norm.cdf((cref-mu_[:, 0])/sd[:, 0])
            risk = 1-pmax*(1-p_q)
            voi = inst["s"].sum(1)*risk*PEN
            order = [i for i in np.argsort(-voi) if voi[i] > LAB]
            B = int(np.ceil(budget_frac*inst["n"]))
            schedule = [order[t*B:(t+1)*B] for t in range(inst["T"])]
            self.voi = voi
        self.pre = (fam_b, c_b, m_b); self.schedule = schedule
        return dict(acc_pre=float((fam_b == inst["fam"]).mean()), acc_clf=self.acc_clf)
    def beliefs_at(self, inst, t):
        fb, cb, mb = (a.copy() for a in self.pre)
        done = [i for b in self.schedule[:t] for i in b]
        if done:
            done = np.array(done); fb[done] = inst["fam"][done]; cb[done] = inst["c"][done]; mb[done] = inst["m"][done]
        return fb, cb, mb, (len(self.schedule[t]) if t < len(self.schedule) else 0)

def nominal_beliefs(inst):
    return inst["declared"].copy(), inst["dc"].copy(), inst["dm"].copy()

def true_beliefs(inst):
    return inst["fam"].copy(), inst["c"].copy(), inst["m"].copy()

def valuation_agent(inst, fam_b, c_b, m_b, lam, routes=(0, 1), prune=True, topL=12, veto=False):
    """Material valuation + environmental screening: enumerate compatible (stream, consumer, route) arcs
    and price each with its net circular value (financial + shadow carbon)."""
    n, nc = inst["n"], inst["nc"]
    Rb = inst["R"][:, fam_b].T                          # (n, nc) believed substitution ratio
    out = []
    for rt in routes:
        cr = c_b*(1-ROUTE_C_RED[rt]); mr = m_b*(1-ROUTE_M_RED[rt])
        ok = (Rb > 0) & (cr[:, None] <= inst["cmax"][None]) & (mr[:, None] <= inst["mmax"][None])
        ii, jj = np.nonzero(ok)
        d = inst["dist"][ii, jj]; k = fam_b[ii]; r = Rb[ii, jj]
        ucost = PROC_C[k, rt]+TAU*d+lam*(PROC_E[k, rt]+EPS_T*d)
        val = r*(inst["pV"][jj]+lam*inst["eV"][jj])+(LF_FEE[k]+lam*LF_EM[k])-ucost
        netem = r*inst["eV"][jj]+LF_EM[k]-PROC_E[k, rt]-EPS_T*d
        out.append(np.column_stack([ii, jj, np.full(len(ii), rt), ucost, r, val, netem]))
    A = np.vstack(out) if out else np.zeros((0, 7))
    if prune:
        A = A[A[:, 5] > 0]
    if veto:
        A = A[A[:, 6] > 0]
    if prune and topL and len(A):
        key = A[:, 0]*nc+A[:, 1]
        uk, inv = np.unique(key, return_inverse=True)
        best = np.full(len(uk), -np.inf); np.maximum.at(best, inv, A[:, 5])
        si = (uk//nc).astype(int)
        order = np.lexsort((-best, si)); rank = np.empty(len(uk), int)
        starts = np.r_[0, np.nonzero(np.diff(si[order]))[0]+1]
        for a, b in zip(starts, np.r_[starts[1:], len(order)]): rank[order[a:b]] = np.arange(b-a)
        A = A[rank[inv] < topL]
    return A

def _lp_parts(inst, t, A, fam_b, lam):
    n, nc = inst["n"], inst["nc"]; na = len(A)
    ii, jj, r = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 4]
    s, D = inst["s"][:, t], inst["D"][:, t]
    lf = LF_FEE[fam_b]+lam*LF_EM[fam_b]; vg = inst["pV"]+lam*inst["eV"]
    rows = np.r_[ii, np.arange(n), n+jj, n+np.arange(nc)]
    cols = np.r_[np.arange(na), na+np.arange(n), np.arange(na), na+n+np.arange(nc)]
    vals = np.r_[np.ones(na), np.ones(n), r, np.ones(nc)]
    Aeq = sp.csr_matrix((vals, (rows, cols)), shape=(n+nc, na+n+nc))
    beq = np.r_[s, D]
    Aub = sp.csr_matrix((r, (jj, np.arange(na))), shape=(nc, na+n+nc))
    bub = inst["sig"]*D
    return Aeq, beq, Aub, bub, lf, vg

def production_matching_agents(inst, t, A, fam_b, lam, F=None, negotiate=True, iters=12):
    F = F_LINK if F is None else F
    """Matching + production optimisation: blended-input LP per period with fixed-charge contracts
    negotiated by dynamic slope scaling (contract-net style price renegotiation)."""
    n, nc = inst["n"], inst["nc"]; na = len(A)
    if na == 0: return A[:, :0], np.zeros(0)
    Aeq, beq, Aub, bub, lf, vg = _lp_parts(inst, t, A, fam_b, lam)
    ii, jj, r = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 4]
    link = np.unique(ii*nc+jj, return_inverse=True)[1]; nl = link.max()+1
    s, D = inst["s"][:, t], inst["D"][:, t]
    cap = np.minimum(s[ii], inst["sig"][jj]*D[jj]/np.maximum(r, 1e-9))
    ucap = np.zeros(nl); np.maximum.at(ucap, link, cap)
    base = np.r_[A[:, 3], lf, vg]
    def lp(extra, mask=None):
        c = base.copy(); c[:na] += extra
        ub = np.full(na+n+nc, np.inf)
        if mask is not None: ub[:na][~mask] = 0
        res = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=list(zip(np.zeros(len(c)), ub)),
                      method="highs")
        return res.x
    def true_obj(x):
        lfl = np.bincount(link, x[:na], nl)
        return base@x+F*(lfl > 1e-6).sum(), lfl > 1e-6
    slope = F/np.maximum(ucap, 1e-6)
    best = None; prev = None
    for it in range(iters if negotiate else 1):
        x = lp(slope[link])
        obj, act = true_obj(x)
        if best is None or obj < best[0]: best = (obj, act)
        if not negotiate: break
        lfl = np.bincount(link, x[:na], nl)
        slope = np.where(lfl > 1e-6, F/np.maximum(lfl, 1e-6), slope)
        if prev is not None and np.array_equal(prev, act): break
        prev = act
    x = lp(np.zeros(na), mask=best[1][link])          # final re-optimisation on contracted links
    return A, x[:na]

def centralised_milp(inst, t, A, fam_b, lam, F=None, time_limit=20.0):
    F = F_LINK if F is None else F
    n, nc = inst["n"], inst["nc"]; na = len(A)
    if na == 0: return A, np.zeros(0), True
    Aeq, beq, Aub, bub, lf, vg = _lp_parts(inst, t, A, fam_b, lam)
    ii, jj = A[:, 0].astype(int), A[:, 1].astype(int)
    link = np.unique(ii*nc+jj, return_inverse=True)[1]; nl = link.max()+1
    nv = na+n+nc
    Aeq = sp.hstack([Aeq, sp.csr_matrix((n+nc, nl))]); Aub = sp.hstack([Aub, sp.csr_matrix((nc, nl))])
    M = inst["s"][ii, t]
    Alink = sp.csr_matrix((np.r_[np.ones(na), -M], (np.r_[np.arange(na), np.arange(na)],
                           np.r_[np.arange(na), nv+link])), shape=(na, nv+nl))
    c = np.r_[A[:, 3], lf, vg, np.full(nl, F)]
    cons = [LinearConstraint(Aeq, beq, beq), LinearConstraint(Aub, -np.inf, bub), LinearConstraint(Alink, -np.inf, 0)]
    integ = np.r_[np.zeros(nv), np.ones(nl)]
    ub = np.r_[np.full(nv, np.inf), np.ones(nl)]
    res = milp(c, constraints=cons, integrality=integ, bounds=Bounds(0, ub),
               options=dict(time_limit=time_limit, mip_rel_gap=1e-3, disp=False))
    if res.x is None: return A, np.zeros(na), False
    return A, res.x[:na], res.status == 0

def greedy_broker(inst, t, fam_b, c_b, m_b):
    A = valuation_agent(inst, fam_b, c_b, m_b, 0.0, routes=(0,), prune=True, topL=0, veto=False)
    s = inst["s"][:, t].copy(); cap = inst["sig"]*inst["D"][:, t]
    x = np.zeros(len(A))
    for i in np.argsort(-s):
        idx = np.where(A[:, 0] == i)[0]
        for a in idx[np.argsort(inst["dist"][i, A[idx, 1].astype(int)])]:
            j = int(A[a, 1]); r = A[a, 4]
            q = min(s[i], cap[j]/r)
            if q*A[a, 5] > F_LINK and q > 1e-6:
                x[a] = q; s[i] -= q; cap[j] -= q*r
            if s[i] <= 1e-6: break
    return A, x

def market_auction(inst, t, fam_b, c_b, m_b):
    A = valuation_agent(inst, fam_b, c_b, m_b, 0.0, routes=(0, 1), prune=True, topL=0, veto=False)
    s = inst["s"][:, t].copy(); cap = inst["sig"]*inst["D"][:, t]
    x = np.zeros(len(A))
    for a in np.argsort(-A[:, 5]):
        i, j, r = int(A[a, 0]), int(A[a, 1]), A[a, 4]
        q = min(s[i], cap[j]/r)
        if q > 1e-6: x[a] = q; s[i] -= q; cap[j] -= q*r
    # contracts whose surplus does not cover the fixed transaction cost are withdrawn
    key = A[:, 0]*inst["nc"]+A[:, 1]
    for kk in np.unique(key[x > 0]):
        sel = key == kk
        if (x[sel]*A[sel, 5]).sum() < F_LINK: x[sel] = 0
    return A, x

def genetic_algorithm(inst, t, A, fam_b, lam, pop=60, gens=120, seed=0):
    """Assignment GA (one destination per stream, proportional capacity repair)."""
    rng = np.random.default_rng(seed+1000*t)
    n, nc = inst["n"], inst["nc"]; s = inst["s"][:, t]; D = inst["D"][:, t]; cap = inst["sig"]*D
    lf = LF_FEE[fam_b]+lam*LF_EM[fam_b]; vg = inst["pV"]+lam*inst["eV"]
    nopt = np.bincount(A[:, 0].astype(int), minlength=n)
    O = nopt.max()+1
    optA = -np.ones((n, O), int)                         # option 0 = landfill
    for i in range(n):
        optA[i, 1:1+nopt[i]] = np.where(A[:, 0] == i)[0]
    ucost = np.r_[A[:, 3], 0]; rr = np.r_[A[:, 4], 0]; jdx = np.r_[A[:, 1].astype(int), nc]
    def fitness(G):
        a = optA[np.arange(n)[None], G]                # P x n arc index or -1
        uc, r_, j_ = ucost[a], rr[a], jdx[a]
        load = np.zeros((len(G), nc+1))
        np.add.at(load, (np.arange(len(G))[:, None], j_), r_*s[None])
        fac = np.minimum(1, np.r_[cap, 0][None]/np.maximum(load, 1e-9)); fac[:, nc] = 0
        f = s[None]*fac[np.arange(len(G))[:, None], j_]
        disp = np.zeros((len(G), nc+1)); np.add.at(disp, (np.arange(len(G))[:, None], j_), r_*f)
        cost = (uc*f).sum(1)+((s[None]-f)*lf[None]).sum(1)+((D[None]-disp[:, :nc])*vg[None]).sum(1) \
               + F_LINK*(f > 1e-6).sum(1)
        return cost, f
    G = rng.integers(0, 1, (pop, n))
    for p in range(1, pop): G[p] = (rng.random(n)*(nopt+1)).astype(int)
    if len(A):                                         # seed one individual with best-value option
        best_opt = np.zeros(n, int)
        for i in range(n):
            if nopt[i]: best_opt[i] = 1+np.argmax(A[optA[i, 1:1+nopt[i]], 5])
        G[0] = best_opt
    fit, _ = fitness(G)
    for g in range(gens):
        el = G[np.argsort(fit)[:2]]
        t1 = rng.integers(0, pop, (pop, 3)); p1 = G[t1[np.arange(pop), fit[t1].argmin(1)]]
        t2 = rng.integers(0, pop, (pop, 3)); p2 = G[t2[np.arange(pop), fit[t2].argmin(1)]]
        child = np.where(rng.random((pop, n)) < 0.5, p1, p2)
        mut = rng.random((pop, n)) < 1.5/n
        child[mut] = (rng.random(mut.sum())*(nopt[np.nonzero(mut)[1]]+1)).astype(int)
        child[:2] = el
        G = child; fit, _ = fitness(G)
    b = fit.argmin(); _, f = fitness(G[b:b+1]); f = f[0]
    a = optA[np.arange(n), G[b]]; x = np.zeros(len(A))
    x[a[a >= 0]] = f[a >= 0]
    return A, x

# ---------------------------------------------------------------- realised outcome (ground truth)
def execute(inst, t, A, x):
    n, nc = inst["n"], inst["nc"]; s, D = inst["s"][:, t], inst["D"][:, t]
    sel = x > 1e-6; A, x = A[sel], x[sel]
    ii, jj, rt = A[:, 0].astype(int), A[:, 1].astype(int), A[:, 2].astype(int)
    k = inst["fam"][ii]; d = inst["dist"][ii, jj]
    cr = inst["c"][ii]*(1-ROUTE_C_RED[rt]); mr = inst["m"][ii]*(1-ROUTE_M_RED[rt])
    rtrue = inst["R"][jj, k]
    ok = (rtrue > 0) & (cr <= inst["cmax"][jj]) & (mr <= inst["mmax"][jj])
    cost = (TAU*d*x).sum()+(PROC_C[k, rt]*x).sum()
    em = (EPS_T*d*x).sum()+(PROC_E[k, rt]*x).sum()
    rej = ~ok
    cost += ((LF_FEE[k]+REJ)*x)[rej].sum(); em += (LF_EM[k]*x)[rej].sum()
    plan_disp = np.bincount(jj, A[:, 4]*x, nc)
    act_disp = np.minimum(np.bincount(jj[ok], (rtrue*x)[ok], nc), D)
    plan_disp = np.minimum(plan_disp, D)
    shortfall = np.maximum(plan_disp-act_disp, 0)
    virgin = D-plan_disp
    extra = np.maximum(act_disp-plan_disp, 0); virgin = virgin-extra
    cost += (virgin*inst["pV"]).sum()+(shortfall*inst["pV"]*SPOT).sum()
    em += ((virgin+shortfall)*inst["eV"]).sum()
    shipped = np.bincount(ii, x, n); lfm = np.maximum(s-shipped, 0)
    cost += (lfm*LF_FEE[inst["fam"]]).sum(); em += (lfm*LF_EM[inst["fam"]]).sum()
    nlinks = len(np.unique(ii*nc+jj)); cost += F_LINK*nlinks
    return dict(cost=cost, em=em, recovered=x[ok].sum(), rejected=x[rej].sum(), waste=s.sum(),
                disp=act_disp.sum(), demand=D.sum(), links=nlinks)

L_fixed, L_SHARE = 12, 0.35
def adaptive_L(nc):
    """Consumers kept per stream: a fixed share of the network, never fewer than 12."""
    return max(L_fixed, int(np.ceil(L_SHARE*nc)))

def run_method(inst, method, lam=100.0, milp_tl=20.0, idagent=None, ga_kw=None):
    """Run one method over the horizon; returns aggregated realised metrics and decision time."""
    T = inst["T"]; tot = dict(cost=0., em=0., recovered=0., rejected=0., waste=0., disp=0., demand=0., links=0)
    dtime = 0.; ntests = 0; info = {}; optimal = True
    t0 = time.perf_counter()
    flags = dict(fusion=True, testing=True, routes=(0, 1), negotiate=True, prune=True, lam=lam, beliefs="id", fixedL=False)
    base = method.split("|")[0]
    if base == "CircuAgent":
        for f in method.split("|")[1:]:
            if f == "noID": flags["beliefs"] = "declared"
            if f == "noTest": flags["testing"] = False
            if f == "noFusion": flags["fusion"] = False
            if f == "noEnv": flags["lam"] = 0.0
            if f == "noProdOpt": flags["routes"] = (0,)
            if f == "noNegot": flags["negotiate"] = False
            if f == "noPrune": flags["prune"] = False
            if f == "fixedL": flags["fixedL"] = True
        if flags["beliefs"] == "id":
            info = idagent.identify(inst, fusion=flags["fusion"], testing=flags["testing"], budget_frac=getattr(idagent, "budget_frac", 0.10))
            fb, cb, mb = idagent.pre
        else:
            fb, cb, mb = nominal_beliefs(inst)
    elif base in ("Oracle-MILP",):
        fb, cb, mb = true_beliefs(inst)
    elif base != "BAU":
        fb, cb, mb = nominal_beliefs(inst)
    dtime += time.perf_counter()-t0
    for t in range(T):
        t0 = time.perf_counter()
        if base == "BAU":
            A, x = np.zeros((0, 7)), np.zeros(0)
        elif base == "CircuAgent":
            if flags["beliefs"] == "id":
                fbt, cbt, mbt, nt_ = idagent.beliefs_at(inst, t); ntests += nt_
            else:
                fbt, cbt, mbt = fb, cb, mb
            A = valuation_agent(inst, fbt, cbt, mbt, flags["lam"], routes=flags["routes"], prune=flags["prune"],
                                topL=(L_fixed if flags["fixedL"] else adaptive_L(inst["nc"])) if flags["prune"] else 0)
            A, x = production_matching_agents(inst, t, A, fbt, flags["lam"], negotiate=flags["negotiate"])
        elif base in ("Central-MILP", "Oracle-MILP"):
            A = valuation_agent(inst, fb, cb, mb, lam, prune=False, topL=0, veto=False)
            A, x, opt = centralised_milp(inst, t, A, fb, lam, time_limit=milp_tl); optimal &= opt
        elif base == "Greedy":
            A, x = greedy_broker(inst, t, fb, cb, mb)
        elif base == "Market":
            A, x = market_auction(inst, t, fb, cb, mb)
        elif base == "GA":
            A = valuation_agent(inst, fb, cb, mb, lam, prune=True, topL=12)
            A, x = genetic_algorithm(inst, t, A, fb, lam, seed=inst["seed"], **(ga_kw or {}))
        dtime += time.perf_counter()-t0
        r = execute(inst, t, A, x)
        for kk in tot: tot[kk] += r[kk]
    tot["cost"] += LAB*ntests
    return dict(method=method, cost=tot["cost"], em=tot["em"], WRR=tot["recovered"]/tot["waste"],
                MU=tot["disp"]/tot["demand"], rej_rate=tot["rejected"]/max(tot["recovered"]+tot["rejected"], 1e-9),
                dtime=dtime, tests=ntests, links=tot["links"]/T, id_acc=info.get("acc_pre", np.nan),
                optimal=optimal, waste=tot["waste"])
