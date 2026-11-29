#!/usr/bin/env python3
"""Numbers asked for by the external review of 28 November 2026 (ledger 10.28.17, "第三轮审稿").

Every value is recomputed from frozen outputs with the paper's own code (decompose_count_error.py, the duplicate
classifier of oracle_trackers_summary_1120.py, the HOTA scoring of assa_1125.py, the LOVO calibration of
calibration_transfer_1120.py); nothing is re-run on a GPU.
  precision_s3072    pooled precision and recall of the nine detector sets at sigma 3072: detections at confidence
                     >= 0.25 typed as in error_sources_1120.py (TP at IoU 0.5 one to one; localisation, suppressed
                     localisation and background errors are the false positives)
  fuse_control       supplying the misses with and without confidence fusion (nofuse_control_1120.json, seed-0
                     whole-frame detections pooled over videos and scales)
  apple_signs        sign changes and |e| changes of the APPLE MOTS substitution (external_checks_1122.json)
  pp6                configurations whose raw count of PP6 is below its reference, and after the LOVO ratio
  spearman_exact     Spearman's rho between P and G per configuration with mid-ranks for tied counts and its exact
                     two-sided permutation p over the 5,040 orderings of the seven counts
  leave_vine_out     the vine-level summaries of Table 2 recomputed with each vine removed from the set
                     (cross-validated counts: none, ratio, straight line, mean of the others; independent detectors:
                     the six remaining targets)
  per_vine           per vine over its 120 arms: medians of U/G, D/G, M/G, coverage, AssA and e; the LOVO ratio error;
                     the error of the mean of the other six; configurations whose ratio beat that mean
  independent_folds  per target: training, selection and calibration vines, reference and counts, errors at 15 and
                     1.9 Hz and the error of the two-vine mean (vine_calibration_1122.json)
  merges             predicted tracks matched (IoU >= 0.5, one to one per frame) to two or more reference identities
  interventions      AssA and merges at 15 Hz on the reference boxes and on the seed-0 whole-frame detections
                     (sigma 3072) under the default tracker, the relaxed gate and the fivefold retention
  relink             absences of 30 to 149 processed frames: same track before and after (reference boxes, 15 Hz)
  exposure           per video: annotated frames and rate, duration, trajectories, presence steps (a trajectory
                     present in two consecutive processed frames); switches in view per 1,000 presence steps
  ownerless_position where the ownerless tracks of the seed-0 whole-frame detector (sigma 3072, 15 Hz) lie at the
                     middle of their life: mostly (>= half) inside one reference box, covering two or more reference
                     boxes (each at least half inside), away from every reference box (< 0.1), or partly overlapping;
                     and the median reference box area per video
  reference_spread   coefficient of variation of the seven reference counts
    .venv/bin/python cadence_journal_1119/tools/review_checks_1128.py
"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import runpy
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
RES = HERE / "results"
sys.path.insert(0, str(ROOT / "grapemots-protocol/cadence2026_0919/tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from decompose_count_error import decompose, frame_matches  # noqa: E402
import crop_batch8_1127  # noqa: E402

VINES = [f"PathPlanning_{i}" for i in range(2, 9)]
DELTAS = (1, 2, 4, 8)
J = lambda p: json.loads(Path(p).read_text())  # noqa: E731
out = {}


def q(xs, p):                                          # calibration_transfer_1120.q (linear interpolation)
    xs = sorted(xs)
    i = (len(xs) - 1) * p
    lo, hi = int(i), min(int(i) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def summ(xs):
    return dict(n=len(xs), median=round(st.median(xs), 4), p90=round(q(xs, 0.9), 4), max=round(max(xs), 4))


# ------------------------------------------------------------------ precision of the nine sets at sigma 3072
SUB = ROOT / "runs/error_sources_1120/substitution"
def sub_path(name, v):
    if name == "whole_s0":
        return SUB / f"whole_s0/whole_s0__{v}_s3072.json"
    if name.startswith("m_"):
        return ROOT / f"runs/pa_followup_1124/m/substitution/{name}__{v}_s3072.json"
    return SUB / f"other/{name}__{v}_s3072.json"


prec = {}
for name in [f"{f}_s{s}" for f in ("crop", "whole", "m") for s in (0, 1, 2)]:
    st_ = []
    for v in VINES:
        p = sub_path(name, v)
        r = crop_batch8_1127.read_substitution(p) if name.startswith("crop") else J(p)
        st_.append(r["detection_stats"])
    tp = sum(x["tp"] for x in st_); ref = sum(x["reference_boxes"] for x in st_)
    det = sum(x["tp"] + x["loc"] + x["loc_extra"] + x["bkg"] for x in st_)
    prec[name] = dict(recall=round(tp / ref, 4), precision=round(tp / det, 4), detections=det, tp=tp,
                      background_share=round(sum(x["bkg"] for x in st_) / det, 4))
out["precision_s3072"] = prec
SX = J(RES / "supplementary_checks_1121.json")["recall_s3072"]
assert all(abs(prec[k]["recall"] - SX[k]["pooled"]) < 1e-4 for k in SX), "recall differs from supplementary_checks"

# ------------------------------------------------------------------ confidence fusion and the supplied boxes
NF = J(RES / "nofuse_control_1120.json")
out["fuse_control"] = {k: dict(e15=NF[k]["e1"], e19=NF[k]["e8"], D15=NF[k]["D1"]) for k in
                       ("none|fuse", "miss|fuse", "miss+score|fuse", "none|nofuse", "miss|nofuse")}

# ------------------------------------------------------------------ APPLE MOTS signs
SA = J(RES / "external_checks_1122.json")["substitution_apple"]
cells = {k: (v["e_none"], v["e_miss"]) for k, v in SA.items()}
out["apple_signs"] = dict(
    cells=len(cells), under=sum(a < 0 for a, _ in cells.values()), over=sum(a >= 0 for a, _ in cells.values()),
    flips={k: [round(a, 4), round(b, 4)] for k, (a, b) in cells.items() if (a < 0) != (b < 0)},
    under_abs_lower=sum(a < 0 and abs(b) < abs(a) for a, b in cells.values()),
    over_abs_higher=sum(a >= 0 and abs(b) > abs(a) for a, b in cells.values()),
    under_50_94=sorted(round(a, 4) for a, b in cells.values() if a <= -0.495))

# ------------------------------------------------------------------ the paper's calibration code and counts
with contextlib.redirect_stdout(io.StringIO()):
    CT = runpy.run_path(str(HERE / "tools/calibration_transfer_1120.py"), run_name="calib")
GF, P, CONFIGS = CT["GF"], CT["P"], CT["CONFIGS"]
pv = lambda c, v: P[(c[0], c[1], v, c[2], c[3])]  # noqa: E731
assert len(CONFIGS) == 120

pp6 = "PathPlanning_6"
raw_under = [c for c in CONFIGS if pv(c, pp6) < GF[pp6]]
cal_pp6 = []
for c in CONFIGS:
    o = [u for u in VINES if u != pp6]
    cal_pp6.append(sum(GF[u] for u in o) / sum(pv(c, u) for u in o) * pv(c, pp6) / GF[pp6] - 1)
out["pp6"] = dict(G=GF[pp6], raw_under=["|".join(map(str, c)) for c in raw_under],
                  raw_under_counts=[pv(c, pp6) for c in raw_under], raw_under_intervals=sorted({c[3] for c in raw_under}),
                  ratio_over=sum(x > 0 for x in cal_pp6), ratio_min=round(min(cal_pp6), 4))


def midrank(a):
    s = sorted(range(len(a)), key=lambda i: a[i]); r = [0.0] * len(a); i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[s[j + 1]] == a[s[i]]:
            j += 1
        for k in range(i, j + 1):
            r[s[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = midrank(x), midrank(y)
    mx, my = st.fmean(rx), st.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


Gv = [GF[v] for v in VINES]
sp = []
for c in CONFIGS:
    x = [pv(c, v) for v in VINES]
    r = spearman(x, Gv)
    perm = [spearman(list(p), Gv) for p in itertools.permutations(x)]
    sp.append(dict(config="|".join(map(str, c)), rho=r, p=sum(abs(t) >= abs(r) - 1e-12 for t in perm) / len(perm),
                   ties=len(set(x)) < len(x)))
best = max(sp, key=lambda d: d["rho"])
out["spearman_exact"] = dict(configs=len(sp), median_rho=round(st.median(d["rho"] for d in sp), 4),
                             max_rho=round(best["rho"], 4), max_rho_p=round(best["p"], 4), max_rho_config=best["config"],
                             min_p=round(min(d["p"] for d in sp), 4), below_005=sum(d["p"] < 0.05 for d in sp),
                             configs_with_tied_counts=sum(d["ties"] for d in sp))


# ------------------------------------------------------------------ leave one vine out of the set
def vine_errors(vs):
    raw, rat, lin = [], [], []
    for c in CONFIGS:
        for v in vs:
            o = [u for u in vs if u != v]
            raw.append(abs(pv(c, v) / GF[v] - 1))
            k = sum(GF[u] for u in o) / sum(pv(c, u) for u in o)
            rat.append(abs(k * pv(c, v) / GF[v] - 1))
            xs, ys = [pv(c, u) for u in o], [GF[u] for u in o]
            mx, my = st.fmean(xs), st.fmean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
            lin.append(abs((my - b * mx + b * pv(c, v)) / GF[v] - 1))
    base = [abs(st.fmean(GF[u] for u in vs if u != v) / GF[v] - 1) for v in vs]
    res = dict(none=summ(raw), ratio=summ(rat), line=summ(lin), mean_of_others=summ(base))
    for k in ("ratio", "line"):
        res[k]["beats_baseline_both"] = res[k]["median"] < res["mean_of_others"]["median"] and \
            res[k]["p90"] < res["mean_of_others"]["p90"]
    return res


VC = J(RES / "vine_calibration_1122.json")
m = VC["metrics"]
lvo = {"all": vine_errors(VINES)}
assert abs(lvo["all"]["ratio"]["median"] - 0.306) < 0.001 and abs(lvo["all"]["line"]["p90"] - 0.822) < 0.001
for i, x in enumerate(VINES):
    lvo[x] = vine_errors([v for v in VINES if v != x])
    keep = [j for j in range(7) if j != i]
    lvo[x]["independent"] = {k: summ([abs(m[k]["signed"][j]) for j in keep]) for k in ("ratio_d1", "ratio_d8", "mean_two")}
lvo["all"]["independent"] = {k: summ([abs(s) for s in m[k]["signed"]]) for k in ("ratio_d1", "ratio_d8", "mean_two")}
out["leave_vine_out"] = lvo

# ------------------------------------------------------------------ independent folds, per target
folds = []
for j, f in enumerate(VC["folds"]):
    assert f["target"] == VINES[j]
    folds.append(dict(target=f["target"], training=f["training"], selection=f["validation"], calibration=f["calibration"],
                      G=f["G"], P15=f["P_independent"]["1"], P19=f["P_independent"]["8"],
                      ratio15=round(m["ratio_d1"]["signed"][j], 4), ratio19=round(m["ratio_d8"]["signed"][j], 4),
                      mean_two=round(m["mean_two"]["signed"][j], 4),
                      ratio15_beats=abs(m["ratio_d1"]["signed"][j]) < abs(m["mean_two"]["signed"][j]),
                      ratio19_beats=abs(m["ratio_d8"]["signed"][j]) < abs(m["mean_two"]["signed"][j])))
out["independent_folds"] = folds

# ------------------------------------------------------------------ per vine over its 120 arms, with AssA
with contextlib.redirect_stdout(io.StringIO()):
    AS = runpy.run_path(str(HERE / "tools/assa_1125.py"), run_name="assa")
REC, T, S, GFa = AS["REC"], AS["T"], AS["S"], AS["GF"]
assert GFa == GF
per = {}
for v in VINES:
    ks = [k for k in REC if k[2] == v]
    assert len(ks) == 120
    G = GF[v]
    rat = []
    for c in CONFIGS:
        o = [u for u in VINES if u != v]
        rat.append(abs(sum(GF[u] for u in o) / sum(pv(c, u) for u in o) * pv(c, v) / G - 1))
    base = abs(st.fmean(GF[u] for u in VINES if u != v) / G - 1)
    per[v] = dict(G=G,
                  U=round(st.median(T[k]["U"] / G for k in ks), 4), D=round(st.median(T[k]["D"] / G for k in ks), 4),
                  M=round(st.median((T[k]["M"] + G - T[k]["G"]) / G for k in ks), 4),
                  coverage=round(st.median(1 - (T[k]["M"] + G - T[k]["G"]) / G for k in ks), 4),
                  AssA=round(st.median(S[k]["AssA"] for k in ks), 4),
                  e=round(st.median((T[k]["P"] - G) / G for k in ks), 4),
                  e_over=sum(T[k]["P"] > G for k in ks),
                  ratio_median=round(st.median(rat), 4), ratio_p90=round(q(rat, 0.9), 4),
                  mean_of_others=round(base, 4), ratio_beats_mean=sum(x < base for x in rat))
out["per_vine"] = per


# ------------------------------------------------------------------ tracks matched to two or more references
def merges(rec):
    seen = defaultdict(set); ids = set()
    for pb, pi, gb, gi in zip(rec["frame_predicted_boxes"], rec["frame_predicted_ids"], rec["frame_gt_boxes"],
                              rec["frame_gt_ids"]):
        ids.update(pi)
        if pi:
            for p, g in frame_matches(pb, pi, gb, gi, 0.5):
                seen[p].add(g)
    return dict(tracks=len(ids), matched=len(seen), multi=sum(len(x) >= 2 for x in seen.values()))


err = lambda k: (T[k]["P"] - GF[k[2]]) / GF[k[2]]  # noqa: E731
MG = {k: merges(r) for k, r in REC.items()}
near = [k for k in REC if abs(err(k)) <= 0.10]
assert len(near) == 103
pool = lambda ks: dict(arms=len(ks), tracks=sum(MG[k]["tracks"] for k in ks),  # noqa: E731
                       multi=sum(MG[k]["multi"] for k in ks),
                       share=round(sum(MG[k]["multi"] for k in ks) / sum(MG[k]["tracks"] for k in ks), 4),
                       median_arm_share=round(st.median(MG[k]["multi"] / MG[k]["tracks"] for k in ks if MG[k]["tracks"]), 4))
ORC = lambda v, d: ROOT / f"runs/oracle_cadence_1119/botsort_gmc/{v}_d{d}_o0.json"  # noqa: E731
orc = {d: [merges(J(ORC(v, d))["videos"][0]) for v in VINES] for d in DELTAS}
out["merges"] = dict(all_arms=pool(list(REC)), near_zero=pool(near),
                     oracle={str(d): dict(tracks=sum(x["tracks"] for x in orc[d]), multi=sum(x["multi"] for x in orc[d]))
                             for d in DELTAS})

# ------------------------------------------------------------------ the two interventions: AssA and merges at 15 Hz
SRC = {"default": lambda v, k: SUB / f"whole_s0/whole_s0__{v}_s3072_d1_{k}.json",
       "gate095": lambda v, k: ROOT / f"runs/error_sources_1120/gate_buffer_1121/gate095/gate095__{v}_s3072_d1_{k}.json",
       "buf150": lambda v, k: ROOT / f"runs/error_sources_1120/gate_buffer_1121/buf150/buf150__{v}_s3072_d1_{k}.json"}
scores = AS["scores"]
iv = {}
for cfg, src in SRC.items():
    iv[cfg] = {}
    for kind, label in (("all", "reference_boxes"), ("none", "real")):
        recs = [J(src(v, kind))["videos"][0] for v in VINES]
        mg = [merges(r) for r in recs]
        tt = [decompose(r, 0.5, 1) for r in recs]
        iv[cfg][label] = dict(AssA_median=round(st.median(scores(r)["AssA"] for r in recs), 3),
                              tracks=sum(x["tracks"] for x in mg), multi=sum(x["multi"] for x in mg),
                              D=sum(t["D"] for t in tt), P=sum(t["P"] for t in tt))
out["interventions"] = iv


# ------------------------------------------------------------------ re-linking after absences of 30-149 frames
def relink(rec):
    owner = {}                                           # frame -> {gt: track}
    for fi, (pb, pi, gb, gi) in enumerate(zip(rec["frame_predicted_boxes"], rec["frame_predicted_ids"],
                                              rec["frame_gt_boxes"], rec["frame_gt_ids"])):
        owner[fi] = {g: p for p, g in frame_matches(pb, pi, gb, gi, 0.5)} if pi else {}
    pres = defaultdict(list)
    for fi, ids in enumerate(rec["frame_gt_ids"]):
        for g in ids:
            pres[g].append(fi)
    ev = Counter()
    for g, fr in pres.items():
        for i, (a, b) in enumerate(zip(fr, fr[1:])):
            gap = b - a - 1
            if gap < 30:
                continue
            band = "30-149" if gap < 150 else ">=150"
            ev[band] += 1
            # the track matched to g in its last matched frame before the absence and in its first matched frame
            # after it, each searched within the run of presence that borders the absence (a new track is output
            # from its second hit, so the first frame after an absence is often unmatched)
            before, j = None, i
            while j >= 0 and before is None:
                before = owner[fr[j]].get(g)
                if j > 0 and fr[j] - fr[j - 1] - 1 >= 30:
                    break
                j -= 1
            after, k = None, i + 1
            while k < len(fr) and after is None:
                after = owner[fr[k]].get(g)
                if k + 1 < len(fr) and fr[k + 1] - fr[k] - 1 >= 30:
                    break
                k += 1
            if before is not None and after is not None:
                ev[band + "|both_matched"] += 1
                ev[band + "|same_track"] += before == after
    return ev


rl = {}
for cfg in ("default", "buf150"):
    c = Counter()
    for v in VINES:
        c.update(relink(J(SRC[cfg](v, "all"))["videos"][0]))
    rl[cfg] = dict(c)
out["relink"] = rl

# ------------------------------------------------------------------ exposure of the multi-view and frontal videos
SUMMARY = HERE / "tools/oracle_trackers_summary_1120.py"
ns: dict = {"__file__": str(SUMMARY), "__name__": "oracle_trackers_head"}
exec(SUMMARY.read_text().split("GF = {v:")[0], ns)
classify, TSRC = ns["classify"], ns["SRC"]
RA = J(RES / "reentry_analysis_1120.json")["dataset"]
VID = [f"NoPathPlanning_{i}" for i in range(1, 4)] + VINES
step = lambda v: 2 if v.startswith("No") else 1           # 15 Hz: every 2nd frame of the 30-Hz frontal annotation  # noqa: E731
exp = {}
for v in VID:
    rec = J(TSRC["botsort"](v, step(v)))["videos"][0]
    pres = defaultdict(list)
    for fi, ids in enumerate(rec["frame_gt_ids"]):
        for g in ids:
            pres[g].append(fi)
    steps = sum(sum(b == a + 1 for a, b in zip(fr, fr[1:])) for fr in pres.values())
    exp[v] = dict(annotated_frames=RA[v]["frames"], hz=RA[v]["hz"], duration_s=round(RA[v]["frames"] / RA[v]["hz"], 1),
                  processed_frames=len(rec["frame_gt_ids"]), trajectories=len(pres),
                  median_presence_s=round(st.median(len(fr) for fr in pres.values()) / 15, 2),
                  presence_steps=steps, reappear_any=RA[v]["reappear_any"],
                  reappear_ge_2s=RA[v]["reappear_after_ge_2s"])
rates = {}
for trk, src in TSRC.items():
    agg = defaultdict(Counter)
    for v in VID:
        r = J(src(v, step(v)))["videos"][0]
        r.setdefault("video", v)
        grp = "frontal" if v.startswith("No") else "multi_view"
        c = classify(r, 30)
        agg[grp]["switch_in_view"] += c.get("switch_in_view", 0)
        agg[grp]["steps"] += exp[v]["presence_steps"]
    rates[trk] = {g: dict(switches=a["switch_in_view"], steps=a["steps"],
                          per_1000=round(1000 * a["switch_in_view"] / a["steps"], 2)) for g, a in agg.items()}
    rates[trk]["ratio"] = round(rates[trk]["multi_view"]["per_1000"] / rates[trk]["frontal"]["per_1000"], 2)
out["exposure"] = dict(videos=exp, switch_rates=rates)

# ------------------------------------------------------------------ where the ownerless tracks lie (seed-0 whole frame, 3072, 15 Hz)
def inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731
pos = {}
for v in VINES:
    rec = J(SUB / f"whole_s0/whole_s0__{v}_s3072_d1_none.json")["videos"][0]
    owned, life = set(), defaultdict(list)
    for fi, (pb, pi, gb, gi) in enumerate(zip(rec["frame_predicted_boxes"], rec["frame_predicted_ids"],
                                              rec["frame_gt_boxes"], rec["frame_gt_ids"])):
        for p_, b_ in zip(pi, pb):
            life[p_].append((fi, b_))
        if pi:
            owned.update(p_ for p_, _ in frame_matches(pb, pi, gb, gi, 0.5))
    c = Counter()
    for p_ in (p_ for p_ in life if p_ not in owned):   # each ownerless track at the middle of its life
        fi, b_ = life[p_][len(life[p_]) // 2]
        gts = rec["frame_gt_boxes"][fi]
        share = [inter(b_, g) / area(b_) for g in gts]
        if sum(inter(b_, g) / area(g) >= 0.5 for g in gts) >= 2:
            c["covers_two_or_more_references"] += 1
        elif share and max(share) >= 0.5:
            c["mostly_inside_a_reference"] += 1
        elif not share or max(share) < 0.1:
            c["away_from_references"] += 1
        else:
            c["partial_overlap"] += 1
    pos[v] = dict(tracks=len(life), ownerless=sum(c.values()), **c,
                  median_reference_area_px=round(st.median(area(g) for f in rec["frame_gt_boxes"] for g in f)))
out["ownerless_position"] = pos

# ------------------------------------------------------------------ spread of the reference counts
out["reference_spread"] = dict(G=[GF[v] for v in VINES], mean=round(st.fmean(Gv), 2),
                               sd=round(st.stdev(Gv), 2), cv=round(st.stdev(Gv) / st.fmean(Gv), 4))

dest = RES / "review_checks_1128.json"
dest.write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: out[k] for k in ("precision_s3072", "fuse_control", "apple_signs", "pp6", "spearman_exact",
                                       "merges", "interventions", "relink", "reference_spread")}, indent=1))
print(json.dumps(out["exposure"]["switch_rates"], indent=1))
print(json.dumps(out["per_vine"], indent=1))
