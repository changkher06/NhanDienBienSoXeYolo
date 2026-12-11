"""Đo cơ chế CHỐT BIỂN (ưu tiên chính xác, cho phạt nguội) so với bỏ phiếu đơn giản: tách từng thành phần (ablation).

Không đổi mặc định của demo: script này vá tạm Track.add / ocr_due của demo_webcam lúc chạy.

1) dump   : chạy pipeline thật trên video, TẮT chốt (mọi track được đọc OCR mỗi --ocr-every khung, không loại track),
            lưu MỌI lượt đọc (track, khung, chuỗi, độ tin cậy, trung vị tỉ lệ hộp) + vài ảnh cắt rõ nhất mỗi track.
     python src/eval_lock_ablation.py dump --out results/lock_ablation/video1080p --video D:/.../video1080p.mp4
2) sheets : ghép ảnh cắt các track cần gán nhãn thành bảng ảnh (để người/Claude đọc biển thật) + labels_todo.csv
     python src/eval_lock_ablation.py sheets --dir results/lock_ablation/video1080p
3) replay : chạy lại mọi luật chốt trên cùng dòng lượt đọc (giả lập cả nhịp kiểm tra lại mỗi --verify-every khung),
            so với labels.csv (track,gt: chuỗi biển thật | JUNK = không phải biển | ? = biển không đọc được)
     python src/eval_lock_ablation.py replay --dir results/lock_ablation/video1080p [--dir ...]
4) live   : chạy pipeline thật với một luật (để đo FPS thật):  ... live --policy baseline --video ... (tham số demo)
"""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_webcam as dw  # noqa: E402
from ocr_common import vn_plate_ok  # noqa: E402

# ------------------------------------------------------------------ các luật chốt
# fmt: chuỗi chốt phải đúng định dạng biển VN (luật chặt) | vote: "plural" = đếm phiếu thô trên mọi lượt đọc,
# "weighted" = phiếu có trọng số của demo (tin cậy × thưởng định dạng × giảm dần theo thời gian, cửa sổ 12, bỏ phiếu cũ
# khi 3 lần liền ra chuỗi mới) + chiếm ≥ share | conf: tin cậy TB ≥ 0,3 | hist: ≥60% trong 20 lần đọc gần nhất |
# aspect: trung vị tỉ lệ hộp ≥ 0,93 | verify: biển đã chốt vẫn đọc lại mỗi 10 khung, 2 lần đọc rõ khác thì mở khoá
# (tắt = chốt vĩnh viễn, thôi đọc) | reject: thôi đọc track 6 lần liền không ra biển VN.
FULL = dict(n=5, fmt=True, vote="weighted", conf=True, hist=True, aspect=True, verify=True, reject=True)
BASE = dict(n=5, fmt=False, vote="plural", conf=False, hist=False, aspect=False, verify=False, reject=False)
POLICIES = {
    "single": dict(BASE, n=1),
    "baseline": dict(BASE),
    "+fmt": dict(BASE, fmt=True),
    "+weighted": dict(BASE, fmt=True, vote="weighted"),
    "+conf": dict(BASE, fmt=True, vote="weighted", conf=True),
    "+hist": dict(BASE, fmt=True, vote="weighted", conf=True, hist=True),
    "+aspect": dict(BASE, fmt=True, vote="weighted", conf=True, hist=True, aspect=True),
    "full": dict(FULL),
    "full-fmt": dict(FULL, fmt=False),
    "full-weighted": dict(FULL, vote="plural"),
    "full-conf": dict(FULL, conf=False),
    "full-hist": dict(FULL, hist=False),
    "full-aspect": dict(FULL, aspect=False),
    "full-verify": dict(FULL, verify=False),
    "full-unlock3": dict(FULL, unlock=3),   # độ nhạy: cần 3 lần đọc rõ khác mới mở khoá (mặc định demo: 2)
    "full-unlock4": dict(FULL, unlock=4),
}
LADDER = ["single", "baseline", "+fmt", "+weighted", "+conf", "+hist", "+aspect", "full"]
ABLATE = ["full", "full-fmt", "full-weighted", "full-conf", "full-hist", "full-aspect", "full-verify"]
P = dict(FULL)   # luật đang dùng (policy_add đọc biến này)


def _plural(self):
    cnt = Counter(t for t in self._all if t)
    if not cnt:
        return "", 0.0, 0
    best, k = cnt.most_common(1)[0]
    return best, k / sum(cnt.values()), k


def policy_add(self, text, conf, clear=None, evidence=None):
    """Bản sao Track.add của demo, có công tắc cho từng thành phần (P). Với P = FULL cho kết quả giống hệt bản gốc."""
    L = dw.LOCK
    clear = L["clear"] if clear is None else clear
    if not hasattr(self, "_all"):
        self._all, self._allc = [], []
    self.n_ocr += 1
    if text and vn_plate_ok(text):
        self.n_valid += 1
    elif P["reject"] and not self.locked and self.n_valid == 0 and self.n_ocr >= dw.PLATE_FILTER["reject_after"]:
        self.rejected = True
    if text:
        self.history.append(text)
    if self.locked:
        if not P["verify"]:
            return
        if text == self.locked:
            self.readings.append((text, conf))
            self.challenge.clear()
            self._keep_crop(text, conf, evidence)
            return
        if text and conf >= clear:
            self.challenge.append((text, conf))
            self._keep_crop(text, conf, evidence)
            if len(self.challenge) >= L["unlock_reads"]:
                self.unlocked_from = self.locked
                self.readings.clear()
                self.readings.extend(self.challenge)
                self._all = [t for t, _ in self.challenge]
                self._allc = [c for _, c in self.challenge]
                self.locked, self.plate_id = None, None
                self.locked_share = self.locked_conf = 0.0
                self.challenge = []
                self.ev_quality = -1.0
                self._prune_crops()
        return
    self.readings.append((text, conf))
    self._all.append(text)
    self._allc.append(conf)
    self._keep_crop(text, conf, evidence)
    if P["vote"] == "weighted":
        rd = list(self.readings)
        if len(rd) >= 4:
            last = [t for t, _ in rd[-3:]]
            prior_best = self._best_of(rd[:-3])
            if last[0] and last.count(last[0]) == 3 and prior_best and last[0] != prior_best:
                self.readings.clear()
                self.readings.extend(rd[-3:])
                self.plate_id = None
        self._prune_crops()
        best, share, support = dw.Track.vote(self)
        ok = bool(best) and support >= P["n"] and share >= L["share"]
        cs = [c for t, c in self.readings if t == best]
    else:
        best, share, support = _plural(self)
        ok = bool(best) and support >= P["n"]
        cs = [c for t, c in zip(self._all, self._allc) if t == best]
    if not ok or (P["fmt"] and not vn_plate_ok(best)):
        return
    if P["conf"] and sum(cs) / max(len(cs), 1) < L["conf"]:
        return
    if P["hist"] and self.history.count(best) < L["hist_share"] * len(self.history):
        return
    if P["aspect"] and float(np.median(self.aspects)) < dw.PLATE_FILTER["lock_aspect"]:
        return
    self.locked, self.locked_share, self.locked_conf = best, share, sum(cs) / max(len(cs), 1)
    self.just_locked = True
    self._prune_crops()


_UNLOCK0 = dw.LOCK["unlock_reads"]


def set_policy(name):
    P.clear()
    P.update(POLICIES[name])
    dw.LOCK["unlock_reads"] = P.get("unlock", _UNLOCK0)


# ------------------------------------------------------------------ 1) dump
def cmd_dump(argv):
    import cv2
    i = argv.index("--out")
    out = Path(argv[i + 1])
    del argv[i:i + 2]
    (out / "crops").mkdir(parents=True, exist_ok=True)
    rows, best = [], defaultdict(list)   # track -> [(điểm, khung, ảnh)]
    orig_add = dw.Track.add

    def add(self, text, conf, clear=None, evidence=None):
        asp = float(np.median(self.aspects))
        if evidence is not None:
            q, crop, f = evidence[0], evidence[1], evidence[2]
            rows.append({"track": self.id, "frame": f, "text": text, "conf": round(float(conf), 4),
                         "aspect": round(asp, 3), "h": crop.shape[0], "sharp": round(float(q), 4)})
            score = float(q) * min(crop.shape[0], 80)
            b = best[self.id]
            b.append((score, f, crop))
            b.sort(key=lambda x: -x[0])
            del b[4:]
        return orig_add(self, text, conf, clear=clear, evidence=evidence)

    dw.Track.add = add
    # tắt chốt và tắt loại track: mọi track được đọc đều đặn -> một dòng lượt đọc chung cho mọi luật
    sys.argv = [sys.argv[0], "--no-show", "--no-db", "--lock-reads", "1000000", "--reject-after", "1000000"] + argv
    try:
        dw.main()
    finally:
        with open(out / "reads.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, ["track", "frame", "text", "conf", "aspect", "h", "sharp"])
            w.writeheader()
            w.writerows(rows)
        for tid, b in best.items():
            for k, (_, f, crop) in enumerate(b):
                cv2.imwrite(str(out / "crops" / f"t{tid}_{k}_f{f:05d}.png"), crop)
        print(f"[dump] {len(rows)} lượt đọc, {len(best)} track -> {out}")


# ------------------------------------------------------------------ 3) replay
def load_reads(d):
    tracks = defaultdict(list)
    with open(Path(d) / "reads.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tracks[int(r["track"])].append((int(r["frame"]), r["text"], float(r["conf"]), float(r["aspect"])))
    for v in tracks.values():
        v.sort()
    return tracks


def simulate(reads, name, verify_every=10, ocr_every=2):
    """Chạy một luật trên dòng lượt đọc của một track. Trả về danh sách sự kiện (khung, 'lock'/'unlock', chuỗi, số lượt
    đọc đã dùng) và số lượt đọc OCR đã dùng."""
    set_policy(name)
    t = dw.Track(0, [0, 0, 1, 1], reads[0][0], 12)
    t.last_ocr = -10**9
    ev, used = [], 0
    for f, text, conf, asp in reads:
        if t.rejected:
            break
        if t.locked and not P["verify"]:
            break
        every = verify_every if (t.locked and not t.challenge) else ocr_every
        if f - t.last_ocr < every and t.readings:
            continue
        t.aspects = deque([asp])
        was = t.locked
        policy_add(t, text, conf)
        t.last_ocr = f
        used += 1
        if t.unlocked_from is not None:
            ev.append((f, "unlock", t.unlocked_from, used))
            t.unlocked_from = None
        if t.locked and t.locked != was:
            ev.append((f, "lock", t.locked, used))
    return ev, used


def check_exact(tracks):
    """Luật FULL qua policy_add phải ra đúng như Track.add gốc của demo."""
    orig = dw.Track.add
    bad = 0
    for tid, reads in tracks.items():
        a, _ = simulate(reads, "full")
        dw.Track.add = orig
        set_policy("full")
        t = dw.Track(0, [0, 0, 1, 1], reads[0][0], 12)
        t.last_ocr = -10**9
        b = []
        for f, text, conf, asp in reads:
            if t.rejected:
                break
            every = 10 if (t.locked and not t.challenge) else 2
            if f - t.last_ocr < every and t.readings:
                continue
            t.aspects = deque([asp])
            was = t.locked
            t.add(text, conf)
            t.last_ocr = f
            if t.unlocked_from is not None:
                b.append(("unlock", t.unlocked_from))
                t.unlocked_from = None
            if t.locked and t.locked != was:
                b.append(("lock", t.locked))
        if [(k, s) for _, k, s, _ in a] != b:
            bad += 1
    return bad


def load_labels(d):
    p = Path(d) / "labels.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {int(r["track"]): r["gt"].strip().upper() for r in csv.DictReader(f) if r["gt"].strip()}


def is_pattern(g):
    """Nhãn biển chỉ đọc được một phần: '.' = một ký tự không đọc được, '*' = phần không đọc được (độ dài bất kỳ).
    Chuỗi chốt khớp mẫu thì không xác định được đúng/sai; không khớp (ký tự đọc được bị sai) thì chắc chắn SAI."""
    return "." in g or "*" in g


def match_pattern(g, s):
    import re
    return bool(re.fullmatch(re.escape(g).replace(r"\.", ".").replace(r"\*", ".*"), s))


def evaluate(d, names, fps_src=60.0):
    tracks = load_reads(d)
    labels = load_labels(d)
    res = {}
    for name in names:
        n_lock = correct = wrong = junk = unk = unl = final_wrong = used = 0
        hit_plates, delays, wrong_list, missing = set(), [], [], set()
        for tid, reads in tracks.items():
            ev, u = simulate(reads, name)
            used += u
            last = None
            for f, kind, s, k in ev:
                if kind == "unlock":
                    unl += 1
                    last = None
                    continue
                n_lock += 1
                last = s
                gt = labels.get(tid)
                if gt is None:
                    missing.add(tid)
                elif gt == "?" or (is_pattern(gt) and match_pattern(gt, s)):
                    unk += 1
                elif gt == s:
                    correct += 1
                    if gt not in hit_plates:
                        delays.append((f - reads[0][0]) / fps_src)
                    hit_plates.add(gt)
                else:
                    wrong += 1
                    junk += gt == "JUNK"
                    wrong_list.append((tid, s, gt))
            g = labels.get(tid)
            if last is not None and g not in (None, "?", last) and not (is_pattern(g) and match_pattern(g, last)):
                final_wrong += 1
        gt_plates = {g for g in labels.values() if g not in ("JUNK", "?") and not is_pattern(g)}
        judged = correct + wrong
        res[name] = dict(locks=n_lock, correct=correct, wrong=wrong, junk=junk, unknown=unk, unlocks=unl,
                         final_wrong=final_wrong,
                         wrong_rate=wrong / judged if judged else 0.0,
                         plates=len(gt_plates), plates_hit=len(hit_plates & gt_plates),
                         miss_rate=1 - len(hit_plates & gt_plates) / len(gt_plates) if gt_plates else 0.0,
                         delay_med=float(np.median(delays)) if delays else 0.0, ocr_reads=used,
                         unlabeled=sorted(missing), wrong_list=wrong_list)
    return res


def cmd_replay(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--check", action="store_true", help="kiểm tra policy_add(FULL) == Track.add gốc")
    a = ap.parse_args(argv)
    names = a.policies.split(",")
    allres = {}
    for d in a.dir:
        if a.check:
            print(f"[check] {d}: {check_exact(load_reads(d))} track khác bản gốc")
        allres[d] = evaluate(d, names)
    hdr = f"{'luật':<15}{'chốt':>6}{'đúng':>6}{'sai':>5}{'rác':>5}{'?':>4}{'%sai':>7}{'biển trúng':>12}{'%bỏ sót':>9}" \
          f"{'mở khoá':>9}{'sai cuối':>9}{'trễ(s)':>8}{'lượt OCR':>10}"
    for d, res in allres.items():
        print(f"\n== {d}\n{hdr}")
        for n, r in res.items():
            print(f"{n:<15}{r['locks']:>6}{r['correct']:>6}{r['wrong']:>5}{r['junk']:>5}{r['unknown']:>4}"
                  f"{r['wrong_rate'] * 100:>6.1f}%{r['plates_hit']:>6}/{r['plates']:<5}{r['miss_rate'] * 100:>8.1f}%"
                  f"{r['unlocks']:>9}{r['final_wrong']:>9}{r['delay_med']:>8.2f}{r['ocr_reads']:>10}")
            if r["unlabeled"]:
                print(f"   !! {len(r['unlabeled'])} track chốt chưa có nhãn")
    out = Path(a.dir[0]).parent / "replay.json"
    out.write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
    print("->", out)


def track_metrics(d, name, fps_src=60.0):
    """Chỉ số theo TRACK (một xe đi qua): track có chốt, track từng bị chốt sai (dù sau đó mở khoá), track kết thúc với
    biển sai, track kết thúc ở trạng thái mở khoá; biển (chuỗi thật khác nhau) được chốt đúng ít nhất một lần."""
    tracks, labels = load_reads(d), load_labels(d)
    m = Counter()
    hit, delays = set(), []

    def judge(g, s):
        if g in (None, "?") or (is_pattern(g) and match_pattern(g, s)):
            return "U"
        return "C" if g == s else "W"

    for tid, reads in tracks.items():
        ev, used = simulate(reads, name)
        m["ocr"] += used
        g = labels.get(tid)
        js = []
        for f, kind, s, _ in ev:
            if kind == "unlock":
                m["unlock_" + js[-1]] += 1
                js.append("X")
                continue
            j = judge(g, s)
            js.append(j)
            if j == "C" and g not in hit:
                hit.add(g)
                delays.append((f - reads[0][0]) / fps_src)
        locks = [j for j in js if j != "X"]
        if not locks:
            continue
        m["locked"] += 1
        m["junk"] += g == "JUNK"
        if "W" in locks:
            m["ever_wrong"] += 1
        if "C" in locks or "W" in locks:
            m["judged"] += 1
        if js[-1] == "X":
            m["end_unlocked"] += 1
        else:
            m["end_" + js[-1]] += 1
    plates = {g for g in labels.values() if g not in ("JUNK", "?") and not is_pattern(g)}
    m["plates"], m["plates_hit"] = len(plates), len(hit & plates)
    return m, delays


def cmd_table(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", required=True)
    ap.add_argument("--policies", default=",".join(p for p in POLICIES if p != "single"))
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    lines = ["| Luật | Track có chốt | Track từng chốt SAI (tỉ lệ) | Chốt vào vật không phải biển | Kết thúc: đúng / sai / "
             "đã mở khoá / không rõ | Độ chính xác lúc kết thúc | Biển chốt đúng / tổng biển | Tỉ lệ bỏ sót | "
             "Trễ chốt trung vị (s) | Lượt OCR |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for name in a.policies.split(","):
        tot, dl = Counter(), []
        for d in a.dir:
            m, de = track_metrics(d, name)
            tot.update(m)
            dl += de
        out[name] = dict(tot, delay_med=float(np.median(dl)) if dl else 0.0)
        wr = tot["ever_wrong"] / tot["judged"] if tot["judged"] else 0
        miss = 1 - tot["plates_hit"] / tot["plates"] if tot["plates"] else 0
        prec = tot["end_C"] / (tot["end_C"] + tot["end_W"]) if tot["end_C"] + tot["end_W"] else 0
        lines.append(f"| {name} | {tot['locked']} | {tot['ever_wrong']} ({wr * 100:.1f}%) | {tot['junk']} | "
                     f"{tot['end_C']} / {tot['end_W']} / {tot['end_unlocked']} / {tot['end_U']} | {prec * 100:.1f}% | "
                     f"{tot['plates_hit']}/{tot['plates']} | {miss * 100:.1f}% | "
                     f"{float(np.median(dl)) if dl else 0:.2f} | {tot['ocr']} |")
    txt = "\n".join(lines)
    print(txt)
    if a.out:
        a.out.write_text(txt + "\n", encoding="utf-8")
        a.out.with_suffix(".json").write_text(json.dumps(out, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ 2) sheets
def cmd_sheets(argv):
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--min-reads", type=int, default=5, help="cũng gán nhãn mọi track có ≥ N lượt đọc ra chuỗi biển VN")
    ap.add_argument("--per", type=int, default=30)
    a = ap.parse_args(argv)
    d = Path(a.dir)
    tracks = load_reads(d)
    need = {}
    for name in a.policies.split(","):
        for tid, reads in tracks.items():
            for _, kind, s, _ in simulate(reads, name)[0]:
                if kind == "lock":
                    need.setdefault(tid, set()).add(s)
    for tid, reads in tracks.items():
        if sum(1 for r in reads if r[1] and vn_plate_ok(r[1])) >= a.min_reads:
            need.setdefault(tid, set())
    have = load_labels(d)
    todo = sorted(t for t in need if t not in have)
    crops = defaultdict(list)
    for p in sorted((d / "crops").glob("t*.png")):
        crops[int(p.name.split("_")[0][1:])].append(p)
    (d / "sheets").mkdir(exist_ok=True)
    with open(d / "labels_todo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["track", "frames", "n_reads", "top_reads", "locked_as"])
        for tid in todo:
            rd = tracks[tid]
            top = Counter(r[1] for r in rd if r[1]).most_common(4)
            w.writerow([tid, f"{rd[0][0]}-{rd[-1][0]}", len(rd), " ".join(f"{t}:{k}" for t, k in top),
                        " ".join(sorted(need[tid]))])
    cell_w, cell_h = 330, 150
    for s in range(0, len(todo), a.per):
        part = todo[s:s + a.per]
        cols = 3
        rows_n = (len(part) + cols - 1) // cols
        sheet = np.full((rows_n * cell_h, cols * cell_w, 3), 255, np.uint8)
        for k, tid in enumerate(part):
            y0, x0 = (k // cols) * cell_h, (k % cols) * cell_w
            imgs = [cv2.imread(str(p)) for p in crops[tid][:2]]
            x = x0 + 5
            for im in imgs:
                if im is None:
                    continue
                sc = min(100 / im.shape[0], 155 / im.shape[1])
                im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                sheet[y0 + 22:y0 + 22 + im.shape[0], x:x + im.shape[1]] = im
                x += im.shape[1] + 5
            top = Counter(r[1] for r in tracks[tid] if r[1]).most_common(2)
            cv2.putText(sheet, f"#{tid}", (x0 + 5, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)
            cv2.putText(sheet, " ".join(t for t, _ in top), (x0 + 60, y0 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (120, 120, 120), 1)
        cv2.imwrite(str(d / "sheets" / f"sheet_{s // a.per:02d}.png"), sheet)
    print(f"[sheets] {len(need)} track cần nhãn, {len(todo)} chưa có -> {d / 'sheets'}")


# ------------------------------------------------------------------ 4) live
def cmd_live(argv):
    i = argv.index("--policy")
    name = argv[i + 1]
    del argv[i:i + 2]
    set_policy(name)
    dw.Track.add = policy_add
    if not P["verify"]:
        orig_due = dw.ocr_due

        def due(active, *a, **k):
            return orig_due([t for t in active if not t.locked], *a, **k)

        dw.ocr_due = due
    extra = [] if P["reject"] else ["--reject-after", "1000000"]
    sys.argv = [sys.argv[0], "--no-show", "--no-db"] + extra + argv
    print(f"[live] luật {name}: {P}")
    dw.main()


if __name__ == "__main__":
    cmd, rest = sys.argv[1], sys.argv[2:]
    {"dump": cmd_dump, "replay": cmd_replay, "table": cmd_table, "sheets": cmd_sheets, "live": cmd_live}[cmd](rest)
