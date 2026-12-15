"""
Make two paper figures from your own ISLES'24 scans (no internet images, so no copyright issues).

  Figure_stroke_vs_normal.png        stroke slice vs lesion-free slice, NCCT and follow-up MRI, 2 patients
  Figure_preprocessing_before_after.png   before / after preprocessing for NCCT, CT perfusion and MRI
  figure_captions.txt                patient IDs, slices and volumes to put in the captions

Run with no arguments (Run button works):
    python preprocessing_figures.py
Options:
    --root     ISLES'24 train folder      (default D:\\Rabia_phd\\train)
    --isles22  ISLES'22 folder, used for MRI only if ISLES'24 follow-up MRI is not in NCCT space
               (default D:\\Rabia_phd\\isles22)
    --out      output folder              (default D:\\Rabia_phd\\outputs)
    --sids     pick patients yourself, e.g. --sids sub-stroke0005 sub-stroke0042

Note: ISLES'24 has no healthy controls. "Normal" panels are lesion-free slices of the same patient,
and the captions say so.
"""
import argparse, json, os
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

DEFAULT_WINDOWS = {"cbf": [0.0, 117.31], "cbv": [0.1, 42.69], "mtt": [0.26, 27.47], "tmax": [0.27, 21.97]}
CT_WINDOWS = [(40, 80), (40, 40), (80, 200)]   # same three windows as train_ct_encoder.py
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5})


# ------------------------------------------------------------------ files
def first(base, patterns):
    if base is None or not Path(base).exists():
        return None
    for p in patterns:
        hits = sorted(Path(base).glob(p))
        if hits:
            return hits[0]
    return None


def files24(root, sid):
    raw, der = root / "raw_data" / sid, root / "derivatives" / sid
    f = {"ncct": first(raw / "ses-01", ["*ncct*.nii.gz"]) or first(raw, ["**/*ncct*.nii.gz"]),
         "mask": first(der / "ses-02", ["*lesion*msk*.nii.gz"]) or first(der, ["**/*lesion*msk*.nii.gz"])}
    for m in ("cbf", "tmax"):
        pats = [f"ses-01/perfusion-maps/*space-ncct*{m}*.nii.gz", f"ses-01/perfusion-maps/*{m}*.nii.gz", f"**/*{m}*.nii.gz"]
        f[m] = first(der, pats) or first(raw, pats)
    for m in ("dwi", "adc"):
        f[m] = (first(der / "ses-02", [f"*space-ncct*{m}*.nii.gz", f"*{m}*.nii.gz"])
                or first(raw / "ses-02", [f"*space-ncct*{m}*.nii.gz", f"*{m}*.nii.gz"]))
    return f


def load(p):
    img = nib.as_closest_canonical(nib.load(str(p)))
    return np.asanyarray(img.dataobj, dtype=np.float32), float(np.prod(img.header.get_zooms()[:3])) / 1000.0


def view(sl):
    """axial slice -> radiological display (anterior up, patient's left on image right)"""
    return np.fliplr(np.rot90(sl))


def bbox(sl2d, margin=6):
    ys, xs = np.where(sl2d)
    if len(ys) == 0:
        return slice(None), slice(None)
    return (slice(max(ys.min() - margin, 0), ys.max() + margin + 1),
            slice(max(xs.min() - margin, 0), xs.max() + margin + 1))


# ------------------------------------------------------------------ slice choice
def pick_slices(mask, brain):
    """lesion slice = largest lesion area; lesion-free slice = no lesion, similar brain area, nearest level"""
    area = mask.sum(axis=(0, 1))
    z_les = int(np.argmax(area))
    b = brain.sum(axis=(0, 1))
    free = [z for z in range(mask.shape[2]) if area[z] == 0 and b[z] >= 0.8 * b[z_les]]
    if not free:
        free = [z for z in range(mask.shape[2]) if area[z] == 0]
    far = [z for z in free if abs(z - z_les) >= 3] or free     # keep clear of the lesion's edge slices
    z_norm = min(far, key=lambda z: abs(z - z_les)) if far else z_les
    return z_les, z_norm


def norm01(x, lo, hi):
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


def window3(sl):
    return np.stack([norm01(sl, c - w / 2, c + w / 2) for c, w in CT_WINDOWS], -1)


def resize224(rgb):
    from PIL import Image
    return np.asarray(Image.fromarray((rgb * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0


def zscore_brain(v):
    m = v > np.percentile(v[v > 0], 2) if (v > 0).any() else v != 0
    mu, sd = v[m].mean(), v[m].std() + 1e-6
    out = np.full_like(v, -2.0)                 # outside brain shown black (nnU-Net itself stores 0 there)
    out[m] = (v[m] - mu) / sd
    return out, m


# ------------------------------------------------------------------ MRI source
def isles22_cases(root22):
    root22 = Path(root22)
    if not root22.exists():
        return []
    dwis = sorted(p for p in root22.rglob("*_dwi.nii*"))
    cases = []
    for d in dwis:
        stem = d.name.split("_dwi")[0]
        adc = next(iter(sorted(root22.rglob(f"{stem}*_adc.nii*"))), None)
        msk = next(iter(sorted(root22.rglob(f"{stem}*msk*.nii*"))), None)
        if adc is not None and msk is not None:
            cases.append((stem, d, adc, msk))
    return cases


def mri_examples(root, sids, root22, n):
    """follow-up DWI/ADC for the chosen ISLES'24 patients if in NCCT space; else ISLES'22 cases"""
    out = []
    for sid in sids:
        f = files24(root, sid)
        if f["dwi"] is None or f["mask"] is None:
            continue
        dwi, _ = load(f["dwi"]); msk, ml = load(f["mask"])
        if dwi.shape != msk.shape:
            continue
        adc = load(f["adc"])[0] if f["adc"] is not None else None
        if adc is not None and adc.shape != dwi.shape:
            adc = None
        out.append(dict(name=sid, src="ISLES'24 follow-up", dwi=dwi, adc=adc, mask=msk > 0, ml=ml))
    if len(out) >= n:
        return out[:n]
    cases = isles22_cases(root22)
    if not cases:
        return out
    vols = []
    for stem, d, a, m in cases[:250]:
        mm, ml = load(m)
        vols.append(mm.sum() * ml)
    order = list(np.argsort(vols))
    picks = []
    for q in (0.8, 0.5, 0.3, 0.9, 0.2):
        k = order[int(q * (len(order) - 1))]
        if k not in picks:
            picks.append(k)
    for k in picks:
        if len(out) >= n:
            break
        stem, d, a, m = cases[k]
        dwi, _ = load(d); adc, _ = load(a); msk, ml = load(m)
        if dwi.shape != msk.shape:
            continue
        out.append(dict(name=stem, src="ISLES'22", dwi=dwi, adc=adc if adc.shape == dwi.shape else None,
                        mask=msk > 0, ml=ml))
    return out


# ------------------------------------------------------------------ drawing helpers
def show(ax, img, title, cmap="gray", vmin=None, vmax=None, outline=None, overlay=None):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    if overlay is not None:
        for m, col in overlay:
            ax.imshow(np.ma.masked_where(~m, m), cmap=ListedColormap([col]), alpha=0.55, interpolation="nearest")
    if outline is not None and outline.any():
        ax.contour(outline.astype(float), levels=[0.5], colors=["#ff2d2d"], linewidths=0.7)
    ax.set_title(title, fontsize=6.3, pad=2)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def hist_pair(fig, cell, before, after, lab_b, lab_a, col_b="#7b8794", col_a="#3f8a4a"):
    sub = cell.subgridspec(2, 1, hspace=0.9)
    for i, (v, lab, col) in enumerate(((before, lab_b, col_b), (after, lab_a, col_a))):
        a = fig.add_subplot(sub[i])
        v = v[np.isfinite(v)]
        a.hist(v, bins=60, color=col, linewidth=0)
        a.set_title(lab, fontsize=5.8, pad=1.5)
        a.tick_params(labelsize=4.8, length=1.5, pad=1)
        a.set_yticks([])
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)


def row_label(ax, text):
    ax.text(-0.08, 0.5, text, transform=ax.transAxes, rotation=90, ha="right", va="center",
            fontsize=6.8, fontweight="bold")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=r"D:\Rabia_phd\train", type=Path)
    ap.add_argument("--isles22", default=r"D:\Rabia_phd\isles22", type=Path)
    ap.add_argument("--out", default=r"D:\Rabia_phd\outputs", type=Path)
    ap.add_argument("--windows", default=None, help="ctp_windows.json (default: nnUNet_raw\\Dataset004_ISLES24_CTP)")
    ap.add_argument("--sids", nargs="*", default=None)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    raw = a.root / "raw_data"
    if not raw.exists():
        raise SystemExit(f"Not found: {raw}\nGive the ISLES'24 train folder with --root")

    wfile = Path(a.windows) if a.windows else Path(os.environ.get("nnUNet_raw", "")) / "Dataset004_ISLES24_CTP" / "ctp_windows.json"
    windows = json.load(open(wfile)) if wfile.is_file() else DEFAULT_WINDOWS
    print("CTP windows:", "from " + str(wfile) if wfile.is_file() else "defaults from the CTP run", windows)

    # ---- choose 2 patients: lesion volume at the 80th and 50th percentile (or --sids)
    subs = sorted(d.name for d in raw.iterdir() if d.is_dir() and d.name.startswith("sub-"))
    if a.sids:
        chosen = a.sids
    else:
        vols = {}
        for sid in subs:
            f = files24(a.root, sid)
            if f["ncct"] is None or f["mask"] is None or f["tmax"] is None or f["cbf"] is None:
                continue
            m, ml = load(f["mask"])
            if m.sum() > 0:
                vols[sid] = float((m > 0).sum() * ml)
        if len(vols) < 2:
            raise SystemExit("Fewer than 2 patients with NCCT, CTP maps and a lesion mask were found.")
        ids = sorted(vols, key=vols.get)
        i1, i2 = int(0.8 * (len(ids) - 1)), int(0.5 * (len(ids) - 1))
        if i2 == i1:
            i2 = max(i1 - 1, 0) if i1 > 0 else 1
        chosen = [ids[i1], ids[i2]]
        print(f"{len(vols)} patients usable; chose {chosen} (lesion volume 80th and 50th percentile)")

    pats = []
    for sid in chosen:
        f = files24(a.root, sid)
        ct, _ = load(f["ncct"]); m, ml = load(f["mask"]); m = m > 0
        if m.shape != ct.shape:
            raise SystemExit(f"{sid}: lesion mask and NCCT are not the same size; pick another patient with --sids")
        brain = (ct > 0) & (ct < 100)
        z_les, z_norm = pick_slices(m, brain)
        pats.append(dict(sid=sid, f=f, ct=ct, mask=m, ml=ml, z_les=z_les, z_norm=z_norm,
                         vol=float(m.sum() * ml), crop=None))
    mris = mri_examples(a.root, chosen, a.isles22, 2)
    if not mris:
        print("WARNING: no follow-up MRI found (ISLES'24 in NCCT space or ISLES'22); MRI panels are left out.")

    cap = []

    # ================================================= Figure A: stroke vs lesion-free
    ncols = 5 if mris else 3
    figA, axs = plt.subplots(2, ncols, figsize=(7.2, 3.15 if ncols == 5 else 4.3))
    figA.subplots_adjust(left=0.05, right=0.995, top=0.9, bottom=0.02, wspace=0.04, hspace=0.18)
    for r, p in enumerate(pats):
        ct = p["ct"]
        head = view(ct[:, :, p["z_les"]] > -100)
        cy, cx = bbox(head)
        les = view(ct[:, :, p["z_les"]])[cy, cx]
        nrm_full = view(ct[:, :, p["z_norm"]])
        ny, nx = bbox(nrm_full > -100)
        msk = view(p["mask"][:, :, p["z_les"]])[cy, cx]
        show(axs[r, 0], nrm_full[ny, nx], "NCCT, lesion-free slice", vmin=0, vmax=80)
        show(axs[r, 1], les, "NCCT, stroke slice", vmin=0, vmax=80)
        show(axs[r, 2], les, f"+ final infarct ({p['vol']:.0f} mL)", vmin=0, vmax=80, outline=msk)
        row_label(axs[r, 0], f"Patient {chr(65 + r)}")
        cap.append(f"Figure A row {r + 1}: {p['sid']}, NCCT stroke slice z={p['z_les']}, lesion-free slice "
                   f"z={p['z_norm']}, final infarct {p['vol']:.1f} mL")
        if mris:
            mr = mris[min(r, len(mris) - 1)]
            dwi = mr["dwi"]
            zl, zn = pick_slices(mr["mask"], dwi > np.percentile(dwi[dwi > 0], 2) if (dwi > 0).any() else dwi != 0)
            hd = view(dwi[:, :, zl] > 0)
            my, mx = bbox(hd)
            pos = dwi[dwi > 0]
            vmax = max(np.percentile(pos, 99.8), 1.6 * np.median(pos))
            n_full = view(dwi[:, :, zn]); qy, qx = bbox(n_full > 0)
            show(axs[r, 3], n_full[qy, qx], "DWI, lesion-free slice", vmin=0, vmax=vmax)
            show(axs[r, 4], view(dwi[:, :, zl])[my, mx], "DWI, stroke slice", vmin=0, vmax=vmax,
                 outline=view(mr["mask"][:, :, zl])[my, mx])
            cap.append(f"   MRI row {r + 1}: {mr['src']} {mr['name']}, stroke slice z={zl}, lesion-free z={zn}, "
                       f"lesion {mr['mask'].sum() * mr['ml']:.1f} mL")
    src = ", ".join(sorted({m["src"] for m in mris})) if mris else ""
    figA.text(0.05, 0.975, "Red outline: expert final-infarct mask. ISLES'24 has no healthy controls; "
              "'lesion-free' slices are from the same patient." + (f" DWI: {src}." if src else ""),
              fontsize=6, style="italic", va="top")
    for ext in ("png", "pdf"):
        figA.savefig(a.out / f"Figure_stroke_vs_normal.{ext}", dpi=400)
    plt.close(figA)

    # ================================================= Figure B: before / after preprocessing
    p = pats[0]
    z = p["z_les"]
    ct = p["ct"]
    cy, cx = bbox(view(ct[:, :, z] > -100))
    sl = view(ct[:, :, z])[cy, cx]
    nrows = 3 if mris else 2
    figB = plt.figure(figsize=(7.2, 1.62 * nrows + 0.25))
    gs = figB.add_gridspec(nrows, 5, left=0.05, right=0.99, top=0.95, bottom=0.03, wspace=0.12, hspace=0.32,
                           width_ratios=[1, 1, 1, 1, 1.05])

    # --- NCCT
    ax = [figB.add_subplot(gs[0, i]) for i in range(4)]
    show(ax[0], sl, f"Before: raw NCCT\nfull range [{sl.min():.0f}, {sl.max():.0f}] HU", vmin=sl.min(), vmax=sl.max())
    # same steps as the paper (ct_embedding.py): window -100..90 HU -> 0-1 -> 224x224 -> 3 equal channels
    w = norm01(sl, -100, 90)
    show(ax[1], w, "After: window \u2212100 to 90 HU\n\u2192 0\u20131 (ImageNet encoder)")
    show(ax[2], resize224(np.stack([w, w, w], -1))[..., 0], "After: 224\u00d7224, copied to\n3 channels \u2192 ResNet50")
    show(ax[3], norm01(sl, -10, 90), "AISD encoder input:\nwindow \u221210 to 90 HU \u2192 0\u20131")
    row_label(ax[0], "NCCT")
    head = ct[ct > -100]
    hist_pair(figB, gs[0, 4], np.clip(head, -1024, 3000)[::7], norm01(head, -100, 90)[::7],
              "before: HU", "after: \u2212100 to 90 HU (0\u20131)")

    # --- CTP
    tmax, _ = load(p["f"]["tmax"]); cbf, _ = load(p["f"]["cbf"])
    same = tmax.shape == ct.shape and cbf.shape == ct.shape
    tsl = view(tmax[:, :, z])[cy, cx] if same else view(tmax[:, :, tmax.shape[2] // 2])
    csl = view(cbf[:, :, z])[cy, cx] if same else view(cbf[:, :, cbf.shape[2] // 2])
    tlo, thi = windows["tmax"]
    # brain = real tissue only: resampling leaves tiny non-zero values in the background,
    # which would pull the healthy-tissue CBF reference to ~0 and make the core empty
    brain_p = np.isfinite(cbf) & np.isfinite(tmax) & (cbf > 1.0) & (tmax > 0.5)
    mid = tmax.shape[0] // 2
    t6 = brain_p & (tmax > 6)
    side = np.zeros_like(brain_p)
    if t6[:mid].sum() >= t6[mid:].sum():
        side[mid:] = True          # lesion on the left half -> reference on the right half
    else:
        side[:mid] = True
    healthy = brain_p & side & (tmax < 4)
    ref = np.median(cbf[healthy]) if healthy.sum() > 100 else np.median(cbf[brain_p])
    hyp = (tmax > 6) & brain_p
    core = hyp & (cbf < 0.3 * ref)
    ax = [figB.add_subplot(gs[1, i]) for i in range(4)]
    show(ax[0], tsl, f"Before: raw Tmax\n[{np.nanmin(tsl):.1f}, {np.nanmax(tsl):.1f}] s", cmap="gray",
         vmin=np.nanmin(tsl), vmax=np.nanmax(tsl))
    show(ax[1], norm01(tsl, tlo, thi), f"After: Tmax windowed\n[{tlo:.2f}, {thi:.2f}] s → 0–1", cmap="turbo",
         vmin=0, vmax=1)
    clo, chi = windows["cbf"]
    show(ax[2], norm01(csl, clo, chi), f"After: CBF windowed\n[{clo:.0f}, {chi:.0f}] → 0–1", cmap="turbo",
         vmin=0, vmax=1)
    under = norm01(sl, 0, 80) if same else norm01(tsl, tlo, thi)
    hz = view(hyp[:, :, z])[cy, cx] if same else view(hyp[:, :, hyp.shape[2] // 2])
    cz = view(core[:, :, z])[cy, cx] if same else view(core[:, :, core.shape[2] // 2])
    _, mlp = load(p["f"]["tmax"])
    show(ax[3], under, f"Features: core {core.sum() * mlp:.0f} mL (red),\npenumbra "
         f"{max(hyp.sum() - core.sum(), 0) * mlp:.0f} mL (yellow)",
         overlay=[(hz & ~cz, "#ffd400"), (cz, "#ff2d2d")])
    row_label(ax[0], "CT perfusion")
    tv = tmax[brain_p]
    hist_pair(figB, gs[1, 4], tv[::5], norm01(tv, tlo, thi)[::5], "before: Tmax (s)", "after: windowed (0–1)")
    cap.append(f"Figure B (patient A, {p['sid']}, slice z={z}): core {core.sum() * mlp:.1f} mL, hypoperfusion "
               f"(Tmax>6 s) {hyp.sum() * mlp:.1f} mL, CBF reference {ref:.1f}; CTP in NCCT space: {same}")

    # --- MRI
    if mris:
        mr = mris[0]
        dwi = mr["dwi"]
        zr, bm = zscore_brain(dwi)
        zl, _ = pick_slices(mr["mask"], bm)
        my, mx = bbox(view(dwi[:, :, zl] > 0))
        d_sl = view(dwi[:, :, zl])[my, mx]
        z_sl = view(zr[:, :, zl])[my, mx]
        m_sl = view(mr["mask"][:, :, zl])[my, mx]
        ax = [figB.add_subplot(gs[2, i]) for i in range(4)]
        show(ax[0], d_sl, f"Before: raw DWI\n[{d_sl.min():.0f}, {d_sl.max():.0f}] a.u.", vmin=d_sl.min(), vmax=d_sl.max())
        show(ax[1], z_sl, "After: z-score in brain\n(nnU-Net input)", vmin=-2, vmax=4)
        if mr["adc"] is not None:
            a_sl = view(mr["adc"][:, :, zl])[my, mx]
            show(ax[2], a_sl, "ADC (lesion is dark)", vmin=0, vmax=np.percentile(a_sl[a_sl > 0], 99) if (a_sl > 0).any() else None)
        else:
            ax[2].axis("off")
        vol = mr["mask"].sum() * mr["ml"]
        show(ax[3], z_sl, f"Mask → infarct volume\n{vol:.0f} mL → log(1 + mL) = {np.log1p(vol):.2f}",
             vmin=-2, vmax=4, overlay=[(m_sl, "#ff2d2d")])
        row_label(ax[0], f"Follow-up MRI\n({mr['src']})")
        hist_pair(figB, gs[2, 4], dwi[bm][::9], zr[bm][::9], "before: DWI (a.u.)", "after: z-score")
        cap.append(f"Figure B MRI row: {mr['src']} {mr['name']}, slice z={zl}, lesion {vol:.1f} mL")

    for ext in ("png", "pdf"):
        figB.savefig(a.out / f"Figure_preprocessing_before_after.{ext}", dpi=400)
    plt.close(figB)

    (a.out / "figure_captions.txt").write_text("\n".join(cap), encoding="utf-8")
    print("\n".join(cap))
    print("\nSaved in", a.out, ":\n  Figure_stroke_vs_normal.png / .pdf\n  Figure_preprocessing_before_after.png / .pdf"
          "\n  figure_captions.txt\nSend me the two PNGs and figure_captions.txt and I will add them to the paper.")


if __name__ == "__main__":
    main()
