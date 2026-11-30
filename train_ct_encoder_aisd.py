"""Fine-tune the NCCT encoder on AISD (an independent ischemic NCCT dataset), then embed ISLES'24.

WHY
  The old encoder was fine-tuned on ISLES'24 itself (out-of-fold). Here the encoder never sees an
  ISLES'24 patient: it learns "does this NCCT slice show infarct?" on AISD (397 NCCT scans,
  lesions drawn on NCCT with DWI as reference). Every ISLES'24 patient is then embedded by the
  same frozen encoder, so no out-of-fold trick is needed and no outcome is ever used.

STEPS (Windows PowerShell)
  pip install pydicom torch torchvision nibabel scikit-learn pandas pillow
  1) inspect (seconds) - checks the AISD folder layout and writes orientation_check.png:
       python train_ct_encoder_aisd.py inspect --aisd D:\\AISD --isles24 D:\\Rabia_phd\\train --out D:\\Rabia_phd\\outputs
     Send the printed output and orientation_check.png before step 2.
  2) train + embed (about 1-2 hours on a GPU):
       python train_ct_encoder_aisd.py train --aisd D:\\AISD --isles24 D:\\Rabia_phd\\train --out D:\\Rabia_phd\\outputs

  --aisd is the folder where you unzipped image.zip, mask.zip and the dicom-*.tar.gz files.

OUTPUTS (in --out)
  ct_embeddings_aisd.csv        subject_id + ctaisd_emb_0..2047 for all ISLES'24 patients -> improve_v2.py stage 1g
  aisd_encoder_metrics.csv      lesion-slice AUC on held-out AISD patients, and on ISLES'24 (external check)
  resnet50_aisd_lesion.pt       the frozen encoder (also usable for a Pakistani hospital cohort)

NOTES
  - AISD mask labels: 1 remote, 2 clear acute, 3 blurred acute, 4 invisible acute, 5 infarct.
    Default lesion = {1,2,3,5}, as the AISD README suggests (change with --labels).
  - DICOM (true Hounsfield units) is used when present, so AISD and ISLES'24 get the same 3 CT windows.
    If only the PNG images exist, they are mapped back to HU assuming the brain window AISD used:
    centre 40, width 100 HU (-10..90 HU), worked out from the PNG grey-level steps and brain values (--png-window).
  - ISLES'24 slices are turned to the usual radiology view (front of the head at the top) so they look
    like AISD slices. Check orientation_check.png.
"""
import argparse
import re
import time
from collections import defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ---- copied from train_ct_encoder.py so this script runs on its own ----
IMG = 224
TRAIN_SLICES_PER_SUBJECT = 24     # slices used for fine-tuning (all lesion slices are kept, up to this many)
EMB_SLICES = 16                   # slices averaged into one patient embedding (same rule as ct_embedding.py)
MIN_LESION_VOXELS = 20            # a slice counts as "lesion" if the mask has at least this many voxels on it
WINDOWS = [(40, 80), (40, 40), (80, 200)]   # brain, stroke and subdural windows -> 3 input channels


def find_pair(root, sid):
    ncct = root / "raw_data" / sid / "ses-01" / f"{sid}_ses-01_ncct.nii.gz"
    if not ncct.exists():
        hits = sorted((root / "raw_data" / sid).glob("**/*ncct*.nii.gz"))
        ncct = hits[0] if hits else None
    mask_dir = root / "derivatives" / sid / "ses-02"
    hits = sorted(mask_dir.glob("*lesion*msk*.nii.gz")) if mask_dir.exists() else []
    return ncct, (hits[0] if hits else None)


def window3(slice_hu):
    chans = []
    for c, w in WINDOWS:
        lo, hi = c - w / 2, c + w / 2
        chans.append((np.clip(slice_hu, lo, hi) - lo) / (hi - lo))
    return np.stack(chans, 0)                       # (3, H, W) in 0..1


def resize_u8(arr3):
    """(3,H,W) float 0..1 -> (3,IMG,IMG) uint8, nearest-free bilinear via numpy (no torch)."""
    from PIL import Image
    out = [np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((IMG, IMG), Image.BILINEAR)) for a in arr3]
    return np.stack(out, 0)


def build_model(pretrained=True):
    import torch.nn as nn
    from torchvision import models
    try:
        w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        net = models.resnet50(weights=w)
    except AttributeError:                            # torchvision < 0.13
        net = models.resnet50(pretrained=pretrained)
    net.fc = nn.Linear(2048, 1)
    return net


MEAN = np.array([0.485, 0.456, 0.406], np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], np.float32)[:, None, None]


def to_tensor(u8_batch, device):
    import torch
    x = (u8_batch.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x).to(device)


def train_encoder(X, y, device, epochs, lr=1e-4, batch=32, seed=0, pretrained=True):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = build_model(pretrained).to(device)
    pos = max(float(y.sum()), 1.0); neg = max(float(len(y) - y.sum()), 1.0)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], device=device))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    for ep in range(epochs):
        net.train(); order = rng.permutation(len(y)); tot = 0.0
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            xb = X[idx].copy()
            flip = rng.rand(len(idx)) < 0.5                # left-right flip augmentation
            xb[flip] = xb[flip][..., ::-1]
            xt = to_tensor(np.ascontiguousarray(xb), device)
            yt = torch.from_numpy(y[idx]).to(device).unsqueeze(1)
            opt.zero_grad(); loss = lossf(net(xt), yt); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"    epoch {ep + 1}/{epochs}  loss {tot / len(y):.4f}", flush=True)
    return net


def predict_and_embed(net, imgs, device, batch=32):
    """Returns (slice logits, mean pooled 2048-d feature of all given slices)."""
    import torch
    net.eval()
    body = torch.nn.Sequential(*list(net.children())[:-1])   # everything except fc
    logits, feats = [], []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            xt = to_tensor(imgs[s:s + batch], device)
            f = body(xt).flatten(1)
            feats.append(f.cpu().numpy()); logits.append(net.fc(f).squeeze(1).cpu().numpy())
    return np.concatenate(logits), np.concatenate(feats).mean(0)

# official AISD test split (from the AISD README); held out from encoder training
AISD_TEST_IDS = set("""0073410 0072723 0226290 0537908 0538058 0091415 0538780 0073540 0226188 0226258 0226314 0091507
0226298 0538975 0226257 0226142 0072681 0091538 0538983 0537961 0091646 0072765 0226137 0091621 0091458 0021822
0538319 0226133 0091657 0537925 0073489 0538502 0091476 0226136 0538532 0073312 0539025 0226309 0226307 0091383
0021092 0537990 0226299 0073060 0538505 0073424 0091534 0226125 0072691 0538425 0226199 0226261""".split())
TRAIN_SLICES = 24          # per AISD patient: all lesion slices up to half of this, the rest without lesion
CASE_ID = re.compile(r"(?<!\d)(\d{7})(?!\d)")


def natural_key(p):
    nums = re.findall(r"\d+", p.stem)
    return int(nums[-1]) if nums else 0


def case_of(path):
    for part in reversed(path.parts):
        m = CASE_ID.search(part)
        if m:
            return m.group(1)
    return None


# ---------------------------------------------------------------- AISD layout
def scan_aisd(root):
    """Returns {case_id: {"mask": [png...], "png": [png...], "dicom": [file...]}}."""
    cases = defaultdict(lambda: {"mask": [], "png": [], "dicom": []})
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        low = str(p).lower()
        cid = case_of(p.relative_to(root))
        if cid is None:
            continue
        if p.suffix.lower() == ".png":
            cases[cid]["mask" if "mask" in low else "png"].append(p)
        elif p.suffix.lower() == ".dcm" or ("dicom" in low and p.suffix == ""):
            cases[cid]["dicom"].append(p)
    for c in cases.values():
        c["mask"].sort(key=natural_key); c["png"].sort(key=natural_key)
    return dict(cases)


def read_dicom_series(files):
    import pydicom
    ds = []
    for f in files:
        try:
            d = pydicom.dcmread(str(f), force=True)
            if hasattr(d, "pixel_array"):
                ds.append(d)
        except Exception:
            pass
    def zpos(d):
        ipp = getattr(d, "ImagePositionPatient", None)
        return float(ipp[2]) if ipp is not None else float(getattr(d, "InstanceNumber", 0))
    ds.sort(key=zpos)
    return [d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
            + float(getattr(d, "RescaleIntercept", 0)) for d in ds]


def read_png(p):
    from PIL import Image
    a = np.asarray(Image.open(p))
    return a[..., 0] if a.ndim == 3 else a


def aisd_case(c, labels, png_window, prefer_dicom=True):
    """Returns (list of HU slices, list of bool masks) or None if they cannot be paired."""
    if not c["mask"]:
        return None
    hu, mask_files = [], c["mask"]
    if prefer_dicom and c["dicom"]:
        hu = read_dicom_series(c["dicom"])
        if len(hu) != len(mask_files):
            hu = []                                      # cannot pair slices safely -> try PNG
    if not hu and c["png"]:
        # pair image and mask slices by file name (000.png <-> 000.png)
        imgs = {p.name: p for p in c["png"]}
        common = sorted(set(imgs) & {p.name for p in c["mask"]}, key=lambda n: natural_key(Path(n)))
        if not common:
            return None
        mpath = {p.name: p for p in c["mask"]}
        mask_files = [mpath[n] for n in common]
        lo = png_window[0] - png_window[1] / 2
        hu = [lo + read_png(imgs[n]).astype(np.float32) / 255.0 * png_window[1] for n in common]
    if not hu:
        return None
    masks = [read_png(p) for p in mask_files]
    out_m = []
    for m, h in zip(masks, hu):
        lab = np.isin(m, labels) if m.max() <= 5 else (m > 0)
        if lab.shape != h.shape:
            from PIL import Image
            lab = np.asarray(Image.fromarray(lab.astype(np.uint8) * 255).resize(h.shape[::-1], Image.NEAREST)) > 0
        out_m.append(lab)
    return hu, out_m


def aisd_slices(hu, masks, rng):
    z = len(hu)
    area = np.array([m.sum() for m in masks])
    les = [k for k in range(z) if area[k] >= MIN_LESION_VOXELS]
    lo, hi = int(0.15 * z), int(0.85 * z)
    non = [k for k in range(lo, hi) if area[k] == 0]
    n_les = min(len(les), TRAIN_SLICES // 2)
    pick = list(rng.choice(les, n_les, replace=False)) if n_les else []
    n_non = min(len(non), TRAIN_SLICES - n_les)
    pick_non = list(rng.choice(non, n_non, replace=False)) if n_non else []
    X = [resize_u8(window3(hu[k])) for k in pick + pick_non]
    y = [1.0] * len(pick) + [0.0] * len(pick_non)
    return X, y


# ---------------------------------------------------------------- ISLES'24 (radiology view)
ISLES_CLIP = None   # set from --png-window: AISD PNGs only hold -10..90 HU, so ISLES'24 is clipped the same way


def match_aisd_range(vol):
    """Clip ISLES'24 HU to the range the AISD PNGs can show; otherwise bone and anything above 90 HU look
    different in the 3-window input (white in ISLES'24, yellow in AISD) and the encoder sees a domain shift."""
    return np.clip(vol, *ISLES_CLIP) if ISLES_CLIP is not None else vol


def isles_view(vol2d):
    """NIfTI (RAS canonical) axial slice -> radiology view: front of head at top, patient right on image left."""
    return vol2d[::-1, ::-1].T


def isles_subject(root, sid):
    ncct, mask = find_pair(root, sid)
    if ncct is None:
        return None
    img = nib.as_closest_canonical(nib.load(str(ncct)))
    vol = match_aisd_range(np.asanyarray(img.dataobj, dtype=np.float32))
    msk = None
    if mask is not None:
        mimg = nib.as_closest_canonical(nib.load(str(mask)))
        m = np.asanyarray(mimg.dataobj) > 0
        msk = m if m.shape == vol.shape else None
    z = vol.shape[2]
    emb_idx = np.unique(np.linspace(int(0.25 * z), int(0.75 * z) - 1, EMB_SLICES).astype(int))
    emb = np.stack([resize_u8(window3(isles_view(vol[:, :, k]))) for k in emb_idx], 0)
    chk_X, chk_y = [], []
    if msk is not None:                                   # for the external lesion-slice check only
        area = msk.sum(axis=(0, 1)); rng = np.random.RandomState(0)
        les = [k for k in range(int(0.15 * z), int(0.85 * z)) if area[k] >= MIN_LESION_VOXELS]
        non = [k for k in range(int(0.15 * z), int(0.85 * z)) if area[k] == 0]
        for k in list(rng.choice(les, min(6, len(les)), replace=False)) if les else []:
            chk_X.append(resize_u8(window3(isles_view(vol[:, :, k])))); chk_y.append(1.0)
        for k in list(rng.choice(non, min(6, len(non)), replace=False)) if non else []:
            chk_X.append(resize_u8(window3(isles_view(vol[:, :, k])))); chk_y.append(0.0)
    return emb, np.array(chk_X, np.uint8).reshape(-1, 3, IMG, IMG), np.array(chk_y, np.float32)


def isles_subjects(root, max_subjects=None):
    subs = sorted(d.name for d in (root / "raw_data").iterdir() if d.is_dir() and d.name.startswith("sub-"))
    return subs[:max_subjects] if max_subjects else subs


# ---------------------------------------------------------------- commands
def check_aisd_folder(root):
    if not root.is_dir():
        raise SystemExit(f"\nFolder {root} does not exist. Download AISD (github.com/GriffinLiang/AISD), "
                         "unzip it, and pass that folder with --aisd.")
    files = [p for p in root.rglob("*") if p.is_file()]
    arch = [p.name for p in files if p.name.lower().endswith((".zip", ".tar", ".tar.gz", ".tgz", ".7z", ".rar"))]
    if arch and not any(p.suffix.lower() in (".png", ".dcm") for p in files):
        raise SystemExit(f"\nOnly archives found in {root}: {arch[:6]}\n  Unzip them first (7-Zip), then run again.")
    if not files:
        raise SystemExit(f"\nFolder {root} is empty.")


def set_clip(a):
    global ISLES_CLIP
    c, w = a.png_window
    ISLES_CLIP = (c - w / 2, c + w / 2)
    print(f"ISLES'24 NCCT clipped to {ISLES_CLIP[0]:g}..{ISLES_CLIP[1]:g} HU to match the AISD PNGs")


def cmd_inspect(a):
    set_clip(a)
    check_aisd_folder(a.aisd)
    cases = scan_aisd(a.aisd)
    if not cases:
        ex = [str(p.relative_to(a.aisd)) for p in list(a.aisd.rglob("*"))[:15]]
        print("  no AISD case folders (7-digit ids) found. First entries in the folder:")
        for e in ex: print("   ", e)
    print(f"AISD folder: {a.aisd}\n  case ids found: {len(cases)}")
    n = {k: sum(1 for c in cases.values() if c[k]) for k in ["mask", "png", "dicom"]}
    print(f"  with mask PNGs: {n['mask']} | with image PNGs: {n['png']} | with DICOM: {n['dicom']}")
    labels = [int(x) for x in a.labels.split(",")]
    ok, how, uniq, shown = 0, defaultdict(int), set(), False
    for cid, c in sorted(cases.items())[: a.max_cases or None]:
        for p in c["mask"][:40]:
            uniq |= set(np.unique(read_png(p)).tolist())
        r = aisd_case(c, labels, a.png_window)
        if r is None:
            continue
        ok += 1; how["dicom" if c["dicom"] and len(read_dicom_series(c["dicom"][:1])) else "png"] += 1
        if not shown and any(m.sum() > MIN_LESION_VOXELS for m in r[1]):
            k = int(np.argmax([m.sum() for m in r[1]])); aisd_img, aisd_m = r[0][k], r[1][k]; shown = True
            print(f"  example case {cid}: {len(r[0])} slices, slice {r[0][k].shape}, HU range "
                  f"{np.percentile(r[0][k], 1):.0f}..{np.percentile(r[0][k], 99):.0f}, lesion pixels {int(aisd_m.sum())}")
            ex = sorted(c['mask'])[0]; print(f"  example mask file: {ex}")
            if c["dicom"]: print(f"  example DICOM file: {c['dicom'][0]}")
            if c["png"]: print(f"  example image PNG: {c['png'][0]}")
    print(f"  official AISD test ids present: {len(AISD_TEST_IDS & set(cases))} of {len(AISD_TEST_IDS)}")
    if ok == 0:
        for cid, c in sorted(cases.items())[:3]:
            im = sorted(p.name for p in c["png"])[:3]; mk = sorted(p.name for p in c["mask"])[:3]
            print(f"  debug {cid}: {len(c['png'])} image PNGs {im} | {len(c['mask'])} mask PNGs {mk}")
            if c["png"] and c["mask"]:
                a, b = read_png(c["png"][0]), read_png(c["mask"][0])
                print(f"     image {a.shape} {a.dtype} | mask {b.shape} {b.dtype} max {b.max()}")
    print(f"  cases usable (images and masks paired): {ok} of {min(len(cases), a.max_cases or len(cases))} checked; source: {dict(how)}")
    print(f"  mask pixel values seen: {sorted(uniq)[:20]}")
    if not shown:
        print("  no usable case with a lesion found - send this output so the loader can be fixed"); return
    # orientation / window check picture
    from PIL import Image
    sid = isles_subjects(a.isles24)[0]
    ncct, _ = find_pair(a.isles24, sid)
    vol = match_aisd_range(np.asanyarray(nib.as_closest_canonical(nib.load(str(ncct))).dataobj, dtype=np.float32))
    isl = isles_view(vol[:, :, vol.shape[2] // 2])
    row = []
    for im in [aisd_img, isl]:
        w = (resize_u8(window3(im)).transpose(1, 2, 0))
        row.append(w)
    m = np.asarray(Image.fromarray(aisd_m.astype(np.uint8) * 255).resize((IMG, IMG), Image.NEAREST))
    over = row[0].copy(); over[m > 0, 0] = 255
    pic = np.concatenate([row[0], over, row[1]], 1)
    a.out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pic).save(a.out / "orientation_check.png")
    print(f"saved {a.out / 'orientation_check.png'}  (left: AISD slice, middle: its lesion in red, right: ISLES'24 {sid})")
    print("  both heads should face the same way (front at the top) and look alike in brightness")
    print("next (GPU must be free): python train_ct_encoder_aisd.py train --aisd", a.aisd,
          "--isles24", a.isles24, "--out", a.out)


def cmd_train(a):
    set_clip(a)
    check_aisd_folder(a.aisd)
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    t0 = time.time(); rng = np.random.RandomState(0)
    labels = [int(x) for x in a.labels.split(",")]
    cases = scan_aisd(a.aisd)
    ids = sorted(cases)[: a.max_cases or None]
    data = {}
    for i, cid in enumerate(ids, 1):
        r = aisd_case(cases[cid], labels, a.png_window)
        if r is not None:
            X, y = aisd_slices(*r, rng)
            if y:
                data[cid] = (np.stack(X, 0), np.array(y, np.float32))
        if i % 25 == 0:
            print(f"  AISD loaded {i}/{len(ids)}")
    ids = sorted(data)
    print(f"AISD: {len(ids)} patients usable, {sum(len(d[1]) for d in data.values())} slices, "
          f"{int(sum(d[1].sum() for d in data.values()))} with lesion ({time.time() - t0:.0f}s)")
    val = [c for c in ids if c in AISD_TEST_IDS]
    if len(val) >= 10:
        tr = [c for c in ids if c not in AISD_TEST_IDS]
        split_name = "official AISD test split"
    else:                                                 # test ids not found -> random 15% hold-out
        perm = rng.permutation(len(ids)); n_val = max(1, int(0.15 * len(ids)))
        val, tr = [ids[i] for i in perm[:n_val]], [ids[i] for i in perm[n_val:]]
        split_name = "random 15% hold-out"
    X = np.concatenate([data[c][0] for c in tr]); y = np.concatenate([data[c][1] for c in tr])
    print(f"training on {len(tr)} AISD patients, checking on {len(val)} held-out AISD patients ({split_name})")
    net = train_encoder(X, y, device, a.epochs, pretrained=not a.no_pretrained)
    torch.save(net.state_dict(), a.out / "resnet50_aisd_lesion.pt")

    def auc_of(Xs, ys):
        if not len(ys) or ys.min() == ys.max():
            return np.nan
        lg, _ = predict_and_embed(net, Xs, device)
        return float(roc_auc_score(ys, lg))
    m_aisd = auc_of(np.concatenate([data[c][0] for c in val]), np.concatenate([data[c][1] for c in val]))
    print(f"held-out AISD lesion-slice AUC = {m_aisd:.3f}  ({split_name})")
    del data, X, y

    rows, cx, cy = [], [], []
    subs = isles_subjects(a.isles24, a.max_subjects)
    for i, sid in enumerate(subs, 1):
        try:
            r = isles_subject(a.isles24, sid)
        except Exception as e:
            print("  failed", sid, type(e).__name__, e); continue
        if r is None:
            continue
        emb_imgs, chk_X, chk_y = r
        _, emb = predict_and_embed(net, emb_imgs, device)
        rows.append([sid] + emb.tolist())
        if len(chk_y):
            cx.append(chk_X); cy.append(chk_y)
        if i % 25 == 0:
            print(f"  ISLES'24 embedded {i}/{len(subs)}")
    m_isles = auc_of(np.concatenate(cx), np.concatenate(cy)) if cx else np.nan
    print(f"ISLES'24 lesion-slice AUC with the frozen AISD encoder (external) = {m_isles:.3f}")
    print("  (ISLES'24 masks are the follow-up infarct, often not yet visible on admission NCCT, so expect lower)")
    cols = ["subject_id"] + [f"ctaisd_emb_{i}" for i in range(2048)]
    pd.DataFrame(rows, columns=cols).to_csv(a.out / "ct_embeddings_aisd.csv", index=False)
    pd.DataFrame([dict(aisd_train_patients=len(tr), aisd_val_patients=len(val), aisd_val_split=split_name,
                       aisd_val_slice_auc=round(m_aisd, 3),
                       isles24_patients=len(rows), isles24_external_slice_auc=round(m_isles, 3))]
                 ).to_csv(a.out / "aisd_encoder_metrics.csv", index=False)
    print("saved ct_embeddings_aisd.csv and aisd_encoder_metrics.csv",
          f"| total {(time.time() - t0) / 60:.0f} min -> run improve_v2.py, stage 1g")


def main():
    import sys
    if len(sys.argv) == 1:   # VS Code "Run" button: run inspect with Rabia's folders
        sys.argv += ["inspect", "--aisd", r"D:\Rabia_phd\aisd", "--isles24", r"D:\Rabia_phd\train",
                     "--out", r"D:\Rabia_phd\outputs"]
        print("no arguments given -> running:", " ".join(sys.argv[1:]))
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ["inspect", "train"]:
        p = sp.add_parser(name)
        p.add_argument("--aisd", type=Path, required=True)
        p.add_argument("--isles24", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--labels", default="1,2,3,5", help="AISD mask labels counted as lesion")
        p.add_argument("--png-window", type=float, nargs=2, default=[40, 100], metavar=("CENTRE", "WIDTH"))
        p.add_argument("--max-cases", type=int, default=None)
        p.add_argument("--max-subjects", type=int, default=None)
        p.add_argument("--epochs", type=int, default=6)
        p.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cmd_inspect(a) if a.cmd == "inspect" else cmd_train(a)


if __name__ == "__main__":
    main()
