import os, sys, cv2, random
import numpy as np
import pandas as pd
from glob import glob
from dataclasses import dataclass
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp


# =========================
# 1) AYARLAR
# =========================
@dataclass
class CFG:
    # ---- Klasörler ----
    TRAIN_IMG_DIR  : str = r"C:\Users\gozde\Desktop\data_train"
    TRAIN_MASK_DIR : str = r"C:\Users\gozde\Desktop\data_mask_train"
    TEST_IMG_DIR   : str = r"C:\Users\gozde\Desktop\data_test"
    TEST_MASK_DIR  : str = r"C:\Users\gozde\Desktop\data_mask_test"
    OUT_DIR        : str = r"C:\Users\gozde\Desktop\PillingModel_Out"

    # ---- Eğitim ----
    IMG_SIZE   : int   = 512          # CPU'da yavaşsa 384 yap
    BATCH_SIZE : int   = 4            # CPU'da 1–2 yap
    EPOCHS     : int   = 40
    LR         : float = 3e-4
    WD         : float = 1e-4
    NUM_WORKERS: int   = 0            # Windows için güvenli

    # ---- Model ----
    ENCODER         : str = "mobilenet_v2"   # alternatif: "resnet18"
    ENCODER_WEIGHTS : str = "imagenet"

    # ---- Post-process (temel) ----
    THRESH     : float = 0.50
    CLOSE_K    : int   = 5
    OPEN_K     : int   = 3
    MIN_AREA   : int   = 300
    ROI_SHRINK : int   = 12           # 0 => kapalı

    # ---- İnferans güçlendirme ----
    USE_TTA      : bool  = True
    SCALES       : tuple = (0.75, 1.0, 1.25)   # çok-ölçek TTA
    TH_HI        : float = 0.55                # histerezis yüksek eşik
    TH_LO        : float = 0.40                # histerezis düşük eşik
    COVERAGE_MIN : float = 0.003               # ROI'nin %0.3'ü
    RESCUE_THR   : float = 0.35                # kurtarma eşiği

    SEED         : int   = 42

CFG = CFG()


# =========================
# 2) Yardımcılar
# =========================
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def ensure_dir(p): os.makedirs(p, exist_ok=True)

IMG_EXTS = {".png",".jpg",".jpeg",".bmp",".tif",".tiff"}

def build_pairs(img_dir: str, mask_dir: str) -> List[Tuple[str,str]]:
    """Aynı taban ada sahip img-mask ikililerini döndür."""
    mask_map: Dict[str,str] = {}
    for mp in glob(os.path.join(mask_dir, "*")):
        base = os.path.splitext(os.path.basename(mp))[0].lower()
        mask_map[base] = mp
    pairs = []
    for ip in glob(os.path.join(img_dir, "*")):
        ext = os.path.splitext(ip)[1].lower()
        if ext not in IMG_EXTS: continue
        base = os.path.splitext(os.path.basename(ip))[0].lower()
        if base in mask_map: pairs.append((ip, mask_map[base]))
    if not pairs:
        raise RuntimeError(f"Eşleşen img/mask bulunamadı: {img_dir}  vs  {mask_dir}")
    return sorted(pairs)

def make_circular_roi(shape_hw, shrink: int = 12):
    h, w = shape_hw
    cx, cy = w//2, h//2
    r = max(1, min(h,w)//2 - 3)
    roi = np.zeros((h,w), np.uint8)
    cv2.circle(roi, (cx,cy), r, 255, -1)
    if shrink>0:
        k = max(1, shrink)
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*k+1, 2*k+1))
        roi = cv2.erode(roi, se, 1)
    return roi

def postprocess(prob: np.ndarray, thr=0.5, close_k=5, open_k=3, min_area=300, roi=None):
    m = (prob >= thr).astype(np.uint8)*255
    if close_k>0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(close_k,close_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, 1)
    # delik doldurma
    h,w = m.shape
    flood = m.copy(); ffmask = np.zeros((h+2,w+2), np.uint8)
    cv2.floodFill(flood, ffmask, (0,0), 255)
    m = m | (~flood & 0xFF)
    if open_k>0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(open_k,open_k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, 1)
    if min_area>0:
        num, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        keep = np.zeros_like(m)
        for lb in range(1,num):
            if st[lb, cv2.CC_STAT_AREA] >= min_area:
                keep[lab==lb] = 255
        m = keep
    if roi is not None:
        m = cv2.bitwise_and(m, m, mask=roi)
    return m


# =========================
# 3) Dataset
# =========================
class PillingSet(Dataset):
    def __init__(self, pairs: List[Tuple[str,str]], img_size: int, aug: bool):
        self.pairs = pairs
        self.img_size = img_size
        self.aug = aug
        self.t_tr = A.Compose([
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_REFLECT_101),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.2),
            A.RandomBrightnessContrast(p=0.35),
            A.GaussianBlur(blur_limit=(3,5), p=0.2),
            A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ToTensorV2(),
        ])
        self.t_va = A.Compose([
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_REFLECT_101),
            A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ToTensorV2(),
        ])

    def __len__(self): return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = cv2.imread(ip, cv2.IMREAD_COLOR); img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        msk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if msk is None: raise FileNotFoundError(mp)
        msk = (msk>0).astype(np.uint8)*255

        t = self.t_tr if self.aug else self.t_va
        out = t(image=img, mask=msk)
        x = out["image"]                    # (3,H,W)
        y = out["mask"][None].float()/255.0 # (1,H,W)

        if CFG.ROI_SHRINK>0:
            h,w = y.shape[-2:]
            roi = make_circular_roi((h,w), CFG.ROI_SHRINK)
            roi_t = torch.from_numpy((roi/255.0).astype(np.float32))[None]  # [1,H,W]
            y = y * roi_t
        return x, y


# =========================
# 4) Kayıp + metrikler
# =========================
class DiceLoss(nn.Module):
    def __init__(self, eps=1e-6): super().__init__(); self.eps=eps
    def forward(self, logits, targets):
        p = torch.sigmoid(logits)
        inter = (p*targets).sum(dim=(0,2,3))
        den   = p.sum(dim=(0,2,3)) + targets.sum(dim=(0,2,3))
        dice  = (2*inter + self.eps)/(den + self.eps)
        return 1 - dice.mean()

def bce_dice(logits, targets, a=0.5, b=0.5):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    dl  = DiceLoss()(logits, targets)
    return a*bce + b*dl

@torch.no_grad()
def metrics_from_logits(logits, targets, thr=0.5):
    p = torch.sigmoid(logits)
    pred = (p>=thr).float()
    tp = (pred*targets).sum().item()
    fp = (pred*(1-targets)).sum().item()
    fn = ((1-pred)*targets).sum().item()
    dice = (2*tp)/(2*tp+fp+fn+1e-6)
    iou  = tp/(tp+fp+fn+1e-6)
    return dice, iou


# =========================
# 5) Eğitim / Valid döngüleri
# =========================
def train_one_epoch(model, loader, opt, scaler, device):
    model.train(); tl, td, ti = 0.0, 0.0, 0.0
    for x,y in tqdm(loader, desc="train", leave=False):
        x,y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        # --- eski API (torch.cuda.amp) ---
        with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
            logits = model(x)
            loss   = bce_dice(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update()
        d,i = metrics_from_logits(logits.detach(), y, CFG.THRESH)
        tl += loss.item(); td += d; ti += i
    n=len(loader); return tl/n, td/n, ti/n

@torch.no_grad()
def valid_one_epoch(model, loader, device):
    model.eval(); tl, td, ti = 0.0, 0.0, 0.0
    for x,y in tqdm(loader, desc="valid", leave=False):
        x,y = x.to(device), y.to(device)
        logits = model(x)
        loss   = bce_dice(logits, y)
        d,i = metrics_from_logits(logits, y, CFG.THRESH)
        tl += loss.item(); td += d; ti += i
    n=len(loader); return tl/n, td/n, ti/n


# =========================
# 6) İnferans güçlendirme: TTA & Histerezis
# =========================
def predict_prob_tta(model, rgb, img_size, device):
    """Flip + çok-ölçek TTA ortalamasıyla olasılık haritası döndürür."""
    h0, w0 = rgb.shape[:2]
    probs = []
    scales = CFG.SCALES if CFG.USE_TTA else (1.0,)
    for s in scales:
        nw, nh = int(w0*s), int(h0*s)
        img_s = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR)
        t = A.Compose([
            A.LongestMaxSize(max_size=img_size),
            A.PadIfNeeded(img_size, img_size, border_mode=cv2.BORDER_REFLECT_101),
            A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
            ToTensorV2(),
        ])
        x = t(image=img_s)["image"][None].to(device)

        # normal
        logit = model(x); p = torch.sigmoid(logit)[0,0].detach().cpu().numpy().astype(np.float32)
        p = cv2.resize(p, (w0, h0), interpolation=cv2.INTER_LINEAR)  # <-- FIX: tümünü ortak boyuta getir
        probs.append(p)

        # yatay flip
        if CFG.USE_TTA:
            x_f = torch.flip(x, dims=[3])
            logit_f = model(x_f)
            p_f = torch.sigmoid(logit_f)[0,0].detach().cpu().numpy().astype(np.float32)
            p_f = np.fliplr(p_f)
            p_f = cv2.resize(p_f, (w0, h0), interpolation=cv2.INTER_LINEAR)  # <-- FIX
            probs.append(p_f)

    prob = np.mean(probs, axis=0).astype(np.float32)  # tüm elemanlar (h0,w0)
    return prob

def hysteresis_mask(prob, th_hi, th_lo):
    """Yüksek eşikten tohumla, düşük eşiğe kadar genişlet."""
    seed = (prob >= th_hi).astype(np.uint8)*255
    weak = (prob >= th_lo).astype(np.uint8)*255
    if seed.max()==0:
        return weak
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    grow = seed.copy()
    for _ in range(3):                 # 3 küçük adım büyütme
        grow = cv2.dilate(grow, k3, 1)
        grow = cv2.bitwise_and(grow, weak)
    return grow

def cmd_train():
    set_seed(CFG.SEED)
    ensure_dir(CFG.OUT_DIR)

    tr_pairs = build_pairs(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR)
    va_pairs = build_pairs(CFG.TEST_IMG_DIR,  CFG.TEST_MASK_DIR)

    ds_tr = PillingSet(tr_pairs, CFG.IMG_SIZE, aug=True)
    ds_va = PillingSet(va_pairs, CFG.IMG_SIZE, aug=False)

    dl_tr = DataLoader(ds_tr, batch_size=CFG.BATCH_SIZE, shuffle=True,
                       num_workers=CFG.NUM_WORKERS, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=CFG.BATCH_SIZE, shuffle=False,
                       num_workers=CFG.NUM_WORKERS, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name=CFG.ENCODER, encoder_weights=CFG.ENCODER_WEIGHTS,
                     in_channels=3, classes=1, activation=None).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CFG.EPOCHS)
    # --- eski API (torch.cuda.amp) ---
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_dice, patience, wait = -1.0, 7, 0
    rows = []

    for ep in range(1, CFG.EPOCHS+1):
        tr_l, tr_d, tr_i = train_one_epoch(model, dl_tr, opt, scaler, device)
        va_l, va_d, va_i = valid_one_epoch(model, dl_va, device)
        sch.step()
        rows.append(dict(epoch=ep, tr_loss=tr_l, tr_dice=tr_d, tr_iou=tr_i,
                         va_loss=va_l, va_dice=va_d, va_iou=va_i,
                         lr=float(opt.param_groups[0]['lr'])))
        print(f"E{ep:03d} | TR loss {tr_l:.3f} dice {tr_d:.3f} | VA loss {va_l:.3f} dice {va_d:.3f}")

        if va_d > best_dice:
            best_dice, wait = va_d, 0
            torch.save(model.state_dict(), os.path.join(CFG.OUT_DIR, "best.ckpt"))
        else:
            wait += 1
            if wait >= patience:
                print("Early stopping."); break

    pd.DataFrame(rows).to_csv(os.path.join(CFG.OUT_DIR, "train_log.csv"), index=False)
    print(f"Best VA Dice: {best_dice:.4f}")
    print(f"Model kaydedildi: {os.path.join(CFG.OUT_DIR, 'best.ckpt')}")


@torch.no_grad()
def cmd_infer():
    ensure_dir(CFG.OUT_DIR)
    pred_dir = os.path.join(CFG.OUT_DIR, "preds"); ensure_dir(pred_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(encoder_name=CFG.ENCODER, encoder_weights=None,
                     in_channels=3, classes=1, activation=None).to(device)
    ckpt = os.path.join(CFG.OUT_DIR, "best.ckpt")
    if not os.path.exists(ckpt):
        raise FileNotFoundError("best.ckpt bulunamadı. Önce 'python modelbir_.py train' çalıştır.")
    # --- FIX: güvenli yükleme uyarısını sustur ---
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    va_pairs = build_pairs(CFG.TEST_IMG_DIR, CFG.TEST_MASK_DIR)

    rows = []
    for ip, mp in tqdm(va_pairs, desc="infer"):
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h0,w0 = rgb.shape[:2]

        # ---- TTA + çok-ölçek olasılık haritası
        prob = predict_prob_tta(model, rgb, CFG.IMG_SIZE, device)

        # ---- Histerezis → postprocess
        roi = make_circular_roi((h0,w0), CFG.ROI_SHRINK) if CFG.ROI_SHRINK>0 else None
        base = hysteresis_mask(prob, CFG.TH_HI, CFG.TH_LO)      # 0/255
        prob_hyst = (base>0).astype(np.float32)                 # 0/1
        mask = postprocess(prob_hyst, 0.5, CFG.CLOSE_K, CFG.OPEN_K, CFG.MIN_AREA, roi)

        # ---- Kurtarma: kapsama çok azsa daha düşük eşikle bir kez daha dene
        cov = (mask>0).sum() / (roi>0).sum() if roi is not None else (mask>0).mean()
        if cov < CFG.COVERAGE_MIN:
            mask = postprocess(prob, CFG.RESCUE_THR, CFG.CLOSE_K, CFG.OPEN_K, CFG.MIN_AREA, roi)

        # ---- Kaydet
        base_name = os.path.splitext(os.path.basename(ip))[0]
        mpath = os.path.join(pred_dir, f"{base_name}_pred_mask.png")
        opath = os.path.join(pred_dir, f"{base_name}_pred_overlay.png")
        cv2.imwrite(mpath, mask)
        red = np.zeros_like(img); red[...,2]=255
        blend = cv2.addWeighted(img, 0.65, red, 0.35, 0)
        overlay = np.where(mask[...,None]>0, blend, img)
        cv2.imwrite(opath, overlay)

        # ---- Metrikler
        gt = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        gt = (gt>0).astype(np.uint8); pr = (mask>0).astype(np.uint8)
        tp = int(((pr==1)&(gt==1)).sum()); fp = int(((pr==1)&(gt==0)).sum()); fn = int(((pr==0)&(gt==1)).sum())
        precision = tp/(tp+fp+1e-6); recall = tp/(tp+fn+1e-6)
        f1 = 2*precision*recall/(precision+recall+1e-6)
        dice = (2*tp)/(2*tp+fp+fn+1e-6); iou = tp/(tp+fp+fn+1e-6)
        rows.append(dict(file=base_name, tp=tp, fp=fp, fn=fn,
                         precision=precision, recall=recall, f1=f1, dice=dice, iou=iou))

    df = pd.DataFrame(rows)
    out_csv = os.path.join(CFG.OUT_DIR, "test_metrics.csv")
    df.to_csv(out_csv, index=False)
    print(df.describe().to_string(index=False))
    print(f"Kaydedildi: {pred_dir}")
    print(f"Metrikler: {out_csv}")


# =========================
# 8) CLI
# =========================
if __name__ == "__main__":
    ensure_dir(CFG.OUT_DIR)
    if len(sys.argv) < 2:
        print("Kullanım: python modelbir_.py train | infer")
        sys.exit(0)
    cmd = sys.argv[1].lower()
    if cmd == "train":
        cmd_train()
    elif cmd in ("infer", "test"):   
        cmd_infer()
    else:
        print("Bilinmeyen komut")




modelbir_finetune.py
--------------------------------------------------------------
Mevcut modelin (best.ckpt) encoder'ını dondurur,
sadece decoder katmanlarını kısa süreli (fine-tune) eğitir.
Çıktılar masaüstüne "_finetune" uzantılı olarak kaydedilir.
--------------------------------------------------------------

import os, torch, pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
import segmentation_models_pytorch as smp
from modelbir_ import (
    CFG, set_seed, ensure_dir, build_pairs, PillingSet,
    train_one_epoch, valid_one_epoch
)

def cmd_finetune():
    set_seed(CFG.SEED)

    Masaüstü yolu
    desktop_dir = os.path.join(os.path.expanduser("~"), "Desktop")
    out_dir = os.path.join(desktop_dir, "PillingModel_Finetune")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Tüm çıktılar burada oluşturulacak: {out_dir}")

    Veri çiftleri
    tr_pairs = build_pairs(CFG.TRAIN_IMG_DIR, CFG.TRAIN_MASK_DIR)
    va_pairs = build_pairs(CFG.TEST_IMG_DIR, CFG.TEST_MASK_DIR)
    ds_tr = PillingSet(tr_pairs, CFG.IMG_SIZE, aug=True)
    ds_va = PillingSet(va_pairs, CFG.IMG_SIZE, aug=False)
    dl_tr = DataLoader(ds_tr, batch_size=CFG.BATCH_SIZE, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=CFG.BATCH_SIZE, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(
        encoder_name=CFG.ENCODER,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    ).to(device)

    ckpt_path = os.path.join(CFG.OUT_DIR, "best.ckpt")
    if os.path.exists(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state)
        print("Mevcut best.ckpt yüklendi, fine-tune başlıyor.")
    else:
        print("best.ckpt bulunamadı, model sıfırdan eğitilecek.")

    Encoder katmanlarını dondur
    for param in model.encoder.parameters():
        param.requires_grad = False
    print("Encoder donduruldu (freeze mode aktif).")

    Fine-tune ayarları
    LR = 1e-4
    EPOCHS = 4
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())

    best_dice = -1.0
    logs = []

    for ep in range(1, EPOCHS + 1):
        tr_l, tr_d, tr_i = train_one_epoch(model, dl_tr, opt, scaler, device)
        va_l, va_d, va_i = valid_one_epoch(model, dl_va, device)
        logs.append(dict(epoch=ep, tr_dice=tr_d, va_dice=va_d))
        print(f"[FineTune E{ep}] TR dice={tr_d:.3f} | VA dice={va_d:.3f}")

        if va_d > best_dice:
            best_dice = va_d
            torch.save(model.state_dict(), os.path.join(out_dir, "best_finetune.ckpt"))
            print("💾 Yeni en iyi fine-tune modeli masaüstüne kaydedildi.")

    pd.DataFrame(logs).to_csv(os.path.join(out_dir, "finetune_log.csv"), index=False)
    print(f"Fine-tune tamamlandı. En iyi Dice: {best_dice:.4f}")
    print(f"Model: {os.path.join(out_dir, 'best_finetune.ckpt')}")

if __name__ == "__main__":
    cmd_finetune()
