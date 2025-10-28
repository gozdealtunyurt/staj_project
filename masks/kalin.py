import os, cv2, numpy as np


IN_DIR     = r"C:\Users\gozde\Desktop\kalin"       # giriş klasörü
OUT_ROOT   = r"C:\Users\gozde\Desktop\data_kalin"  # ana çıkış klasörü
OUT_MASK   = os.path.join(OUT_ROOT, "maskeler")    # maskeler buraya
OUT_OVER   = os.path.join(OUT_ROOT, "overlaylar")  # overlaylar buraya
os.makedirs(OUT_MASK, exist_ok=True)
os.makedirs(OUT_OVER, exist_ok=True)
PROFILES = {
    "V1": dict(
        EDGE_MARGIN=8, CLAHE_SPACE="LAB", CLAHE_CLIP=4.0, CLAHE_TILE=8,
        GAUSS_K=37, DARK_Q=15, OPEN_K=0, CLOSE_K=17, DILATE_K=7,
        MIN_AREA=1200
    ),
    "K1": dict(
        EDGE_MARGIN=10, CLAHE_SPACE="LAB", CLAHE_CLIP=4.0, CLAHE_TILE=8,
        GAUSS_K=41, DARK_Q=20, OPEN_K=0, CLOSE_K=17, DILATE_K=7,
        MIN_AREA=1500
    )
}
PROFILE    = "V1"   
ROI_SHRINK = 12
RED        = (0,0,255)

def odd(x): x=int(x); return x if x%2==1 else x+1

def circular_roi(gray, shrink=12):
    _, m = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)), 2)
    if shrink>0:
        m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(shrink,shrink)), 1)
    return m

def apply_clahe_space(bgr, space="LAB", clip=4.0, tile=8):
    clahe = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(tile), int(tile)))
    s = space.upper()
    if s=="LAB":
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB); L,A,B = cv2.split(lab)
        Lc = clahe.apply(L); return cv2.cvtColor(cv2.merge([Lc,A,B]), cv2.COLOR_LAB2BGR), Lc
    if s=="LUV":
        luv = cv2.cvtColor(bgr, cv2.COLOR_BGR2LUV); L,U,V = cv2.split(luv)
        Lc = clahe.apply(L); return cv2.cvtColor(cv2.merge([Lc,U,V]), cv2.COLOR_LUV2BGR), Lc
    if s=="HSV":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV); H,S,V = cv2.split(hsv)
        Vc = clahe.apply(V); return cv2.cvtColor(cv2.merge([H,S,Vc]), cv2.COLOR_HSV2BGR), Vc
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    chan = clahe.apply(gray); return cv2.cvtColor(chan, cv2.COLOR_GRAY2BGR), chan

def dark_percentile_mask(gray, roi, q):
    vals = gray[roi>0].astype(np.float32)
    thr  = int(np.percentile(vals, q)) if vals.size else 0
    m = (gray <= thr).astype(np.uint8)*255
    return cv2.bitwise_and(m, m, mask=roi), thr

def morph_cleanup(mask, open_k=0, close_k=0, dilate_k=0):
    if open_k>0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(open_k),odd(open_k))), 1)
    if close_k>0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(close_k),odd(close_k))), 2)
    if dilate_k>0:
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(odd(dilate_k),odd(dilate_k))), 1)
    return mask

def filter_by_area(mask, min_area):
    num, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for lb in range(1,num):
        if st[lb, cv2.CC_STAT_AREA] >= int(min_area):
            keep[lab==lb] = 255
    return keep

def draw(mask, on, color, thick=2):
    cnts,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(on, cnts, -1, color, thick)
    return len(cnts)

def process_one(img_path):
    name = os.path.splitext(os.path.basename(img_path))[0]
    par  = PROFILES[PROFILE]

    bgr  = cv2.imread(img_path)
    if bgr is None:
        print("okunamadı:", img_path); return

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    roi       = circular_roi(gray, ROI_SHRINK)
    roi_inner = cv2.erode(roi, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,(par["EDGE_MARGIN"],par["EDGE_MARGIN"])), 1)

    bgr_roi = cv2.bitwise_and(bgr, bgr, mask=roi)
    clahe_bgr, clahe_chan = apply_clahe_space(bgr_roi, par["CLAHE_SPACE"], par["CLAHE_CLIP"], par["CLAHE_TILE"])
    gauss = cv2.GaussianBlur(clahe_chan, (odd(par["GAUSS_K"]), odd(par["GAUSS_K"])), 0)

    raw, thr = dark_percentile_mask(gauss, roi, par["DARK_Q"])
    raw2 = morph_cleanup(raw, par["OPEN_K"], par["CLOSE_K"], par["DILATE_K"])
    base = cv2.bitwise_and(raw2, raw2, mask=roi_inner)

    area_kept  = filter_by_area(base, par["MIN_AREA"])

    # Maskeyi kaydet
    mask_path = os.path.join(OUT_MASK, f"{name}_mask.png")
    cv2.imwrite(mask_path, area_kept)

    # Overlay üret
    overlay = clahe_bgr.copy()
    draw(area_kept, overlay, RED, 2)
    over_path = os.path.join(OUT_OVER, f"{name}_overlay.png")
    cv2.imwrite(over_path, overlay)

    print("kaydedildi:", name)

# ---------- Klasördeki tüm görseller ----------
exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
for fname in sorted(os.listdir(IN_DIR)):
    if os.path.splitext(fname.lower())[1] in exts:
        process_one(os.path.join(IN_DIR, fname))

print("Bitti. Çıktılar ->", OUT_MASK, "ve", OUT_OVER)
