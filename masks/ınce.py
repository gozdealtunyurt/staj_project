import os, cv2, numpy as np

# ====== GİRİŞ/ÇIKIŞ ======
IN_DIR     = r"C:\Users\gozde\Desktop\ince"         # giriş klasörü
OUT_ROOT   = r"C:\Users\gozde\Desktop\data_ince_new"         # ana çıkış klasörü
OUT_MASK   = os.path.join(OUT_ROOT, "maskeler")        # maskeler buraya
OUT_OVER   = os.path.join(OUT_ROOT, "overlaylar")      # overlaylar buraya
os.makedirs(OUT_MASK, exist_ok=True)
os.makedirs(OUT_OVER, exist_ok=True)

# ====== PARAMETRELER ======
GAUSS_K     = 25   # 21/25/31 i denedim
MARGIN_FRAC = 0.04 # kenardan %4 içeri aldım
GRID        = 3    # lokal %Q için 3x3
Q           = 0.04 # en koyu üst %Q (Black-Hat üzerinden)
BH_K        = 31   # Black-Hat kernel (25–41 arası alındı)
RING_THICK  = 6    # maskenin etrafındaki beyaz çember kalınlığı (px)


def process_one(path):
    img  = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        print("okunamadı:", path); return
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cx, cy, r = w//2, h//2, min(h,w)//2 - 4

    # dış disk + kenarı biraz kestik   
    disk = np.zeros_like(gray, np.uint8)
    cv2.circle(disk, (cx,cy), r, 255, -1)
    disk = cv2.erode(disk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)), 1)

    # inner disk (kenar vinyetini tamamen dışla)
    if MARGIN_FRAC > 0:
        m = max(1, int(r*MARGIN_FRAC))
        se_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*m+1, 2*m+1))
        inner = cv2.erode(disk, se_inner, 1)
    else:
        inner = disk.copy()

    roi  = cv2.bitwise_and(gray, gray, mask=disk)

    # --- Gauss ---
    k = GAUSS_K | 1
    blur = cv2.GaussianBlur(roi, (k, k), 0)

    # --- Adaptive (koyu -> beyaz) ---
    mask_adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 121, 8
    )

    # --- Black-Hat (koyu topakları öne çıkar) ---
    bh_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (BH_K, BH_K))
    bh = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, bh_kernel)

    # --- Lokal %Q kapısı (GRID x GRID) — Black-Hat üzerinden ---
    gate = np.zeros_like(blur, np.uint8)
    ys, xs = np.where(inner > 0)
    y0, y1 = ys.min(), ys.max()+1
    x0, x1 = xs.min(), xs.max()+1
    tile_h = max(1, (y1 - y0) // GRID)
    tile_w = max(1, (x1 - x0) // GRID)

    for gy in range(GRID):
        for gx in range(GRID):
            ya = y0 + gy*tile_h; yb = y0 + (gy+1)*tile_h if gy < GRID-1 else y1
            xa = x0 + gx*tile_w; xb = x0 + (gx+1)*tile_w if gx < GRID-1 else x1

            rect = np.zeros_like(inner, np.uint8); rect[ya:yb, xa:xb] = 255
            tile_mask = cv2.bitwise_and(inner, rect)
            vals = bh[tile_mask > 0]
            if vals.size == 0: 
                continue
            thr = np.quantile(vals, 1.0 - Q)    # üst %Q
            gate_tile = ((bh >= thr).astype(np.uint8) * 255)
            gate = cv2.bitwise_or(gate, cv2.bitwise_and(gate_tile, tile_mask))

    # --- Birleşim ---
    mask = cv2.bitwise_and(mask_adapt, gate)
    mask = cv2.bitwise_and(mask, mask, mask=inner)

    # # --- Maskeye beyaz çember ekle (dış disk sınırı) ---
    # ring = cv2.morphologyEx(disk, cv2.MORPH_GRADIENT,
    #                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    # if RING_THICK > 1:
    #     ring = cv2.dilate(ring, cv2.getStructuringElement(
    #         cv2.MORPH_ELLIPSE, (2*RING_THICK+1, 2*RING_THICK+1)), 1)
    # mask_with_ring = mask.copy()
    # mask_with_ring[ring > 0] = 255

    # --- Kaydet ---
    name = os.path.splitext(os.path.basename(path))[0]
    mask_path = os.path.join(OUT_MASK, f"{name}_mask.png")
    over_path = os.path.join(OUT_OVER, f"{name}_overlay.png")
    cv2.imwrite(mask_path, mask)

    alpha = 0.35
    red   = np.zeros_like(img); red[...,2] = 255
    blend = cv2.addWeighted(img, 1 - alpha, red, alpha, 0)
    overlay = np.where(mask[..., None] > 0, blend, img)  # çemberi overlay'e eklemiyoruz
    cv2.imwrite(over_path, overlay)

    print("kaydedildi:", os.path.basename(path))

# ====== KLASÖRDEKİ TÜM GÖRSELLER ======
exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
for fname in sorted(os.listdir(IN_DIR)):
    if os.path.splitext(fname.lower())[1] in exts:
        process_one(os.path.join(IN_DIR, fname))

print("Bitti. Çıktılar ->", OUT_MASK, "ve", OUT_OVER)
