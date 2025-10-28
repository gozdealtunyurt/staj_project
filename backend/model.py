import os
import cv2
import numpy as np
import torch
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2


def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}")

    model = smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None
    ).to(device)

    ckpt = "best.ckpt"
    if os.path.exists(ckpt):
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state)
        print("Model yüklendi")
    else:
        print("Uyarı: best.ckpt bulunamadı")

    model.eval()
    return model


def preprocess(img, size=512):
    transform = A.Compose([
        A.LongestMaxSize(max_size=size),
        A.PadIfNeeded(size, size),
        A.Normalize(),
        ToTensorV2(),
    ])
    out = transform(image=img)
    return out["image"].unsqueeze(0)


def predict(model, image_path, result_folder, size=512):
    print(f"Predict başladı: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Resim okunamadı ")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    x = preprocess(rgb, size).to(next(model.parameters()).device)

    with torch.no_grad():
        prob = torch.sigmoid(model(x))[0, 0].cpu().numpy()

    prob = cv2.resize(prob, (w, h))
    mask = (prob > 0.5).astype(np.uint8) * 255

    # Kaydetme
    base = os.path.splitext(os.path.basename(image_path))[0]
    mask_path = os.path.join(result_folder, f"{base}_mask.png")
    overlay_path = os.path.join(result_folder, f"{base}_overlay.png")

    cv2.imwrite(mask_path, mask)

    red = np.zeros_like(img)
    red[:, :, 2] = 255
    blend = cv2.addWeighted(img, 0.7, red, 0.3, 0)
    overlay = np.where(mask[..., None] > 0, blend, img)
    cv2.imwrite(overlay_path, overlay)

    print("Predict tamamlandı")
    return mask_path, overlay_path















#---------------------------------------------------------------------------------------


# # GÜN 1

# import torch
# import segmentation_models_pytorch as smp
# import os

# def load_model():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Cihaz: {device}")

#     model = smp.Unet(
#         encoder_name="mobilenet_v2",
#         encoder_weights=None,
#         in_channels=3,
#         classes=1,
#         activation=None
#     ).to(device)

#     ckpt = "best.ckpt"
#     if os.path.exists(ckpt):
#         state = torch.load(ckpt, map_location=device)
#         model.load_state_dict(state)
#         print("Model yüklendi")
#     else:
#         print("Uyarı: best.ckpt bulunamadı")

#     model.eval()
#     return model
