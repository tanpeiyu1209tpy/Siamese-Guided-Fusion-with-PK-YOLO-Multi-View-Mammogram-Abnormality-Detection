# ==========================================================
# pipeline_eval.py
# 1) Siamese inference -> siamese_full_results.csv
# 2) Siamese+YOLO evaluation -> P/R/mAP
# ==========================================================
import os
import cv2
import re
import math
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import transforms
from collections import defaultdict

from nets.siamese import Siamese
from utils.metrics import ap_per_class, box_iou

# -----------------------------
# Class names (for printing)
# -----------------------------
names = {
    0: "Mass",
    1: "Suspicious_Calcification"
}

# -----------------------------
# Transform
# -----------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ==================================================
# Utils
# ==================================================
def parse_patch_filename(name):
    """
    Example:
    012e0595adba5173b6e60a97f9e84b6e_L_MLO_3.png
    return: (image_id, side, view, idx)
    """
    name = name.replace(".png", "").replace(".jpg", "")
    parts = name.split("_")
    if len(parts) < 4:
        return None
    image_id = parts[0]
    side     = parts[1]        # L / R
    view     = parts[2]        # CC / MLO
    idx      = int(parts[3])   # crop index
    return image_id, side, view, idx


def parse_patch_name_to_image_id(name):
    """
    012e..._L_CC_3.jpg -> 012e..._L_CC
    Used to map patch -> GT image key
    """
    name = name.replace(".jpg", "").replace(".png", "")
    m = re.match(r"(.*)_([LR])_(CC|MLO)_\d+", name)
    if not m:
        return None
    return f"{m.group(1)}_{m.group(2)}_{m.group(3)}"


def xywh2xyxy(x):
    xc, yc, w, h = x
    return [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]


# ==================================================
# 1) Siamese inference -> CSV
# ==================================================
def run_full_inference(model_path, cc_dir, mlo_dir, out_csv="siamese_full_results.csv"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("🔍 Loading Siamese model...")
    model = Siamese(input_channels=3, num_classes=3, pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    rows = []
    patients_cc  = set(os.listdir(cc_dir))
    patients_mlo = set(os.listdir(mlo_dir))
    patients = sorted(patients_cc & patients_mlo)
    print(f"📌 Found {len(patients)} patient-sides (folders)")

    for p in patients:
        cc_folder = os.path.join(cc_dir, p)
        mlo_folder = os.path.join(mlo_dir, p)
        if not os.path.isdir(cc_folder) or not os.path.isdir(mlo_folder):
            continue

        print(f"➡ Processing {p} ...")

        cc_list = sorted(os.listdir(cc_folder))
        mlo_list = sorted(os.listdir(mlo_folder))

        best_pair = None
        best_dist = float("inf")

        for cc_f in cc_list:
            cc_info = parse_patch_filename(cc_f)
            if cc_info is None:
                continue
            _, _, _, cc_idx = cc_info

            cc_img = cv2.imread(os.path.join(cc_folder, cc_f))
            if cc_img is None:
                continue
            cc_tensor = transform(cc_img).unsqueeze(0).to(device)

            for mlo_f in mlo_list:
                mlo_info = parse_patch_filename(mlo_f)
                if mlo_info is None:
                    continue
                _, _, _, mlo_idx = mlo_info

                mlo_img = cv2.imread(os.path.join(mlo_folder, mlo_f))
                if mlo_img is None:
                    continue
                mlo_tensor = transform(mlo_img).unsqueeze(0).to(device)

                with torch.no_grad():
                    dist, cc_logits, mlo_logits = model((cc_tensor, mlo_tensor))

                cc_prob = F.softmax(cc_logits, dim=1)[0]
                mlo_prob = F.softmax(mlo_logits, dim=1)[0]
                cc_cls = torch.argmax(cc_prob).item()
                mlo_cls = torch.argmax(mlo_prob).item()

                # gate out background (class 2)
                if cc_cls == 2 or mlo_cls == 2:
                    continue

                distance = dist.item()
                if distance < best_dist:
                    best_dist = distance
                    best_pair = {
                        "patient": p,
                        "CC_patch": cc_f,
                        "MLO_patch": mlo_f,
                        "distance": distance,
                        "cc_class": cc_cls,
                        "mlo_class": mlo_cls,
                        "cc_lesion_prob": (cc_prob[0] + cc_prob[1]).item(),
                        "mlo_lesion_prob": (mlo_prob[0] + mlo_prob[1]).item(),
                        "cc_idx": cc_idx,
                        "mlo_idx": mlo_idx
                    }

        if best_pair is not None:
            rows.append(best_pair)

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"💾 Saved {out_csv} (rows={len(df)})")
    return out_csv


# ==================================================
# 2) Evaluation (CSV + YOLO preds + GT)
# ==================================================
def evaluate(gt_dir, yolo_pred_dir, siamese_csv):
    df = pd.read_csv(siamese_csv)
    stats = []
    iouv = np.linspace(0.5, 0.95, 10)

    # -----------------------------
    # Load GT labels
    # -----------------------------
    gt_by_image = defaultdict(list)
    for fname in os.listdir(gt_dir):
        if not fname.endswith(".txt"):
            continue
        img_id = fname.replace(".txt", "")
        with open(os.path.join(gt_dir, fname)) as f:
            line = f.readline().strip()

        if not line:
            continue

        parts = line.split()
        if len(parts) < 5:
            continue

        cls, xc, yc, w, h = map(float, parts[:5])
        gt_by_image[img_id].append({"cls": int(cls), "bbox": [xc, yc, w, h]})

    print(f"✅ Loaded GT for {len(gt_by_image)} images")

    # -----------------------------
    # Process each Siamese-selected pair
    # -----------------------------
    for _, row in df.iterrows():
        for patch_col, cls_col in [("CC_patch", "cc_class"), ("MLO_patch", "mlo_class")]:
            pred_cls = int(row[cls_col])
            if pred_cls not in [0, 1]:
                continue

            patch_name = row[patch_col]
            image_id = parse_patch_name_to_image_id(patch_name)
            if image_id is None:
                continue

            txt_path = os.path.join(
                yolo_pred_dir,
                patch_name.replace(".jpg", ".txt").replace(".png", ".txt")
            )
            if not os.path.exists(txt_path):
                continue

            with open(txt_path) as f:
                line = f.readline().strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) < 6:
                continue

            # YOLO pred: cls xc yc w h conf
            _, xc, yc, w, h, conf = map(float, parts[:6])

            # Siamese fusion score
            dist = float(row["distance"])
            match_score = math.exp(-dist)
            final_conf = conf * match_score

            pred_xyxy = xywh2xyxy([xc, yc, w, h])

            if image_id not in gt_by_image:
                continue

            # IMPORTANT:
            # 你现在的代码只取 GT 的第一个 bbox。若一张图有多个 GT，
            # 这会低估结果。先保持与你原本一致：
            gt = gt_by_image[image_id][0]
            gt_xyxy = xywh2xyxy(gt["bbox"])

            # IoU correctness matrix
            correct = np.zeros((1, len(iouv)), dtype=bool)
            iou = box_iou(torch.tensor([pred_xyxy]), torch.tensor([gt_xyxy]))[0, 0].item()
            for j, thr in enumerate(iouv):
                if iou >= thr:
                    correct[0, j] = True

            stats.append((
                correct,
                np.array([final_conf]),
                np.array([pred_cls]),
                np.array([gt["cls"]])
            ))

    if len(stats) == 0:
        print("❌ No valid predictions found (after filtering).")
        return

    stats = [np.concatenate(x, 0) for x in zip(*stats)]
    tp, fp, p, r, ap50, ap, ap_class = ap_per_class(*stats, names=names)

    print("\n==============================")
    print("  FINAL YOLO-STYLE EVALUATION ")
    print("==============================\n")
    print(f"P        : {p.mean():.4f}")
    print(f"R        : {r.mean():.4f}")
    print(f"mAP@0.5  : {ap[:, 0].mean():.4f}")
    print(f"mAP@0.5:0.95 : {ap.mean():.4f}")

    print("\nPer-class Precision & Recall:")
    for i, c in enumerate(ap_class):
        print(f"{names[c]:<25} P={p[i]:.4f}  R={r[i]:.4f}")

    print("\nPer-class AP:")
    for i, c in enumerate(ap_class):
        print(f"{names[c]:<25} AP@0.5={ap[i,0]:.4f}  AP@0.5:0.95={ap[i].mean():.4f}")


# ==================================================
# CLI Main (Combined pipeline)
# ==================================================
def main():
    parser = argparse.ArgumentParser("Siamese Inference + Siamese+YOLO Evaluation Pipeline")
    parser.add_argument("--model_path", type=str, help="Siamese .pth path")
    parser.add_argument("--cc_dir", type=str, help="CC patches root (has subfolders)")
    parser.add_argument("--mlo_dir", type=str, help="MLO patches root (has subfolders)")

    parser.add_argument("--gt_dir", type=str, required=True, help="GT label dir (YOLO txt)")
    parser.add_argument("--yolo_pred_dir", type=str, required=True, help="YOLO pred label dir (YOLO txt)")

    parser.add_argument("--out_csv", type=str, default="siamese_full_results.csv")
    parser.add_argument("--siamese_csv", type=str, default=None,
                        help="Use existing siamese CSV (skip inference if provided)")
    parser.add_argument("--skip_infer", action="store_true",
                        help="Skip inference and only evaluate (requires --siamese_csv)")

    args = parser.parse_args()

    # Decide CSV source
    if args.skip_infer:
        if args.siamese_csv is None:
            raise ValueError("If --skip_infer is set, you must provide --siamese_csv")
        csv_path = args.siamese_csv
    else:
        if not (args.model_path and args.cc_dir and args.mlo_dir):
            raise ValueError("Need --model_path --cc_dir --mlo_dir for inference (or use --skip_infer + --siamese_csv).")
        csv_path = run_full_inference(args.model_path, args.cc_dir, args.mlo_dir, out_csv=args.out_csv)

    # Run evaluation
    evaluate(args.gt_dir, args.yolo_pred_dir, csv_path)


if __name__ == "__main__":
    main()

#python fusion_inference.py --model_path "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\checkpoint\siamese.pth" --cc_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\siamese_test_patches\CC" --mlo_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\siamese_test_patches\MLO" --gt_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\data\yolo_dataset\labels\test" --yolo_pred_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\runs\val\testing\labels"