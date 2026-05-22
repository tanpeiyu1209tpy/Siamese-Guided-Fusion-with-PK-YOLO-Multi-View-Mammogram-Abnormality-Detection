import os
import cv2
import re
import argparse
import shutil

# -----------------------------
# Utils
# -----------------------------
def yolo_to_xyxy(xc, yc, w, h, img_w, img_h):
    x1 = int((xc - w / 2) * img_w)
    y1 = int((yc - h / 2) * img_h)
    x2 = int((xc + w / 2) * img_w)
    y2 = int((yc + h / 2) * img_h)
    return max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)

def parse_base_image_id(base_name: str):
    """
    base_name example (from txt filename):
      fe61ad0161113db6541d2eb036a643ed_L_MLO
    return: patient_id, side, view
    """
    m = re.match(r"(.*)_([LR])_(CC|MLO)$", base_name)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3)

# -----------------------------
# Main
# -----------------------------
def main(args):
    CLASS_MAP = {0: "Mass", 1: "Suspicious_Calcification"}

    # outputs
    crops_root  = os.path.join(args.output_dir, "crops")
    labels_root = os.path.join(args.output_dir, "labels")
    os.makedirs(crops_root, exist_ok=True)
    os.makedirs(labels_root, exist_ok=True)

    # siamese outputs
    cc_root  = os.path.join(args.siamese_out, "CC")
    mlo_root = os.path.join(args.siamese_out, "MLO")
    os.makedirs(cc_root, exist_ok=True)
    os.makedirs(mlo_root, exist_ok=True)

    label_files = [f for f in os.listdir(args.label_dir) if f.endswith(".txt")]
    print(f"📌 Found {len(label_files)} label files")

    total_crops = 0
    total_siamese = 0

    for txt_name in label_files:
        base = os.path.splitext(txt_name)[0]            # e.g. fe61..._L_MLO
        img_base = base
        img_path = os.path.join(args.img_dir, base + args.img_ext)

        if not os.path.exists(img_path):
            img_base2 = re.sub(r'_\d+$', '', img_base)  # -> 0ee..._R_CC
            img_path2 = os.path.join(args.img_dir, img_base2 + args.img_ext)
            if os.path.exists(img_path2):
                img_base = img_base2
                img_path = img_path2
            else:
                print(f"❌ Image not found: {img_path}  (also tried: {img_path2})")
                continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"❌ Failed to read image: {img_path}")
            continue

        h, w = img.shape[:2]

        with open(os.path.join(args.label_dir, txt_name), "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        if len(lines) == 0:
            continue

        # 用 base 解析 patient/side/view（用于 siamese 分目录）
        parsed_base = parse_base_image_id(img_base)  # (patient_id, side, view)
        if parsed_base is None:
            parsed_base = None

        for line_idx, line in enumerate(lines):
            parts = line.split()
            if len(parts) < 5:
                continue

            cls, xc, yc, bw, bh = map(float, parts[:5])
            conf = float(parts[5]) if len(parts) > 5 else None
            cls = int(cls)

            if cls not in CLASS_MAP:
                continue

            x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, bw, bh, w, h)
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            class_name = CLASS_MAP[cls]

            # 1) 保存到 class-wise crops/labels
            crop_dir  = os.path.join(crops_root, class_name)
            lab_dir   = os.path.join(labels_root, class_name)
            os.makedirs(crop_dir, exist_ok=True)
            os.makedirs(lab_dir, exist_ok=True)

            crop_name  = f"{base}_{line_idx}.jpg"      # fe61..._L_MLO_0.jpg
            label_name = f"{base}_{line_idx}.txt"

            crop_path = os.path.join(crop_dir, crop_name)
            cv2.imwrite(crop_path, crop)

            with open(os.path.join(lab_dir, label_name), "w") as fw:
                fw.write(line + "\n")

            total_crops += 1

            # 2) 同时复制到 siamese 结构 (可选)
            if parsed_base is not None:
                patient_id, side, view = parsed_base
                pid = f"{patient_id}_{side}"           # fe61..._L

                root = cc_root if view == "CC" else mlo_root
                save_dir = os.path.join(root, pid)
                os.makedirs(save_dir, exist_ok=True)

                dst = os.path.join(save_dir, crop_name)
                shutil.copy(crop_path, dst)
                total_siamese += 1

        print(f"✅ Processed {base}")

    print("\n====================")
    print(f"✅ Total crops saved         : {total_crops}")
    print(f"✅ Total crops copied Siamese: {total_siamese}")
    print(f"📂 class-wise crops   → {crops_root}")
    print(f"📂 class-wise labels  → {labels_root}")
    print(f"📂 Siamese CC         → {cc_root}")
    print(f"📂 Siamese MLO        → {mlo_root}")
    print("====================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("YOLO crop + Prepare Siamese patches (combined)")
    parser.add_argument("--img_dir", type=str, required=True, help="Original images dir")
    parser.add_argument("--label_dir", type=str, required=True, help="YOLO txt labels dir")
    parser.add_argument("--output_dir", type=str, default="siamese_data", help="Output root for crops/labels")
    parser.add_argument("--siamese_out", type=str, default="siamese_test_patches",
                        help="Output root for Siamese structure")
    parser.add_argument("--img_ext", type=str, default=".jpg", help="Image extension (.jpg or .png)")
    args = parser.parse_args()
    main(args)


#python crop_and_prepare_siamese.py \
#  --img_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\data\yolo_dataset\images\testing" \
#  --label_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\runs\detect\list_run2\labels" \
#  --output_dir "eval" \
#  --siamese_out "eval\siamese" \
#  --img_ext .png

#python crop_patches_test.py --img_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\data\yolo_dataset\images\test" --label_dir "C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\runs\val\testing\labels" --img_ext .png