import os
import cv2
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# PATH CONFIG (⬅️ 只需要改这里)
# =====================================================
IMG_ROOT = r"C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\data\yolo_dataset\images\test"                     # 原始 CC/MLO 图像 (.png)
GT_LABEL_DIR = r"C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\data\yolo_dataset\labels\test"                  # Ground Truth YOLO labels
YOLO_PRED_DIR = r"C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\runs\val\testing\labels"               # YOLO prediction labels
SIAMESE_LABEL_DIR = r"C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\siamese_data\labels"   # Siamese patch labels
SIAMESE_CSV = r"C:\Users\tanpe\Desktop\evaluation\PK-YOLO-main\siamese_full_results.csv"       # Siamese inference CSV
OUT_DIR = "vis_results"                     # 输出可视化结果

os.makedirs(OUT_DIR, exist_ok=True)

# =====================================================
# CLASS MAP (来自 Siamese)
# =====================================================
CLASS_NAMES = {
    0: "Mass",
    1: "Suspicious Calcification",
}

# =====================================================
# UTILS
# =====================================================
import os

def find_txt_recursive(root_dir, txt_filename):
    for dirpath, _, files in os.walk(root_dir):
        if txt_filename in files:
            return os.path.join(dirpath, txt_filename)
    return None

def strip_patch_to_image_id(patch_name):
    patch_name = os.path.basename(patch_name)  
    patch_name = patch_name.replace(".jpg", "").replace(".png", "")
    return "_".join(patch_name.split("_")[:-1])  


def load_image(image_id):
    path = os.path.join(IMG_ROOT, f"{image_id}.png")
    if not os.path.exists(path):
        return None
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def load_yolo_boxes(txt_path, img_shape):
    boxes = []
    if not os.path.exists(txt_path):
        return boxes

    h, w = img_shape
    with open(txt_path) as f:
        for line in f:
            vals = list(map(float, line.split()))
            cls, xc, yc, bw, bh = vals[:5]
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            boxes.append((int(cls), x1, y1, x2, y2))
    return boxes


def draw(ax, img, boxes, color, show_label=True):
    ax.imshow(img, cmap="gray")

    for cls, x1, y1, x2, y2 in boxes:
        # draw bounding box
        ax.add_patch(
            plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor=color,
                linewidth=2
            )
        )

        # draw class label
        if show_label:
            cls_name = CLASS_NAMES.get(cls, "Unknown")
            ax.text(
                x1,
                max(y1 - 10, 10),
                cls_name,
                color="white",
                fontsize=9,
                bbox=dict(facecolor=color, alpha=0.7, edgecolor="none")
            )

    ax.axis("off")


# =====================================================
# MAIN
# =====================================================
def main():
    df = pd.read_csv(SIAMESE_CSV)

    for _, row in df.iterrows():

        patient = row["patient"]

        cc_patch = row["CC_patch"]
        mlo_patch = row["MLO_patch"]

        cc_img_id = strip_patch_to_image_id(cc_patch)
        mlo_img_id = strip_patch_to_image_id(mlo_patch)

        distance = float(row["distance"])

        cc_cls = CLASS_NAMES[int(row["cc_class"])]
        mlo_cls = CLASS_NAMES[int(row["mlo_class"])]

        cc_img = load_image(cc_img_id)
        mlo_img = load_image(mlo_img_id)

        if cc_img is None or mlo_img is None:
            continue

        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        # ======================= CC =======================
        draw(
            axes[0, 0],
            cc_img,
            load_yolo_boxes(
                os.path.join(GT_LABEL_DIR, f"{cc_img_id}.txt"),
                cc_img.shape
            ),
            "green"
        )
        axes[0, 0].set_title("CC - Ground Truth")

        draw(
            axes[0, 1],
            cc_img,
            load_yolo_boxes(
                os.path.join(YOLO_PRED_DIR, f"{cc_img_id}.txt"),
                cc_img.shape
            ),
            "blue"
        )
        axes[0, 1].set_title("CC - YOLO")

        cc_patch_base = os.path.basename(cc_patch)
        cc_txt_name = cc_patch_base.replace(".jpg", ".txt").replace(".png", ".txt")
        cc_txt = find_txt_recursive(SIAMESE_LABEL_DIR, cc_txt_name)
        draw(
            axes[0, 2],
            cc_img,
            load_yolo_boxes(cc_txt, cc_img.shape),
            "red",
            show_label = False
        )
        axes[0, 2].set_title("CC - YOLO + Siamese")
        axes[0, 2].text(
            0.02, 0.05,
            f"Class: {cc_cls}\nDistance: {distance:.3f}",
            transform=axes[0, 2].transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6)
        )

        # ======================= MLO =======================
        draw(
            axes[1, 0],
            mlo_img,
            load_yolo_boxes(
                os.path.join(GT_LABEL_DIR, f"{mlo_img_id}.txt"),
                mlo_img.shape
            ),
            "green"
        )
        axes[1, 0].set_title("MLO - Ground Truth")

        draw(
            axes[1, 1],
            mlo_img,
            load_yolo_boxes(
                os.path.join(YOLO_PRED_DIR, f"{mlo_img_id}.txt"),
                mlo_img.shape
            ),
            "blue"
        )
        axes[1, 1].set_title("MLO - YOLO")

        mlo_patch_base = os.path.basename(mlo_patch)
        mlo_txt_name = mlo_patch_base.replace(".jpg", ".txt").replace(".png", ".txt")
        mlo_txt = find_txt_recursive(SIAMESE_LABEL_DIR, mlo_txt_name)
        draw(
            axes[1, 2],
            mlo_img,
            load_yolo_boxes(mlo_txt, mlo_img.shape),
            "red",
            show_label=False
        )
        axes[1, 2].set_title("MLO - YOLO + Siamese")
        axes[1, 2].text(
            0.02, 0.05,
            f"Class: {mlo_cls}\nDistance: {distance:.3f}",
            transform=axes[1, 2].transAxes,
            color="white",
            bbox=dict(facecolor="black", alpha=0.6)
        )

        plt.tight_layout()
        save_path = os.path.join(OUT_DIR, f"{patient}.png")
        plt.savefig(save_path, dpi=200)
        plt.close()

        print(f"✅ Saved {save_path}")


if __name__ == "__main__":
    main()