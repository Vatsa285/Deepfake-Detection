import os
import cv2
import torch
from ultralytics import YOLO
from multiprocessing import Pool, Queue, Process, cpu_count

# ---- CONFIG ----
MODEL_PATH = "C:\\Users\\Admin\\Desktop\\MLG\\Preprocessing\\Face_Extr\\yolov10l-face.pt"
INPUT_DIR = "C:\\Users\\Admin\\Desktop\\MLG\\Dataset"
OUTPUT_DIR = "C:\\Users\\Admin\\Desktop\\MLG\\F_Dataset"
IMG_SIZE = (224, 224)
PADDING = 20

NUM_WRITERS = 4   # CPU workers for cropping/saving


# ---------------------------
# GPU PROCESS
# ---------------------------
def gpu_worker(image_paths, result_q):
    print("GPU: loading YOLO...")
    model = YOLO(MODEL_PATH).to("cuda:0")

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            continue
        
        h, w = img.shape[:2]
        results = model(img, device="cuda:0", verbose=False)[0]

        detections = []
        for box in results.boxes.xyxy:
            detections.append(tuple(map(int, box[:4])))

        # Sends only LIGHT data: path + smaller metadata
        result_q.put((img_path, detections))

    result_q.put("DONE")
    print("GPU: Finished inference.")


# ---------------------------
# CPU CROP/SAVE WORKER
# ---------------------------
def crop_worker(task):
    img_path, detections = task
    save_dir = os.path.dirname(img_path).replace(INPUT_DIR, OUTPUT_DIR)
    os.makedirs(save_dir, exist_ok=True)

    img = cv2.imread(img_path)
    if img is None:
        return

    h, w = img.shape[:2]
    base = os.path.splitext(os.path.basename(img_path))[0]

    for i, (x1, y1, x2, y2) in enumerate(detections):
        x1p = max(0, x1 - PADDING)
        y1p = max(0, y1 - PADDING)
        x2p = min(w, x2 + PADDING)
        y2p = min(h, y2 + PADDING)

        crop = img[y1p:y2p, x1p:x2p]
        if crop.size == 0:
            continue

        crop = cv2.resize(crop, IMG_SIZE)
        cv2.imwrite(os.path.join(save_dir, f"{base}_face{i}.jpg"), crop)


# ---------------------------
# MAIN
# ---------------------------
if __name__ == "__main__":
    all_images = []
    for root, _, files in os.walk(INPUT_DIR):
        for f in files:
            if f.lower().endswith(".jpg"):
                all_images.append(os.path.join(root, f))

    print("Total images:", len(all_images))

    # Queue for sending detection results from GPU → CPU
    result_q = Queue(maxsize=128)

    # Start GPU process
    gpu_proc = Process(target=gpu_worker, args=(all_images, result_q))
    gpu_proc.start()

    # CPU pool for saving
    writer_pool = Pool(NUM_WRITERS)

    done_count = 0

    while True:
        item = result_q.get()

        if item == "DONE":
            break

        img_path, detections = item

        # Crop + save in parallel
        writer_pool.apply_async(crop_worker, args=((img_path, detections),))

        done_count += 1
        if done_count % 200 == 0:
            print(f"Processed {done_count}/{len(all_images)}")

    gpu_proc.join()
    writer_pool.close()
    writer_pool.join()

    print("Finished processing all images!")
