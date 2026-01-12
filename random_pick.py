import os          # Used for file and folder operations
import random      # Used for random image selection

# Root directory containing all class folders (train dataset)
TRAIN_DIR = r"C:/project_source_code/plant-leaf-disease-detection-cnn/dataset/train"

# Number of images to keep in each class folder
KEEP_COUNT = 50

# Allowed image file extensions
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

print("dataset reduction started...\n")

# Loop through each class folder inside TRAIN_DIR
for class_name in os.listdir(TRAIN_DIR):

    # Create full path of the class folder
    class_path = os.path.join(TRAIN_DIR, class_name)

    # Skip if it is not a directory
    if not os.path.isdir(class_path):
        continue

    # Collect all image files from the class folder
    images = [
        f for f in os.listdir(class_path)
        if f.lower().endswith(IMAGE_EXTS)
    ]

    # Count total images in this class
    total_images = len(images)

    # Skip this class if it already has fewer or equal images than KEEP_COUNT
    if total_images <= KEEP_COUNT:
        print(f"{class_name}: {total_images} images -> skipped")
        continue

    # Randomly select images to keep
    keep_images = set(random.sample(images, KEEP_COUNT))

    # Delete images that are not selected
    deleted = 0
    for img in images:
        if img not in keep_images:
            os.remove(os.path.join(class_path, img))
            deleted += 1

    # Print summary for this class
    print(f"{class_name}: kept {KEEP_COUNT}, deleted {deleted}")

print("\n dataset reduction completed successfully!")