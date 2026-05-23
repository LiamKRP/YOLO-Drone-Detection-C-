import random
import shutil
from pathlib import Path

data_dir = Path("data")
images_dir = data_dir / "images"
labels_dir = data_dir / "labels"

for split in ['train', 'val']:
    (images_dir / split).mkdir(exist_ok=True)
    (labels_dir / split).mkdir(exist_ok=True)

all_images = []
for ext in ['*.jpg', '*.png', '*.jpeg']:
    all_images.extend(images_dir.glob(ext))

random.seed(42)
random.shuffle(all_images)

split_index = int(len(all_images) * 0.8)
train_images = all_images[:split_index]
val_images = all_images[split_index:]

def move_files(image_list, split_folder):
    for img_path in image_list:
        # Move the image
        destination_img = images_dir / split_folder / img_path.name
        shutil.move(str(img_path), str(destination_img))
        
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            destination_label = labels_dir / split_folder / label_path.name
            shutil.move(str(label_path), str(destination_label))

print(f"Moving {len(train_images)} files to the 'train' folder...")
move_files(train_images, 'train')

print(f"Moving {len(val_images)} files to the 'val' folder...")
move_files(val_images, 'val')

print("Dataset successfully split!")