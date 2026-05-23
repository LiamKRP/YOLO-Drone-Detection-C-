import os
import json

def main():
    LABELS_PATH = os.path.join("data", "annotations.json")
    IMAGES_FOLDER_PATH = os.path.join("data", "images")

    NEW_LABELS_PATH = os.path.join('data', 'labels')
    if not os.path.exists(NEW_LABELS_PATH):
        print('[*] Creating new labels path.')
        os.mkdir(NEW_LABELS_PATH)
    
    try:
        with open(LABELS_PATH, 'r') as file:
            data = json.load(file)

            print('[*] Starting annotation conversion to YOLO format')

            for obj in data.get('annotations'):
                image_name = obj.get('image_name')
                image_name_splits = image_name.split('.')
                label_file_name = f'{image_name_splits[0]}.txt'
                label_file_path = os.path.join(NEW_LABELS_PATH, label_file_name)

                image_width = int(obj.get('image_width:'))
                image_height = int(obj.get('image_height'))

                if len(obj.get('bbox')) == 0:
                    continue
                bbox_txt = []
                for obj2 in obj.get('bbox'):
                    top = int(obj2.get('top'))
                    left = int(obj2.get('left'))
                    height = int(obj2.get('height')) / image_height
                    width = int(obj2.get('width')) / image_width
                    class_id = obj2.get('class')

                    x_center = (left + (width / 2)) / image_width
                    y_center = (top + (height / 2)) / image_height
                    bbox_txt.append(f'{class_id} {x_center} {y_center} {width} {height}\n')
                with open(label_file_path, 'a') as f:
                    f.writelines(bbox_txt)
                    print(f'[*] {label_file_path} created')
    
    except FileNotFoundError:
        print(f"Error: the file {LABELS_PATH} was not found")

    print('[+] Conversion to YOLO format finished successfully')



if __name__ == "__main__":
    main()