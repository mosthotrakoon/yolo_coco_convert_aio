import os
import cv2
import json
import random
from glob import glob
from tqdm import tqdm
import yaml
from datetime import datetime as dt

date = dt.now()
random.seed(42)

def split_dataset(cls_group):
    coco_splits = {mode: [] for mode in split_rate}

    for k, v in cls_group.items():
        random.shuffle(v)
        n = len(v)
        train_end = round(n * split_rate['train'])
        val_end = train_end + round(n * split_rate['val'])
        yolo_splits = {
            'train': v[:train_end],
            'val': v[train_end:val_end],
            'test': v[val_end:]
        }
        yolo_dataset(k, yolo_splits)
        for mode, img_list in yolo_splits.items():
            for img_path in img_list:
                coco_splits[mode].append([img_path, k])
    yaml_create()
    coco_dataset(coco_splits)

def coco_dataset(coco_split):
    for mode, img_list in coco_split.items():
        out_path = os.path.join(base_path, 'coco_dataset', mode)
        os.makedirs(out_path, exist_ok=True)

        coco_info = {
            'info': {
                'description': f'my_{mode}_dataset',
                'version': '1.0',
                'date_created': f'{date.year}/{date.month:02d}/{date.day:02d}'
            },
            'licenses': [],
            'images': None,
            'annotations': None,
            'categories': [
                {'id': index, 'name': name, 'supercategory': name}
                for index, name in enumerate(cls_name)
            ]
        }

        imgs = []
        anns = []
        count = 1
        for img_id, (img_path, img_cls) in enumerate(tqdm(img_list, desc=f'Converting in COCO [{mode}] set'), start=1):
            img = cv2.imread(img_path)
            cv2.imwrite(os.path.join(out_path, os.path.basename(img_path)), img)
            h, w = img.shape[:2]
            js_path = os.path.splitext(img_path)[0] + '.json'

            img_info = {
                'height': h,
                'width': w,
                'id': img_id,
                'file_name': os.path.basename(img_path)
            }
            imgs.append(img_info)

            with open(js_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for shape in data['shapes']:
                (x1, y1), (x2, y2) = shape['points']
                x1, x2 = sorted([x1, x2])
                y1, y2 = sorted([y1, y2])
                w, h = abs(x2-x1), abs(y2-y1)
                area = int(w*h)

                ann = {
                    'iscrowd': 0,
                    'image_id': img_id,
                    'bbox': [x1, y1, w, h],
                    'segmentation': [],
                    'category_id': [index for index, name in enumerate(cls_name) if name == img_cls][0],
                    'id': count,
                    'area': area
                }
                anns.append(ann)
                count += 1

        coco_info['images'] = imgs
        coco_info['annotations'] = anns

        js_out_path = os.path.join(out_path, f'{mode}_annotations.json')
        with open(js_out_path, 'w', encoding='utf-8') as f:
            json.dump(coco_info, f, indent=4)
    print('Done with COCO dataset')

def yolo_dataset(cls, rate_split):
    for mode, img_list in rate_split.items():
        for img_path in tqdm(img_list, desc=f'Converting in YOLO [{cls}/{mode}] set'):
            img = cv2.imread(img_path)
            img_h, img_w = img.shape[:2]
            js_path = os.path.splitext(img_path)[0] + '.json'

            with open(js_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            text = []
            for shape in data['shapes']:
                (x1, y1), (x2, y2) = shape['points']
                x1, x2 = list(map(lambda x: x/img_w, sorted([x1, x2])))
                y1, y2 = list(map(lambda x: x/img_h, sorted([y1, y2])))
                cx, cy = (x1+x2)/2, (y1+y2)/2
                w, h = abs(x2-x1), abs(y2-y1)
                cls_id = [idx for idx, cls_n in enumerate(cls_name) if cls_n == cls][0]
                text.append(f'{cls_id} {cx} {cy} {w} {h}')

            label_path = [os.path.join(base_path, 'yolo_dataset', tmp, mode) for tmp in ['labels', 'images']]
            [os.makedirs(tmp_path, exist_ok=True) for tmp_path in label_path]
            txt_path = os.path.join(
                label_path[0],
                os.path.splitext(os.path.basename(img_path))[0] + '.txt'
            )
            img_out_path = os.path.join(label_path[1], os.path.basename(img_path))
            cv2.imwrite(img_out_path, img)
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(text))

def yaml_create():
    yaml_data = {
        **{mode: f'./images/{mode}' for mode in split_rate},
        'names': {index: name for index, name in enumerate(cls_name)}
    }
    yaml_path = os.path.join(base_path, 'yolo_dataset', 'dataset.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.safe_dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    print('Done with YOLO Dataset')

if __name__ == '__main__':
    base_path = os.getcwd()
    split_rate = {'train':0.8, 'val':0.1, 'test':0.1}
    cls_name = ['echinostomes', 'monostomes', 'parapleurolophocercous']
    cls_info = {
        cls: glob(os.path.join(base_path, f'{cls}/*.jpg'))
        for cls in cls_name
    }

    split_dataset(cls_info)
