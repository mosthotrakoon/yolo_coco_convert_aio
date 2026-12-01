# YOLO + COCO Dataset Converter (All-in-One)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/format-YOLO-00FFFF?style=flat)
![COCO](https://img.shields.io/badge/format-COCO-FF6F00?style=flat)
![LabelMe](https://img.shields.io/badge/input-LabelMe-4B8BBE?style=flat)

Converts LabelMe bounding-box annotations into **both YOLO and COCO object-detection datasets** in one run.
The split is stratified by class, so every class keeps the same train/val/test ratio.

## Input

Put one folder per class in the working directory. Each `.jpg` needs a LabelMe `.json` with the same name that contains rectangle annotations.

```
.
├── main.py
├── class_a/
│   ├── img001.jpg
│   ├── img001.json
│   └── ...
└── class_b/
    └── ...
```

## Setup

Edit these two lines at the bottom of `main.py` to match your dataset:

```python
split_rate = {'train':0.8, 'val':0.1, 'test':0.1}
cls_name = ['echinostomes', 'monostomes', 'parapleurolophocercous']
```

The names in `cls_name` must match the class folder names, and their order sets the class IDs (0, 1, 2, ...).

## Run

```bash
pip install opencv-python pyyaml tqdm
python main.py
```

The random seed is fixed at 42, so the split is the same every run.

## Output

```
yolo_dataset/
├── dataset.yaml
├── images/{train,val,test}/
└── labels/{train,val,test}/        one .txt per image: class cx cy w h (normalized)

coco_dataset/
└── {train,val,test}/
    ├── *.jpg
    └── {mode}_annotations.json     COCO bbox format [x, y, w, h] in pixels
```
