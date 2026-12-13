# yolov8-visdrone-small-object-detection. 
Assignment 2: Small Object Detection with YOLOv8 (baseline vs fine-tuned)
 
DATASET
  VisDrone2019-DET (Kaggle mirror: banuprasadb/visdrone-dataset; original: github.com/VisDrone/VisDrone-Dataset)
  10 classes: pedestrian, people, bicycle, car, van, truck, tricycle, awning-tricycle, bus, motor
  Split sizes used (images): train=6471, val=548, test=1610
  Subset limits (None = full split): train=None, val=None, test=None
  Test split is used ONLY for final evaluation; it is never used for training or model selection.
 
PREPROCESSING
  - Annotations converted to YOLO format (class cx cy w h, normalised) when in original VisDrone format.
  - VisDrone "ignored regions" (class 0) and "others" (class 11) removed; classes shifted to 0-9.
  - Images copied unchanged into work/visdrone/{images,labels}/{train,val,test}; data.yaml generated.
  - Ultralytics default training augmentation (mosaic, HSV, flip, scale) applied on train only.
  - Letterbox resize to 640x640 for training and for both evaluations.
 
MODELS
  Baseline  : yolov8n.pt (COCO-pretrained, no fine-tuning), predictions mapped to 6 shared classes.
  Fine-tuned: same architecture initialised from yolov8n.pt; epochs<=50 (patience 15), batch=8, imgsz=640,
              optimizer=AdamW, lr0=0.001, seed=42, deterministic=True. Best checkpoint chosen on the validation split.
  Shared-class space for the main comparison: person, bicycle, car, truck, bus, motorcycle (see notebook for the mapping).
  Evaluation: conf=0.001, NMS IoU=0.6, batch=1 timing; operating-point numbers at conf=0.25.
 
ENVIRONMENT
  Python 3.13.18 | OS Linux-6.6.159+-x86_64-with-glibc2.39
  GPU: Tesla T4
  Libraries: {"matplotlib": "3.10.0", "numpy": "2.4.6", "opencv-python": "5.1.0.95", "opencv-python-headless": "5.1.0.95", "pandas": "2.2.3", "pillow": "13.0.0", "torch": "2.14.1+cu130", "torchvision": "0.29.1+cu130", "ultralytics": "8.4.235"}
  Random seed: 42 (python, numpy, torch; ultralytics seed + deterministic=True)
 
HOW TO REPRODUCE
  1. Open the notebook on a GPU runtime (Colab/Kaggle). Kaggle API credentials may be required for kagglehub.
  2. pip install ultralytics kagglehub pandas matplotlib opencv-python-headless
  3. Run all cells top to bottom. Outputs: results/*.png|csv, runs/yolov8_visdrone_ft/weights/best.pt, runs/yolov8_visdrone_ft/args.yaml.
 
FILES
  Assignment2_YOLOv8_VisDrone.ipynb (all outputs retained), README.txt, best.pt, args.yaml, results.csv, results/ (tables+figures),
  demo_realtime.py, report.pdf
 
