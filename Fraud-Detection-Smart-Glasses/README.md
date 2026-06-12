## GDRFA Smart Glasses – Bag Attendance Prototype

This project trains a simple computer vision model to distinguish between:

- **Abandoned bag** (bag alone, no person nearby) → red flag = 1  
- **Attended bag** (bag with a person next to/holding/dragging it) → red flag = 0  

### Dataset layout

Place your images in the following folders:

- `Dataset/suitcase/` – bags alone (no person).  
- `Dataset/People_with_suitcases/` – bags with people (next to / holding / dragging).  

Example structure:

```text
CO-OP_GDRFA_SMARTGLASSES/
  Dataset/
    suitcase/
      img_001.jpg
      img_002.jpg
      ...
    People_with_suitcases/
      img_101.jpg
      img_102.jpg
      ...
```

### Training

Install dependencies:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python train_bag_classifier.py
```

This will train a 2-class classifier and save a model file (e.g. `bag_attendance_resnet18.pth`) in the project root, ready for later mobile deployment.

### Bag + person detector (bag-focused)

To avoid the model learning background cues (walls/floors), you can use an object detector that explicitly detects `person` and `suitcase` and then applies a distance rule.

Run on a single image (shows a window with boxes):

```bash
python detect_abandoned_bag_coco.py "path/to/image.jpg"
```

Evaluate accuracy on your dataset folders:

```bash
python evaluate_abandoned_bag_detector.py --dataset-root Dataset
```
