"""Export the trained Ultralytics checkpoint to the ONNX model consumed by RM_Vision."""
from pathlib import Path
from ultralytics import YOLO

weights = Path(r"E:\workspace\yolo\runs\detect\runs\train\armor_exp\weights\best.pt")
if not weights.exists():
    raise FileNotFoundError(f"Checkpoint not found: {weights}")

model = YOLO(weights)
output = model.export(format="onnx", imgsz=640, dynamic=False, simplify=True, opset=12)
print(f"Exported: {output}")
print("Copy the resulting best.onnx path into config/vision.yaml if it differs.")
