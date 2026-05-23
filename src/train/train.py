from ultralytics import YOLO

model = YOLO("yolo11s.pt")

results = model.train(data="au_air.yaml", 
                      epochs = 20, 
                      imgsz=640,
                      batch=32,
                      project = "runs",
                      name="DroneVisionModel_v1", 
                      device = "mps")

metrics = model.val()

print("[*] ----- Validation Metrics -----")
print(f"[+] MaP 50-95: {metrics.box.map}")
print(f"[+] MaP 50: {metrics.box.map50}")
print(f"[+] MaP 75: {metrics.box.map75}")
print(f"[+] MaP for each category: ")
print(metrics.box.maps)
print("[+] -- Per Image Metrics -- ")
print(metrics.box.image_metrics)

model.export(format="onnx")