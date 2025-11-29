from ultralytics import YOLO

def list_class_ids(model_path):
    # Load the YOLO model
    model = YOLO(model_path)

    # Print class IDs and their corresponding names
    for class_id, class_name in model.names.items():
        print(f"Class ID: {class_id}, Class Name: {class_name}")

# Example usage
list_class_ids("yolov8n.pt")
