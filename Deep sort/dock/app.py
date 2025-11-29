import numpy as np
import cv2
import json
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO

class KalmanFilter:
    def __init__(self, dt=1, u_noise=1, std_acc=1, std_meas=1):
        self.dt = dt
        self.u_noise = u_noise
        self.std_acc = std_acc
        self.std_meas = std_meas

        self.A = np.array([[1, self.dt], [0, 1]])
        self.B = np.array([[0.5 * (self.dt ** 2)], [self.dt]])
        self.H = np.array([[1, 0]])
        self.P = np.eye(2)
        self.Q = self.std_acc ** 2 * np.array([[self.dt ** 4 / 4, self.dt ** 3 / 2],
                                               [self.dt ** 3 / 2, self.dt ** 2]])
        self.R = self.std_meas ** 2

        self.x = np.zeros((2, 1))

    def predict(self, u=0):
        self.x = np.dot(self.A, self.x) + np.dot(self.B, u)
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        return self.x

    def update(self, z):
        S = np.dot(self.H, np.dot(self.P, self.H.T)) + self.R
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        y = z - np.dot(self.H, self.x)
        self.x = self.x + np.dot(K, y)
        self.P = self.P - np.dot(K, np.dot(self.H, self.P))

class Tracker:
    def __init__(self, id, bbox, class_id, confidence):
        self.id = id
        self.bbox = bbox
        self.class_id = class_id
        self.confidence = confidence
        self.kf = KalmanFilter()
        self.history = []
        self.time_since_update = 0
        self.hit_streak = 0

    def predict(self):
        self.kf.predict()
        self.time_since_update += 1
        return self.kf.x

    def update(self, bbox, class_id, confidence):
        self.kf.update(np.array([[bbox[0]], [bbox[1]]]))
        self.bbox = bbox
        self.class_id = class_id
        self.confidence = confidence
        self.history.append(bbox)
        self.time_since_update = 0
        self.hit_streak += 1

class DeepSort:
    def __init__(self):
        self.trackers = []
        self.next_id = 0
        self.vehicle_classes_count = {
            'Cars': 0,
            'Two-Wheeler': 0,
            # Add other classes as needed
        }
        self.paths = []
        self.red_line_position = None
        self.vehicles_passing_red_line = {}

    def update(self, detections, frame_count, classes):
        if len(self.trackers) == 0:
            for i in range(len(detections)):
                self.trackers.append(Tracker(self.next_id, detections[i], classes[i], 1.0))
                self.next_id += 1

        N = len(self.trackers)
        M = len(detections)

        if N > 0 and M > 0:
            cost_matrix = np.zeros((N, M), dtype=np.float32)
            for t, trk in enumerate(self.trackers):
                for d, det in enumerate(detections):
                    cost_matrix[t, d] = np.linalg.norm(trk.bbox - det)

            row_indices, col_indices = linear_sum_assignment(cost_matrix)
            matched_indices = list(zip(row_indices, col_indices))

            unmatched_trackers = [t for t in range(N) if t not in row_indices]
            unmatched_detections = [d for d in range(M) if d not in col_indices]

            for t, trk in enumerate(self.trackers):
                if t in unmatched_trackers:
                    trk.predict()
                else:
                    d = col_indices[row_indices == t][0]
                    trk.update(detections[d], classes[d], 1.0)

            for d in unmatched_detections:
                self.trackers.append(Tracker(self.next_id, detections[d], classes[d], 1.0))
                self.next_id += 1

        self.trackers = [t for t in self.trackers if t.hit_streak > 0 or t.time_since_update < 5]

        self.paths = [trk.history[-1] for trk in self.trackers if len(trk.history) > 1]

    def draw_paths(self, frame):
        for path in self.paths:
            for i in range(1, len(path)):
                cv2.line(frame, tuple(path[i - 1]), tuple(path[i]), (255, 0, 0), 2)

    def count_vehicles_passing_red_line(self):
        if self.red_line_position is None:
            return

        for trk in self.trackers:
            if len(trk.history) > 1:
                prev_bbox = trk.history[-2]
                curr_bbox = trk.history[-1]

                prev_center = (prev_bbox[0] + prev_bbox[2]) // 2, (prev_bbox[1] + prev_bbox[3]) // 2
                curr_center = (curr_bbox[0] + curr_bbox[2]) // 2, (curr_bbox[1] + curr_bbox[3]) // 2

                if prev_center[1] < self.red_line_position and curr_center[1] >= self.red_line_position:
                    class_name = trk.class_id
                    self.vehicle_classes_count[class_name] += 1

                    if class_name in self.vehicles_passing_red_line:
                        self.vehicles_passing_red_line[class_name] += 1
                    else:
                        self.vehicles_passing_red_line[class_name] = 1

def process_frame(model, frame, deepsort, frame_count):
    results = model(frame)
    detections = []
    classes = []
    confidences = []

    for result in results.xyxy[0]:
        x1, y1, x2, y2, conf, cls = result
        detections.append(np.array([x1.item(), y1.item(), x2.item(), y2.item()]))
        classes.append(int(cls.item()))
        confidences.append(conf.item())

    return detections, classes, confidences

def run_deepsort_on_video(video_path, deepsort, model):
    cap = cv2.VideoCapture(video_path)
    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        detections, classes, confidences = process_frame(model, frame, deepsort, frame_count)
        deepsort.update(detections, frame_count, classes)

        deepsort.draw_paths(frame)
        deepsort.count_vehicles_passing_red_line()

    cap.release()

def main(input_json_path, output_json_path):
    with open(input_json_path, 'r') as f:
        input_data = json.load(f)

    cam_results = {}
    model = YOLO('30.pt')

    for cam_id, videos in input_data.items():
        deepsort = DeepSort()
        for video_key, video_path in videos.items():
            run_deepsort_on_video(video_path, deepsort, model)

        cumulative_counts = {
            "Straight": deepsort.vehicle_classes_count,
            # Add other turning patterns if detected in your scenario
        }

        predicted_counts = {
            "Straight": deepsort.vehicle_classes_count,  # Replace with your prediction logic
        }

        cam_results[cam_id] = {
            'Cumulative Counts': cumulative_counts,
            'Predicted Counts': predicted_counts,
        }

    with open(output_json_path, 'w') as f:
        json.dump(cam_results, f, indent=4)

if __name__ == "__main__":
    import sys
    input_json_path = sys.argv[1]
    output_json_path = sys.argv[2]
    main(input_json_path, output_json_path)
