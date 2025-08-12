# detection.py
from dataclasses import dataclass
import cv2, numpy as np, mediapipe as mp

@dataclass
class DetectorConfig:
    # HSV for yellow
    y_low_h: int = 15
    y_low_s: int = 40
    y_low_v: int = 100
    y_high_h: int = 45
    y_high_s: int = 255
    y_high_v: int = 255
    # % thresholds
    helmet_yellow_pct: float = 3.0
    vest_yellow_pct: float = 5.0
    # confidences
    face_conf: float = 0.5
    pose_conf: float = 0.5

class PPEDetector:
    def __init__(self, cfg: DetectorConfig | None = None):
        self.cfg = cfg or DetectorConfig()
        self._mp_face_detection = mp.solutions.face_detection
        self._mp_pose = mp.solutions.pose

        # Initialize once
        self.face_detection = self._mp_face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=self.cfg.face_conf
        )
        self.pose = self._mp_pose.Pose(
            min_detection_confidence=self.cfg.pose_conf,
            min_tracking_confidence=self.cfg.pose_conf
        )

        self.GREEN = (0, 255, 0)
        self.RED = (0, 0, 255)

    def set_config(self, cfg: DetectorConfig):
        self.cfg = cfg

    def _yellow_mask(self, bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([self.cfg.y_low_h,  self.cfg.y_low_s,  self.cfg.y_low_v],  dtype=np.uint8)
        upper = np.array([self.cfg.y_high_h, self.cfg.y_high_s, self.cfg.y_high_v], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        return mask

    def detect_ppe(self, frame, return_debug=False):
        """
        Returns:
          annotated_frame, detections[, debug_dict]
          detections: list of {'type': 'helmet'|'vest', 'centroid': (x,y)}
        """
        detections = []
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        try:
            ymask = self._yellow_mask(annotated)

            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            face_results = self.face_detection.process(rgb)
            pose_results = self.pose.process(rgb)

            # ---- Helmet (above face) ----
            if face_results.detections:
                for det in face_results.detections:
                    bbox = det.location_data.relative_bounding_box
                    x = max(0, int(bbox.xmin * w))
                    y = max(0, int(bbox.ymin * h))
                    bw = max(0, int(bbox.width * w))
                    bh = max(0, int(bbox.height * h))

                    # clamp box inside frame
                    x2 = min(w, x + bw)
                    y2 = min(h, y + bh)
                    x = max(0, min(x, w - 1)); y = max(0, min(y, h - 1))
                    bw = max(1, x2 - x); bh = max(1, y2 - y)

                    roi_top = max(0, y - int(bh * 0.6))
                    roi_bottom = y
                    if roi_bottom > roi_top:
                        roi = ymask[roi_top:roi_bottom, x:x + bw]
                        yellow_pct = (cv2.countNonZero(roi) / roi.size) * 100 if roi.size else 0.0
                        label, color = ("No Helmet", self.RED)
                        if yellow_pct > self.cfg.helmet_yellow_pct:
                            label, color = ("Helmet", self.GREEN)
                            center = (x + bw // 2, roi_top + (roi_bottom - roi_top) // 2)
                            detections.append({'type': 'helmet', 'centroid': center})
                        cv2.rectangle(annotated, (x, roi_top), (x + bw, roi_bottom), color, 2)
                        cv2.putText(annotated, label, (x, max(0, roi_top - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


            # ---- Vest (upper torso polygon) ----
            if pose_results.pose_landmarks:
                lm = pose_results.pose_landmarks.landmark
                pts = np.array([
                    (int(lm[11].x * w), int(lm[11].y * h)),  # left shoulder
                    (int(lm[12].x * w), int(lm[12].y * h)),  # right shoulder
                    (int(lm[24].x * w), int(lm[24].y * h)),  # right hip
                    (int(lm[23].x * w), int(lm[23].y * h)),  # left hip
                ], dtype=np.int32)

                # Validate inside frame
                if (pts[:, 0].min() >= 0 and pts[:, 1].min() >= 0 and
                    pts[:, 0].max() < w and pts[:, 1].max() < h):
                    vest_mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(vest_mask, [pts], 255)
                    vest_area = cv2.countNonZero(vest_mask)
                    label, color = ("No Vest", self.RED)
                    yellow_pct = 0.0
                    if vest_area > 0:
                        vest_yellow = cv2.bitwise_and(ymask, ymask, mask=vest_mask)
                        yellow_pct = (cv2.countNonZero(vest_yellow) / vest_area) * 100
                        if yellow_pct > self.cfg.vest_yellow_pct:
                            label, color = ("Vest", self.GREEN)
                            center = tuple(np.mean(pts, axis=0).astype(int))
                            detections.append({'type': 'vest', 'centroid': center})

                    cv2.polylines(annotated, [pts], True, color, 2)
                    x_text, y_text = pts[0]
                    cv2.putText(annotated, label, (x_text, max(0, y_text - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        except Exception as e:
            cv2.putText(annotated, f"Detection error: {e}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        if return_debug:
            return annotated, detections, {"yellow_mask": ymask}
        return annotated, detections
