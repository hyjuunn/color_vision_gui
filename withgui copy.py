import sys
import cv2
import numpy as np
import math
import csv
import os
import yaml
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QSlider, QTabWidget, QSpinBox, QDoubleSpinBox, QLineEdit, QFormLayout, QMessageBox)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from datetime import datetime

def check_color_percentage(mask, area_total, area_threshold=0.20):
    num_pixels = cv2.countNonZero(mask)
    if area_total == 0:
        return False
    p = num_pixels / area_total
    return p >= area_threshold

def load_color_config(path: str):
    """Load and validate a YAML config with exactly 3 colors."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"YAML config not found: {path}")
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}
    colors = data.get("colors", [])
    if not isinstance(colors, list) or len(colors) != 3:
        raise ValueError("YAML must define exactly 3 colors under 'colors:'.")
    # Normalize and validate each color entry
    norm = []
    for i, c in enumerate(colors):
        name = c.get("name")
        hue_ranges = c.get("hue_ranges")
        sat = c.get("sat")
        val = c.get("val")
        if not name or not isinstance(name, str):
            raise ValueError(f"Color #{i+1} missing valid 'name'.")
        if not hue_ranges or not isinstance(hue_ranges, list) or len(hue_ranges) not in (1, 2):
            raise ValueError(f"{name}: 'hue_ranges' must be a list with 1 or 2 [min,max] pairs.")
        for hr in hue_ranges:
            if (not isinstance(hr, list)) or len(hr) != 2:
                raise ValueError(f"{name}: each hue range must be [min,max].")
        if (not isinstance(sat, list)) or len(sat) != 2:
            raise ValueError(f"{name}: 'sat' must be [min,max].")
        if (not isinstance(val, list)) or len(val) != 2:
            raise ValueError(f"{name}: 'val' must be [min,max].")
        norm.append({
            "name": name,
            "hue_ranges": hue_ranges,
            "sat": sat,
            "val": val
        })
    return norm

def sanitize_key(s: str) -> str:
    return ''.join(ch.lower() if ch.isalnum() else '_' for ch in s)

# app window
class ControlWindow(QMainWindow):
    def __init__(self, yaml_path="colors.yaml"):
        super().__init__()
        self.setWindowTitle("color detection")
        self.setGeometry(100, 100, 1200, 700)

        # Load YAML color configuration
        try:
            self.color_defs = load_color_config(yaml_path)  # list of 3 dicts
        except Exception as e:
            QMessageBox.critical(self, "YAML Error", str(e))
            # still show window for debugging instead of exiting
            self.color_defs = [
                {"name": "Red", "hue_ranges": [[0,10],[170,179]], "sat":[70,255], "val":[50,255]},
                {"name": "Green", "hue_ranges": [[40,80]], "sat":[70,255], "val":[50,255]},
                {"name": "Blue", "hue_ranges": [[100,140]], "sat":[70,255], "val":[50,255]},
            ]

        self.cap = None
        for idx in (0, 1):
            cap = cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
            if cap.isOpened():
                ok, frame = cap.read()
                if ok:
                    self.cap = cap
                    self.camera_index = idx
                    print(f"Camera opened using index {idx}")
                    break
        if self.cap is None:
            print("Error opening webcam (tried index 0 and 1)")
            return
        self.frame_height, self.frame_width = frame.shape[:2]

        # container for slider widgets per color
        # self.color_controls[name] = dict of sliders
        self.color_controls = {}

        self.init_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(33)

    def create_slider(self, min_val, max_val, initial_val):
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(initial_val)
        return slider

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # left: video + isolated
        video_layout = QVBoxLayout()
        self.video_label = QLabel(self)
        self.video_label.setFixedSize(640, 360)
        self.video_label.setStyleSheet("background-color: #333; border: 1px solid #555;")
        video_layout.addWidget(self.video_label)

        self.isolated_label = QLabel(self)
        self.isolated_label.setFixedSize(200, 200)
        self.isolated_label.setStyleSheet("background-color: #000; border: 1px solid #555;")
        self.isolated_label.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(self.isolated_label)
        main_layout.addLayout(video_layout, 2)

        # right: controls
        controls_layout = QVBoxLayout()

        tabs = QTabWidget()
        # detection tab
        self.tab_detection = QWidget()
        tabs.addTab(self.tab_detection, "Detection")
        self.create_detection_tab()

        # dynamic color tabs (from YAML)
        for c in self.color_defs:
            tab = QWidget()
            tabs.addTab(tab, c["name"])
            self.create_color_tab_dynamic(tab, c)

        controls_layout.addWidget(tabs)

        # save & distance
        save_layout = QFormLayout()
        self.distance_input = QLineEdit("10m")
        save_layout.addRow("Distance:", self.distance_input)

        self.save_button = QPushButton("Save Working Parameters")
        self.save_button.clicked.connect(self.save_parameters)
        controls_layout.addLayout(save_layout)
        controls_layout.addWidget(self.save_button)

        main_layout.addLayout(controls_layout, 1)

    def create_detection_tab(self):
        layout = QFormLayout(self.tab_detection)

        self.dp_spinbox = QDoubleSpinBox()
        self.dp_spinbox.setRange(1.0, 3.0)
        self.dp_spinbox.setValue(1.2)
        self.dp_spinbox.setSingleStep(0.1)
        layout.addRow("dp:", self.dp_spinbox)

        self.min_dist_slider = self.create_slider(10, 500, 100)
        layout.addRow("Min Dist:", self.min_dist_slider)

        self.param1_slider = self.create_slider(10, 200, 100)
        layout.addRow("Param 1:", self.param1_slider)

        self.param2_slider = self.create_slider(10, 200, 80)
        layout.addRow("Param 2:", self.param2_slider)

        self.min_radius_slider = self.create_slider(0, 100, 10)
        layout.addRow("Min Radius:", self.min_radius_slider)

        self.max_radius_slider = self.create_slider(0, 500, 200)
        layout.addRow("Max Radius:", self.max_radius_slider)

        self.area_thresh_spinbox = QDoubleSpinBox()
        self.area_thresh_spinbox.setRange(0.01, 1.0)
        self.area_thresh_spinbox.setValue(0.20)
        self.area_thresh_spinbox.setSingleStep(0.01)
        layout.addRow("Min Area %:", self.area_thresh_spinbox)

    def create_color_tab_dynamic(self, tab_widget: QWidget, color_def: dict):
        """Create sliders for one color defined by YAML."""
        name = color_def["name"]
        layout = QFormLayout(tab_widget)

        # Build controls entry
        controls = {}

        hr_list = color_def["hue_ranges"]
        # Always build first range sliders
        controls["h_min"] = self.create_slider(0, 179, int(hr_list[0][0]))
        controls["h_max"] = self.create_slider(0, 179, int(hr_list[0][1]))
        layout.addRow("Hue Min:", controls["h_min"])
        layout.addRow("Hue Max:", controls["h_max"])

        # Optionally second hue range
        if len(hr_list) == 2:
            controls["h_min2"] = self.create_slider(0, 179, int(hr_list[1][0]))
            controls["h_max2"] = self.create_slider(0, 179, int(hr_list[1][1]))
            layout.addRow("Hue Min 2:", controls["h_min2"])
            layout.addRow("Hue Max 2:", controls["h_max2"])

        # S sliders
        s_min, s_max = int(color_def["sat"][0]), int(color_def["sat"][1])
        controls["s_min"] = self.create_slider(0, 255, s_min)
        controls["s_max"] = self.create_slider(0, 255, s_max)
        layout.addRow("Sat Min:", controls["s_min"])
        layout.addRow("Sat Max:", controls["s_max"])

        # V sliders
        v_min, v_max = int(color_def["val"][0]), int(color_def["val"][1])
        controls["v_min"] = self.create_slider(0, 255, v_min)
        controls["v_max"] = self.create_slider(0, 255, v_max)
        layout.addRow("Val Min:", controls["v_min"])
        layout.addRow("Val Max:", controls["v_max"])

        self.color_controls[name] = controls

    def update_frame(self):
        ret, image = self.cap.read()
        if not ret:
            print("Failed to get frame")
            return

        image = cv2.flip(image, 1)
        output_image = image.copy()

        # Retrieve current values
        dp = self.dp_spinbox.value()
        min_dist = self.min_dist_slider.value()
        param1 = self.param1_slider.value()
        param2 = self.param2_slider.value()
        min_radius = self.min_radius_slider.value()
        max_radius = self.max_radius_slider.value()
        area_threshold = self.area_thresh_spinbox.value()

        kernel = np.ones((5, 5), np.uint8)

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.medianBlur(gray, 5)

        circles = cv2.HoughCircles(
            gray_blurred,
            cv2.HOUGH_GRADIENT,
            dp=dp,
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius
        )

        status_text = "FAILURE (No Target)"
        status_color = (0, 0, 255)
        detections = {c["name"]: False for c in self.color_defs}
        isolated_circle_display = np.zeros((200, 200, 3), dtype=np.uint8)

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            (x, y, r) = circles[0]

            circle_mask = np.zeros(image.shape[:2], dtype="uint8")
            cv2.circle(circle_mask, (x, y), r, 255, -1)
            isolated_circle = cv2.bitwise_and(image, image, mask=circle_mask)

            hsv_isolated = cv2.cvtColor(isolated_circle, cv2.COLOR_BGR2HSV)

            total_area = math.pi * (r ** 2)

            # For each color, build mask from 1 or 2 hue ranges + S/V ranges
            for c in self.color_defs:
                name = c["name"]
                ctrl = self.color_controls[name]

                # First hue range
                lower1 = np.array([ctrl["h_min"].value(), ctrl["s_min"].value(), ctrl["v_min"].value()])
                upper1 = np.array([ctrl["h_max"].value(), ctrl["s_max"].value(), ctrl["v_max"].value()])
                mask = cv2.inRange(hsv_isolated, lower1, upper1)

                # Optional second range
                if "h_min2" in ctrl and "h_max2" in ctrl:
                    lower2 = np.array([ctrl["h_min2"].value(), ctrl["s_min"].value(), ctrl["v_min"].value()])
                    upper2 = np.array([ctrl["h_max2"].value(), ctrl["s_max"].value(), ctrl["v_max"].value()])
                    mask2 = cv2.inRange(hsv_isolated, lower2, upper2)
                    mask = cv2.bitwise_or(mask, mask2)

                clean_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                detections[name] = check_color_percentage(clean_mask, total_area, area_threshold)

            detection_count = sum(detections.values())

            # success policy: at least ceil(2/3 * number_of_colors)
            needed = int(math.ceil(len(self.color_defs) * 2.0 / 3.0))
            if detection_count >= needed:
                status_text = "SUCCESS"
                status_color = (0, 255, 0)
            else:
                status_text = "FAILURE (Target Seen)"
                status_color = (0, 165, 255)

            # draw circle
            cv2.circle(output_image, (x, y), r, status_color, 4)
            cv2.circle(output_image, (x, y), 2, (0, 128, 255), 3)

            # update small isolated view
            isolated_circle_display = cv2.resize(isolated_circle, (200, 200))

        # display text
        cv2.putText(output_image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)

        # Show each color detection in order
        y0 = 60
        for i, c in enumerate(self.color_defs):
            name = c["name"]
            val = detections[name]
            cv2.putText(output_image, f"{name}:{val}", (10, y0 + i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, cv2.LINE_AA)

        self.display_image(output_image, self.video_label)
        self.display_image(isolated_circle_display, self.isolated_label)

    def display_image(self, img, label_widget):
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        bytes_per_line = ch * w
        q_img = QImage(img_rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        label_widget.setPixmap(pixmap.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def save_parameters(self):
        distance = self.distance_input.text()

        params = {
            "distance": distance,
            "area_threshold": self.area_thresh_spinbox.value(),
            "dp": self.dp_spinbox.value(),
            "min_dist": self.min_dist_slider.value(),
            "param1": self.param1_slider.value(),
            "param2": self.param2_slider.value(),
            "min_radius": self.min_radius_slider.value(),
            "max_radius": self.max_radius_slider.value(),
        }

        # Add per-color params
        for c in self.color_defs:
            name = c["name"]
            keybase = sanitize_key(name)
            ctrl = self.color_controls[name]

            params[f"{keybase}_h_min"] = ctrl["h_min"].value()
            params[f"{keybase}_h_max"] = ctrl["h_max"].value()
            if "h_min2" in ctrl and "h_max2" in ctrl:
                params[f"{keybase}_h_min2"] = ctrl["h_min2"].value()
                params[f"{keybase}_h_max2"] = ctrl["h_max2"].value()
            params[f"{keybase}_s_min"] = ctrl["s_min"].value()
            params[f"{keybase}_s_max"] = ctrl["s_max"].value()
            params[f"{keybase}_v_min"] = ctrl["v_min"].value()
            params[f"{keybase}_v_max"] = ctrl["v_max"].value()

        datestr = datetime.now().strftime("%d%b%Y").upper()
        base = f"{datestr}_"
        count = 1
        while True:
            filename = f"{base}{count}_params.csv"
            if not os.path.isfile(filename):
                break
            count += 1

        header = list(params.keys())
        values = list(params.values())

        try:
            with open(filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
                writer.writerow(values)
            QMessageBox.information(self, "Success", f"Parameters saved to {filename}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not save file: {e}")

    def closeEvent(self, event):
        if hasattr(self, "timer") and self.timer is not None:
            self.timer.stop()
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
        cv2.destroyAllWindows()
        print("Application closed.")
        event.accept()

if __name__ == "__main__":
    # optional YAML path as first argument
    yaml_path = "colors/test1.yaml"
    if len(sys.argv) >= 2:
        yaml_path = sys.argv[1]
    app = QApplication(sys.argv[:1])  # avoid passing YAML path into Qt
    window = ControlWindow(yaml_path=yaml_path)
    window.show()
    sys.exit(app.exec_())
