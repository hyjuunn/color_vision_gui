import sys
import cv2
import numpy as np
import math
import csv
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QLabel, QVBoxLayout, QHBoxLayout, QPushButton, QSlider, QTabWidget, QSpinBox, QDoubleSpinBox, QLineEdit, QFormLayout, QMessageBox)
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from datetime import datetime

def check_color_percentage(mask, area_total, area_threshold=0.20):
    num_pixels = cv2.countNonZero(mask)
    if area_total == 0:
        return False
    
    p = num_pixels / area_total
    
    if p >= area_threshold:
        return True
    return False

# app window
class ControlWindow(QMainWindow):

    # def __init__(self):
    #     super().__init__()
    #     self.setWindowTitle("color detection")
    #     self.setGeometry(100, 100, 1200, 700)

    #     # opencv
    #     self.cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)
    #     if not self.cap.isOpened():
    #         print("Error opening webcam")
    #         return
            
    #     self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    #     self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    #     # build gui
    #     self.init_ui()

    #     # set up timer for updating the frame (33ms)
    #     self.timer = QTimer(self)
    #     # call update_frame func when timer ticks
    #     self.timer.timeout.connect(self.update_frame)
    #     self.timer.start(33)

    def __init__(self):
        """mac"""
        super().__init__()
        self.setWindowTitle("color detection")
        self.setGeometry(100, 100, 1200, 700)

        self.cap = None
        for idx in (0,1):  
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
        self.init_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(33)

    def init_ui(self):
        # gui layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        # stacks side by side
        main_layout = QHBoxLayout(central_widget)

        # left
        # stacks vertically
        video_layout = QVBoxLayout()
        self.video_label = QLabel(self)


        # for now fixed
        #self.video_label.setFixedSize(self.frame_width, self.frame_height)
        self.video_label.setFixedSize(640, 360)
        self.video_label.setStyleSheet("background-color: #333; border: 1px solid #555;")
        video_layout.addWidget(self.video_label)
        
        # isolated view below main
        self.isolated_label = QLabel(self)
        self.isolated_label.setFixedSize(200, 200)
        self.isolated_label.setStyleSheet("background-color: #000; border: 1px solid #555;")
        self.isolated_label.setAlignment(Qt.AlignCenter)
        video_layout.addWidget(self.isolated_label)

        main_layout.addLayout(video_layout, 2)

        # controls at right side
        controls_layout = QVBoxLayout()
        
        # tabs for controls
        tabs = QTabWidget()
        self.tab_detection = QWidget()
        self.tab_red = QWidget()
        self.tab_green = QWidget()
        self.tab_blue = QWidget()

        tabs.addTab(self.tab_detection, "Detection")
        tabs.addTab(self.tab_red, "Red Filter")
        tabs.addTab(self.tab_green, "Green Filter")
        tabs.addTab(self.tab_blue, "Blue Filter")

        self.create_detection_tab()
        self.create_color_tab(self.tab_red, "Red", [0, 10], [170, 179], [70, 255], [50, 255])
        self.create_color_tab(self.tab_green, "Green", [40, 80], None, [70, 255], [50, 255])
        self.create_color_tab(self.tab_blue, "Blue", [100, 140], None, [70, 255], [50, 255])

        controls_layout.addWidget(tabs)
        
        # save &distance
        save_layout = QFormLayout()
        
        self.distance_input = QLineEdit("10m") 
        save_layout.addRow("Distance:", self.distance_input)
        
        self.save_button = QPushButton("Save Working Parameters")
        self.save_button.clicked.connect(self.save_parameters)
        controls_layout.addLayout(save_layout)
        controls_layout.addWidget(self.save_button)

        main_layout.addLayout(controls_layout, 1)

    def create_slider(self, min_val, max_val, initial_val):
        # helper for slider
        slider = QSlider(Qt.Horizontal)
        slider.setRange(min_val, max_val)
        slider.setValue(initial_val)
        return slider

    def create_detection_tab(self):
        # detection tab
        layout = QFormLayout(self.tab_detection)
        
        # HoughCircle parameters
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

    def create_color_tab(self, tab, name, h_range, h_range2, s_range, v_range):
        layout = QFormLayout(tab)
        
        # sliders are stored in a dictionary on the object
        # HUE Range 1
        setattr(self, f"{name}_h_min", self.create_slider(0, 179, h_range[0]))
        setattr(self, f"{name}_h_max", self.create_slider(0, 179, h_range[1]))
        layout.addRow(f"Hue Min:", getattr(self, f"{name}_h_min"))
        layout.addRow(f"Hue Max:", getattr(self, f"{name}_h_max"))

        # HUE Range 2 (Only for Red)
        if h_range2:
            setattr(self, f"{name}_h_min2", self.create_slider(0, 179, h_range2[0]))
            setattr(self, f"{name}_h_max2", self.create_slider(0, 179, h_range2[1]))
            layout.addRow(f"Hue Min 2:", getattr(self, f"{name}_h_min2"))
            layout.addRow(f"Hue Max 2:", getattr(self, f"{name}_h_max2"))
        
        # SATURATION Range
        setattr(self, f"{name}_s_min", self.create_slider(0, 255, s_range[0]))
        setattr(self, f"{name}_s_max", self.create_slider(0, 255, s_range[1]))
        layout.addRow(f"Sat Min:", getattr(self, f"{name}_s_min"))
        layout.addRow(f"Sat Max:", getattr(self, f"{name}_s_max"))
        
        # VALUE Range
        setattr(self, f"{name}_v_min", self.create_slider(0, 255, v_range[0]))
        setattr(self, f"{name}_v_max", self.create_slider(0, 255, v_range[1]))
        layout.addRow(f"Val Min:", getattr(self, f"{name}_v_min"))
        layout.addRow(f"Val Max:", getattr(self, f"{name}_v_max"))

    def update_frame(self):
        ret, image = self.cap.read()
        if not ret:
            print("Failed to get frame")
            return
            
        image = cv2.flip(image, 1)
        output_image = image.copy()

        # retrieve current value from gui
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
        detections = [False, False, False]
        isolated_circle_display = np.zeros((200, 200, 3), dtype=np.uint8)

        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            (x, y, r) = circles[0]
            
            circle_mask = np.zeros(image.shape[:2], dtype="uint8")
            cv2.circle(circle_mask, (x, y), r, 255, -1)
            isolated_circle = cv2.bitwise_and(image, image, mask=circle_mask)

            hsv_isolated = cv2.cvtColor(isolated_circle, cv2.COLOR_BGR2HSV)
            
            # get HSV values from sliders
            # Red
            lower_red1 = np.array([self.Red_h_min.value(), self.Red_s_min.value(), self.Red_v_min.value()])
            upper_red1 = np.array([self.Red_h_max.value(), self.Red_s_max.value(), self.Red_v_max.value()])
            lower_red2 = np.array([self.Red_h_min2.value(), self.Red_s_min.value(), self.Red_v_min.value()])
            upper_red2 = np.array([self.Red_h_max2.value(), self.Red_s_max.value(), self.Red_v_max.value()])
            # Green
            lower_green = np.array([self.Green_h_min.value(), self.Green_s_min.value(), self.Green_v_min.value()])
            upper_green = np.array([self.Green_h_max.value(), self.Green_s_max.value(), self.Green_v_max.value()])
            # Blue
            lower_blue = np.array([self.Blue_h_min.value(), self.Blue_s_min.value(), self.Blue_v_min.value()])
            upper_blue = np.array([self.Blue_h_max.value(), self.Blue_s_max.value(), self.Blue_v_max.value()])

            # Create masks
            mask_red1 = cv2.inRange(hsv_isolated, lower_red1, upper_red1)
            mask_red2 = cv2.inRange(hsv_isolated, lower_red2, upper_red2)
            mask_red = cv2.bitwise_or(mask_red1, mask_red2)
            mask_green = cv2.inRange(hsv_isolated, lower_green, upper_green)
            mask_blue = cv2.inRange(hsv_isolated, lower_blue, upper_blue)

            # Clean masks
            clean_mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
            clean_mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
            clean_mask_blue = cv2.morphologyEx(mask_blue, cv2.MORPH_OPEN, kernel)
            
            # percentage check
            total_area = math.pi * (r ** 2)
            is_red_found = check_color_percentage(clean_mask_red, total_area, area_threshold)
            is_green_found = check_color_percentage(clean_mask_green, total_area, area_threshold)
            is_blue_found = check_color_percentage(clean_mask_blue, total_area, area_threshold)
            detections = [is_red_found, is_green_found, is_blue_found]
            detection_count = sum(detections)

            # update status
            if detection_count >= 2:
                status_text = "SUCCESS"
                status_color = (0, 255, 0)
            else:
                status_text = "FAILURE (Target Seen)"
                status_color = (0, 165, 255)

            # draw on output
            cv2.circle(output_image, (x, y), r, status_color, 4)
            cv2.circle(output_image, (x, y), 2, (0, 128, 255), 3)
            
            # update the small isolated view
            isolated_circle_display = cv2.resize(isolated_circle, (200, 200))

        # display results
        # Add text to the main output
        (r_found, g_found, b_found) = detections
        cv2.putText(output_image, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)
        cv2.putText(output_image, f"R:{r_found}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.putText(output_image, f"G:{g_found}", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(output_image, f"B:{b_found}", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2, cv2.LINE_AA)
        
        # Convert OpenCV image (BGR) to Qt image (RGB)
        self.display_image(output_image, self.video_label)
        self.display_image(isolated_circle_display, self.isolated_label)

    def display_image(self, img, label_widget):
        """Converts an OpenCV image to QPixmap and displays it on a QLabel"""
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Get image properties
        height, width, channel = img_rgb.shape
        bytes_per_line = channel * width
        
        # Create QImage
        q_img = QImage(img_rgb.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # Create QPixmap and set it to the label
        pixmap = QPixmap.fromImage(q_img)
        label_widget.setPixmap(pixmap.scaled(label_widget.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def save_parameters(self):
        # saves all current GUI parameters to a CSV file
        distance = self.distance_input.text() 
        
        # Get all other parameters
        params = {
            "distance": distance,
            "area_threshold": self.area_thresh_spinbox.value(),
            "dp": self.dp_spinbox.value(),
            "min_dist": self.min_dist_slider.value(),
            "param1": self.param1_slider.value(),
            "param2": self.param2_slider.value(),
            "min_radius": self.min_radius_slider.value(),
            "max_radius": self.max_radius_slider.value(),
            "red_h_min": self.Red_h_min.value(),
            "red_h_max": self.Red_h_max.value(),
            "red_h_min2": self.Red_h_min2.value(),
            "red_h_max2": self.Red_h_max2.value(),
            "red_s_min": self.Red_s_min.value(),
            "red_s_max": self.Red_s_max.value(),
            "red_v_min": self.Red_v_min.value(),
            "red_v_max": self.Red_v_max.value(),
            "green_h_min": self.Green_h_min.value(),
            "green_h_max": self.Green_h_max.value(),
            "green_s_min": self.Green_s_min.value(),
            "green_s_max": self.Green_s_max.value(),
            "green_v_min": self.Green_v_min.value(),
            "green_v_max": self.Green_v_max.value(),
            "blue_h_min": self.Blue_h_min.value(),
            "blue_h_max": self.Blue_h_max.value(),
            "blue_s_min": self.Blue_s_min.value(),
            "blue_s_max": self.Blue_s_max.value(),
            "blue_v_min": self.Blue_v_min.value(),
            "blue_v_max": self.Blue_v_max.value()
        }
        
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
        self.timer.stop()
        self.cap.release()
        cv2.destroyAllWindows()
        print("Application closed.")
        event.accept()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = ControlWindow()
    window.show()
    sys.exit(app.exec_())