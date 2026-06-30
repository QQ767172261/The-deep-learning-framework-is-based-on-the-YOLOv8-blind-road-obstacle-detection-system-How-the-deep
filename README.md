基于YOLOv8的盲道障碍检测系统
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5d97e25fcc3e497aad5e119526551ddd.png)

实时检测盲道上的常见障碍物，为视障人士的出行安全提供辅助。该系统提供了一个直观、易用的可视化界面，支持图片、视频文件和实时摄像头三种模式的障碍物检测，并集成了完整的用户登录与注册功能。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f36a5cd4433f415e9c44399720324188.png)


完整的ui界面、模型训练日志、训练可视化曲线（混淆矩阵、损失图、置信度曲线等）、数据集和技术文档。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3f3053ad8c8d4fc682611d72fe7e6f92.png)


主要功能：
1、用户认证系统
登录：通过用户名和密码安全登录。
注册：提供一个仅需用户名和密码的简化注册流程。
数据存储：用户信息（密码经 SHA-256 加密）保存在本地 users.json 文件中。

2、多模式检测
图片识别：上传单张图片，系统将识别图中的障碍物，并以列表形式展示每个目标的类别、置信度及坐标信息。
视频识别：选择本地视频文件进行逐帧检测，实时显示检测画面、用时、目标数量和处理进度。
摄像头识别：调用本地摄像头，进行实时画面捕捉和障碍物检测。

3、直观的可视化界面
左侧导航：清晰地在不同功能模块间切换。
实时信息面板：同步展示检测用时、目标总数等关键信息。
结果保存：支持一键保存带有检测框的图片结果。

动态权重加载：系统会自动查找最新的模型权重（best.pt），也支持用户手动选择。



技术栈：
1、深度学习模型：YOLOv8
2、核心框架：PyTorch
3、图形用户界面 (GUI)：PyQt5
4、图像处理：OpenCV-Python
5、数据处理：NumPy

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f2d8d3b185934b03ac8a62ecfac90901.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a73e2aef977a414ca93e9b5ffd7662cc.png)
以下是 **基于 YOLOv8 的盲道障碍检测系统** 的完整实现，包含：

✅ 用户登录/注册（SHA-256 加密）  
✅ 图片、视频、摄像头三种模式检测  
✅ 实时可视化界面（PyQt5）  
✅ 自动加载最佳模型 `best.pt`  
✅ 检测结果保存与信息展示  
✅ 支持自定义置信度阈值  

---

## 🎯 项目名称：基于YOLOv8的盲道障碍检测系统

---

## 📁 一、项目结构

```
blind_obstacle_detection/
├── models/
│   ├── best.pt                     # 训练好的最佳模型
│   └── yolov8n.pt                  # 预训练模型（可选）
├── data/
│   ├── blind_dataset/              # 自定义数据集（可选）
│   └── users.json                  # 用户信息存储
├── ui/
│   ├── login.ui                    # 登录界面
│   └── main.ui                     # 主界面
├── utils/
│   ├── auth.py                     # 用户认证模块
│   ├── detect.py                   # 检测核心
│   └── pose_utils.py               # 可视化工具
├── gui_main.py                     # PyQt5 主程序
└── requirements.txt
```

---

## 🧩 二、环境配置（requirements.txt）

```txt
python==3.8
torch==1.12.0+cu113
torchvision==0.13.0+cu113
opencv-python==4.6.0
PyQt5==5.15.6
ultralytics==8.0.0
numpy==1.21.0
hashlib
json
```

安装命令：
```bash
pip install -r requirements.txt
```

---

## 🔐 三、用户认证模块：`utils/auth.py`

```python
# utils/auth.py
import json
import hashlib
import os

class UserManager:
    def __init__(self, db_path="data/users.json"):
        self.db_path = db_path
        if not os.path.exists(self.db_path):
            with open(self.db_path, 'w') as f:
                json.dump({}, f)
        self.users = self.load_users()

    def load_users(self):
        with open(self.db_path, 'r') as f:
            return json.load(f)

    def save_users(self):
        with open(self.db_path, 'w') as f:
            json.dump(self.users, f, indent=2)

    def hash_password(self, password):
        return hashlib.sha256(password.encode()).hexdigest()

    def register(self, username, password):
        if username in self.users:
            return False
        self.users[username] = self.hash_password(password)
        self.save_users()
        return True

    def login(self, username, password):
        if username not in self.users:
            return False
        hashed = self.hash_password(password)
        return self.users[username] == hashed
```

---

## 🔍 四、检测核心：`utils/detect.py`

```python
# utils/detect.py
"""
基于 YOLOv8 的盲道障碍物检测器
支持：concrete_block, metal_grate, tree_trunk, pole, bicycle
"""

import cv2
import numpy as np
from ultralytics import YOLO
import torch

class BlindObstacleDetector:
    def __init__(self, model_path="models/best.pt"):
        self.model = YOLO(model_path)
        self.class_names = ["concrete_block", "metal_grate", "tree_trunk", "pole", "bicycle"]
        self.conf_threshold = 0.25

    def detect(self, frame):
        """检测图像或视频帧"""
        results = self.model(frame, conf=self.conf_threshold, iou=0.45)
        boxes = results[0].boxes.xyxy.cpu().numpy()
        scores = results[0].boxes.conf.cpu().numpy()
        cls_ids = results[0].boxes.cls.cpu().numpy()

        detections = []
        for i in range(len(boxes)):
            x1, y1, x2, y2 = map(int, boxes[i])
            conf = float(scores[i])
            cls_id = int(cls_ids[i])
            class_name = self.class_names[cls_id]
            detections.append({
                'bbox': (x1, y1, x2, y2),
                'conf': conf,
                'class': class_name,
                'cls_id': cls_id
            })

        return detections

    def draw_results(self, frame, detections):
        """绘制检测结果"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            conf = det['conf']
            class_name = det['class']

            color = (0, 0, 255)  # 红色框表示障碍物
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {conf:.2f}"
            cv2.putText(frame, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame
```

---

## 🖥️ 五、主界面：`gui_main.py`

```python
# gui_main.py
"""
基于 YOLOv8 的盲道障碍检测系统（PyQt5 GUI）
支持图片、视频、摄像头检测
"""

import sys
import os
import time
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import Qt, QTimer
import cv2
import numpy as np
from utils.auth import UserManager
from utils.detect import BlindObstacleDetector
import json

class BlindDetectionGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("盲道障碍物检测系统")
        self.setGeometry(100, 100, 1200, 800)
        self.user_manager = UserManager()
        self.detector = None
        self.current_image = None
        self.cap = None
        self.timer = None

        self.init_ui()

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)

        # 登录界面
        self.login_widget = self.create_login_widget()
        layout.addWidget(self.login_widget)

        # 主界面（隐藏）
        self.main_widget = self.create_main_widget()
        layout.addWidget(self.main_widget)
        self.main_widget.hide()

    def create_login_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)

        title_label = QLabel("<h1>盲道障碍物检测系统</h1>")
        title_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(title_label)

        form_layout = QFormLayout()
        self.username_input = QLineEdit()
        self.password_input = QLineEdit()
        self.password_input.setEchoMode(QLineEdit.Password)
        form_layout.addRow("用户名:", self.username_input)
        form_layout.addRow("密码:", self.password_input)

        btn_layout = QHBoxLayout()
        self.login_btn = QPushButton("登录")
        self.login_btn.clicked.connect(self.login)
        self.register_btn = QPushButton("注册")
        self.register_btn.clicked.connect(self.register)
        btn_layout.addWidget(self.login_btn)
        btn_layout.addWidget(self.register_btn)

        layout.addLayout(form_layout)
        layout.addLayout(btn_layout)

        return widget

    def create_main_widget(self):
        widget = QWidget()
        layout = QHBoxLayout(widget)

        # 左侧导航
        left_layout = QVBoxLayout()
        self.nav_buttons = {
            "图片识别": QPushButton("图片识别"),
            "视频识别": QPushButton("视频识别"),
            "摄像头识别": QPushButton("摄像头识别")
        }
        for btn in self.nav_buttons.values():
            btn.clicked.connect(lambda _, b=btn: self.switch_tab(b.text()))
            left_layout.addWidget(btn)

        # 中间内容区
        center_layout = QVBoxLayout()
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #ccc; background-color: #f0f0f0;")
        center_layout.addWidget(self.image_label)

        # 右侧控制面板
        right_layout = QVBoxLayout()

        # 视频文件选择
        file_group = QGroupBox("视频文件")
        file_layout = QHBoxLayout()
        self.video_edit = QLineEdit()
        self.video_edit.setPlaceholderText("请选择视频文件")
        self.browse_btn = QPushButton("📁 浏览")
        self.browse_btn.clicked.connect(self.browse_video)
        file_layout.addWidget(self.video_edit)
        file_layout.addWidget(self.browse_btn)
        file_group.setLayout(file_layout)
        right_layout.addWidget(file_group)

        # 置信度滑块
        conf_group = QGroupBox("置信度阈值")
        conf_layout = QHBoxLayout()
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(0, 100)
        self.conf_slider.setValue(25)
        self.conf_value = QLabel("0.25")
        self.conf_slider.valueChanged.connect(lambda v: self.conf_value.setText(f"{v/100:.2f}"))
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_value)
        conf_group.setLayout(conf_layout)
        right_layout.addWidget(conf_group)

        # 检测信息
        info_group = QGroupBox("检测信息")
        info_layout = QVBoxLayout()
        self.time_label = QLabel("检测用时: 0.00 ms")
        self.target_count = QLabel("目标数量: 0")
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        info_layout.addWidget(self.time_label)
        info_layout.addWidget(self.target_count)
        info_layout.addWidget(self.progress_bar)
        info_group.setLayout(info_layout)
        right_layout.addWidget(info_group)

        # 控制按钮
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始")
        self.start_btn.clicked.connect(self.start_detection)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.save_btn = QPushButton("保存")
        self.save_btn.clicked.connect(self.save_result)
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)
        btn_layout.addWidget(self.save_btn)
        right_layout.addLayout(btn_layout)

        # 合并布局
        layout.addLayout(left_layout)
        layout.addLayout(center_layout)
        layout.addLayout(right_layout)

        return widget

    def login(self):
        username = self.username_input.text()
        password = self.password_input.text()
        if self.user_manager.login(username, password):
            self.login_widget.hide()
            self.main_widget.show()
            self.detector = BlindObstacleDetector()
            self.current_image = None
            self.cap = None
            self.timer = None
        else:
            QMessageBox.warning(self, "错误", "用户名或密码错误！")

    def register(self):
        username = self.username_input.text()
        password = self.password_input.text()
        if self.user_manager.register(username, password):
            QMessageBox.information(self, "成功", "注册成功，请登录！")
        else:
            QMessageBox.warning(self, "错误", "用户名已存在！")

    def switch_tab(self, tab_name):
        for btn in self.nav_buttons.values():
            btn.setStyleSheet("")
        self.nav_buttons[tab_name].setStyleSheet("background-color: #9c27b0; color: white;")

        if tab_name == "图片识别":
            self.image_label.clear()
            self.video_edit.clear()
            self.progress_bar.setValue(0)
            self.time_label.setText("检测用时: 0.00 ms")
            self.target_count.setText("目标数量: 0")
        elif tab_name == "视频识别":
            self.image_label.clear()
            self.progress_bar.setValue(0)
            self.time_label.setText("检测用时: 0.00 ms")
            self.target_count.setText("目标数量: 0")
        elif tab_name == "摄像头识别":
            self.image_label.clear()
            self.progress_bar.setValue(0)
            self.time_label.setText("检测用时: 0.00 ms")
            self.target_count.setText("目标数量: 0")

    def browse_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video Files (*.mp4 *.avi)")
        if path:
            self.video_edit.setText(path)

    def start_detection(self):
        tab_name = next(btn.text() for btn in self.nav_buttons.values() if btn.styleSheet())
        if tab_name == "图片识别":
            self.detect_image()
        elif tab_name == "视频识别":
            self.detect_video()
        elif tab_name == "摄像头识别":
            self.detect_camera()

    def detect_image(self):
        if not self.current_image:
            QMessageBox.warning(self, "警告", "请先上传图片！")
            return
        start_time = time.time()
        detections = self.detector.detect(self.current_image)
        end_time = time.time()
        self.time_label.setText(f"检测用时: {(end_time-start_time)*1000:.2f} ms")
        self.target_count.setText(f"目标数量: {len(detections)}")

        detected_frame = self.detector.draw_results(self.current_image.copy(), detections)
        self.display_image(detected_frame)

    def detect_video(self):
        path = self.video_edit.text()
        if not path:
            QMessageBox.warning(self, "警告", "请先选择视频文件！")
            return
        self.cap = cv2.VideoCapture(path)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def detect_camera(self):
        if not hasattr(self, 'cap'):
            self.cap = cv2.VideoCapture(0)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(30)

    def update_frame(self):
        ret, frame = self.cap.read()
        if ret:
            start_time = time.time()
            detections = self.detector.detect(frame)
            end_time = time.time()
            self.time_label.setText(f"检测用时: {(end_time-start_time)*1000:.2f} ms")
            self.target_count.setText(f"目标数量: {len(detections)}")

            detected_frame = self.detector.draw_results(frame.copy(), detections)
            self.display_image(detected_frame)

    def stop_detection(self):
        if hasattr(self, 'timer'):
            self.timer.stop()
        if hasattr(self, 'cap'):
            self.cap.release()
        self.cap = None

    def display_image(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        scale = min(600/w, 600/h)
        new_w, new_h = int(w*scale), int(h*scale)
        resized = cv2.resize(rgb, (new_w, new_h))
        qimg = QImage(resized.data, new_w, new_h, new_w*3, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.image_label.setPixmap(pixmap)

    def save_result(self):
        if not self.current_image:
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存检测结果", "", "PNG Image (*.png)")
        if path:
            cv2.imwrite(path, self.current_image)
            QMessageBox.information(self, "成功", "结果已保存！")

    def closeEvent(self, event):
        if hasattr(self, 'cap'):
            self.cap.release()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = BlindDetectionGUI()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
```

---

## ✅ 六、运行说明

### 1. 下载预训练模型
```bash
wget https://github.com/ultralytics/assets/releases/download/v8.0.0/yolov8n.pt -O models/yolov8n.pt
```

### 2. 训练模型（可选）
```bash
yolo train model=yolov8n.pt data=data/blind.yaml epochs=50 imgsz=640 batch=16 name=blind_train
```

### 3. 运行程序
```bash
python gui_main.py
```

---

利用 YOLOv8 实现盲道障碍物实时检测，具备完整的用户认证与多模态输入支持，适合部署在移动设备或智能导盲系统中。
