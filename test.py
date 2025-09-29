import os
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelEncoder

# Thư viện cho GUI
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QLineEdit, 
                             QMessageBox, QFrame, QSizePolicy)
from PyQt5.QtGui import QPixmap, QImage, QFont, QColor
from PyQt5.QtCore import Qt, QSize

# --- Cấu hình giống như khi huấn luyện mô hình tiền tệ ---
CURRENCY_DATA_DIR = 'currency_dataset' # Cần để LabelEncoder khởi tạo đúng
# Kích thước ảnh mà mô hình đã được huấn luyện (ví dụ: 128x128 pixel)
# Bạn cần thay đổi giá trị này cho phù hợp với kích thước bạn đã huấn luyện mô hình
IMG_WIDTH = 64 
IMG_HEIGHT = 64
IMG_CHANNELS = 3 # 3 kênh cho ảnh màu RGB/BGR

# Hàm tiền xử lý ảnh cho nhận diện tiền tệ
def preprocess_currency_image(image_path, target_width, target_height):
    """
    Tải ảnh, thay đổi kích thước và chuẩn hóa cho mô hình nhận diện tiền tệ.
    """
    img = cv2.imread(image_path)
    if img is None:
        return None, "Không thể đọc ảnh."

    # Chuyển đổi sang RGB nếu mô hình của bạn mong đợi RGB (TensorFlow/Keras thường dùng RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Thay đổi kích thước ảnh về kích thước mà mô hình đã được huấn luyện
    img_resized = cv2.resize(img_rgb, (target_width, target_height))

    # Chuẩn hóa giá trị pixel từ [0, 255] về [0, 1]
    img_normalized = img_resized.astype('float32') / 255.0
    
    return img_normalized, None

# Hàm dự đoán tiền tệ
def predict_currency(image_path, model, label_encoder, preprocess_func, target_width, target_height):
    """
    Dự đoán mệnh giá tiền trong một ảnh.
    """
    currency_data, error_msg = preprocess_func(image_path, target_width, target_height)
    if currency_data is not None:
        # Thêm một chiều batch (1, chiều cao, chiều rộng, kênh)
        currency_data = np.expand_dims(currency_data, axis=0) 
        
        # Thực hiện dự đoán
        prediction = model.predict(currency_data)[0]
        
        # Lấy chỉ số của lớp có xác suất cao nhất
        predicted_class_idx = np.argmax(prediction)
        
        # Chuyển đổi chỉ số thành tên lớp (mệnh giá)
        predicted_label = label_encoder.inverse_transform([predicted_class_idx])[0]
        
        # Lấy độ tin cậy của dự đoán
        confidence = prediction[predicted_class_idx]
        
        return predicted_label, confidence, None
    return None, None, error_msg


class CurrencyRecognitionApp(QWidget):
    def __init__(self):
        super().__init__()
        self.model = None
        self.label_encoder = None
        self.current_image_path = None
        self.initUI()
        self.load_resources()

    def initUI(self):
        self.setWindowTitle('Hệ Thống Nhận Diện Tiền Việt Nam Đồng (VND)')
        self.setGeometry(100, 100, 900, 700) # (x, y, width, height)
        
        # --- Layout chính ---
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)

        # --- Tiêu đề ứng dụng ---
        title_label = QLabel('ỨNG DỤNG NHẬN DIỆN TIỀN VIỆT NAM ĐỒNG')
        title_label.setFont(QFont('Segoe UI', 18, QFont.Weight.Bold))
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("color: #2c3e50; padding: 10px; background-color: #ecf0f1; border-radius: 8px;")
        main_layout.addWidget(title_label)

        # --- Phần chọn ảnh và đường dẫn ---
        path_layout = QHBoxLayout()
        self.path_input = QLineEdit()
        self.path_input.setPlaceholderText("Đường dẫn ảnh tiền...")
        self.path_input.setFont(QFont('Segoe UI', 10))
        self.path_input.setStyleSheet("padding: 8px; border: 1px solid #bdc3c7; border-radius: 5px;")
        
        self.browse_button = QPushButton('Chọn Ảnh Tiền')
        self.browse_button.setFont(QFont('Segoe UI', 10, QFont.Weight.Bold))
        self.browse_button.setStyleSheet("background-color: #3498db; color: white; padding: 8px 15px; border-radius: 5px;")
        self.browse_button.clicked.connect(self.browse_image)
        
        path_layout.addWidget(self.path_input)
        path_layout.addWidget(self.browse_button)
        main_layout.addLayout(path_layout)

        # --- Phần hiển thị ảnh và kết quả ---
        content_layout = QHBoxLayout()

        # Left side: Image Display
        image_frame = QFrame()
        image_frame.setFrameShape(QFrame.StyledPanel)
        image_frame.setStyleSheet("background-color: #ecf0f1; border: 1px solid #bdc3c7; border-radius: 8px;")
        image_layout = QVBoxLayout()
        
        self.image_label = QLabel("Chưa có ảnh tiền nào được chọn.")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFont(QFont('Segoe UI', 10, QFont.Weight.Light, True)) # Sử dụng True cho italic
        self.image_label.setStyleSheet("color: #7f8c8d; padding: 20px;")
        self.image_label.setScaledContents(True)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        image_layout.addWidget(self.image_label)
        image_frame.setLayout(image_layout)
        
        content_layout.addWidget(image_frame, 3) # Chiếm 3 phần chiều rộng

        # Right side: Results
        results_frame = QFrame()
        results_frame.setFrameShape(QFrame.StyledPanel)
        results_frame.setStyleSheet("background-color: #ecf0f1; border: 1px solid #bdc3c7; border-radius: 8px;")
        results_layout = QVBoxLayout()
        results_layout.setSpacing(10)

        results_title = QLabel('KẾT QUẢ NHẬN DIỆN TIỀN')
        results_title.setFont(QFont('Segoe UI', 14, QFont.Weight.Bold))
        results_title.setAlignment(Qt.AlignCenter)
        results_title.setStyleSheet("color: #2c3e50; padding: 10px; border-bottom: 1px solid #bdc3c7;")
        results_layout.addWidget(results_title)

        self.result_label = QLabel('Chưa có kết quả.')
        self.result_label.setFont(QFont('Segoe UI', 12))
        self.result_label.setStyleSheet("color: #34495e; padding: 10px;")
        self.result_label.setAlignment(Qt.AlignCenter)
        results_layout.addWidget(self.result_label)

        self.confidence_label = QLabel('Độ tin cậy: N/A')
        self.confidence_label.setFont(QFont('Segoe UI', 12))
        self.confidence_label.setStyleSheet("color: #34495e; padding: 5px;")
        self.confidence_label.setAlignment(Qt.AlignCenter)
        results_layout.addWidget(self.confidence_label)
        
        # Spacer để đẩy nội dung lên trên
        results_layout.addStretch(1)

        self.recognize_button = QPushButton('Nhận Diện Tiền')
        self.recognize_button.setFont(QFont('Segoe UI', 12, QFont.Weight.Bold))
        self.recognize_button.setStyleSheet("background-color: #2ecc71; color: white; padding: 12px 20px; border-radius: 8px;")
        self.recognize_button.clicked.connect(self.recognize_currency)
        results_layout.addWidget(self.recognize_button)

        results_frame.setLayout(results_layout)
        content_layout.addWidget(results_frame, 2) # Chiếm 2 phần chiều rộng

        main_layout.addLayout(content_layout)
        
        self.setLayout(main_layout)
        self.setStyleSheet("background-color: #f0f2f5;") # Màu nền tổng thể

    def load_resources(self):
        """Tải mô hình và khởi tạo LabelEncoder."""
        try:
            print("Đang tải mô hình nhận diện tiền tệ...")
            self.model = load_model('nhan_dien_tien_cnn.h5')
            print("Mô hình đã được tải thành công.")

            print("Đang chuẩn bị LabelEncoder cho tiền tệ...")
            if not os.path.exists(CURRENCY_DATA_DIR):
                QMessageBox.critical(self, "Lỗi Tài Nguyên", 
                                     f"Thư mục '{CURRENCY_DATA_DIR}' không tìm thấy. Không thể khởi tạo LabelEncoder chính xác.\n"
                                     "Vui lòng đảm bảo thư mục 'currency_dataset' nằm cùng cấp với test_currency.py.")
                self.close()
                return

            class_names_from_dir = sorted(os.listdir(CURRENCY_DATA_DIR))
            class_names_from_dir = [name for name in class_names_from_dir if os.path.isdir(os.path.join(CURRENCY_DATA_DIR, name))]

            if not class_names_from_dir:
                QMessageBox.critical(self, "Lỗi Tài Nguyên", 
                                     f"Không tìm thấy thư mục con nào trong '{CURRENCY_DATA_DIR}'.\n"
                                     "Vui lòng đảm bảo 'currency_dataset' chứa các thư mục mệnh giá tiền (ví dụ: '50000_vnd').")
                self.close()
                return

            self.label_encoder = LabelEncoder()
            self.label_encoder.fit(class_names_from_dir)
            print(f"LabelEncoder đã được khởi tạo với các lớp: {list(self.label_encoder.classes_)}")

        except Exception as e:
            QMessageBox.critical(self, "Lỗi Tải Tài Nguyên", f"Không thể tải mô hình hoặc khởi tạo LabelEncoder: {e}")
            self.close() # Đóng ứng dụng nếu có lỗi nghiêm trọng

    def browse_image(self):
        """Mở hộp thoại chọn ảnh và hiển thị ảnh."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Chọn Ảnh Tiền", "", 
                                                   "Ảnh (*.png *.jpg *.jpeg);;Tất cả Files (*)", options=options)
        if file_path:
            self.current_image_path = file_path
            self.path_input.setText(file_path)
            self.display_image(file_path)
            self.result_label.setText('Chưa có kết quả.')
            self.confidence_label.setText('Độ tin cậy: N/A')

    def display_image(self, path):
        """Hiển thị ảnh được chọn trên QLabel."""
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.image_label.setText("Không thể tải ảnh. Vui lòng chọn file ảnh hợp lệ.")
            self.image_label.setStyleSheet("color: red; padding: 20px;")
        else:
            scaled_pixmap = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.image_label.setPixmap(scaled_pixmap)
            self.image_label.setText("") 
            self.image_label.setStyleSheet("border: none;") 

    def recognize_currency(self):
        """Thực hiện nhận diện tiền tệ khi nhấn nút."""
        if self.model is None or self.label_encoder is None:
            QMessageBox.warning(self, "Cảnh báo", "Mô hình hoặc bộ mã hóa nhãn chưa được tải. Vui lòng khởi động lại ứng dụng.")
            return

        if not self.current_image_path:
            QMessageBox.warning(self, "Cảnh báo", "Vui lòng chọn một ảnh tiền trước khi nhận diện.")
            return

        print(f"Đang nhận diện tiền tệ trong ảnh: {self.current_image_path}")
        label, confidence, error_msg = predict_currency(self.current_image_path, self.model, self.label_encoder, 
                                                        preprocess_currency_image, IMG_WIDTH, IMG_HEIGHT)

        if error_msg:
            self.result_label.setText(f"Lỗi: {error_msg}")
            self.result_label.setStyleSheet("color: red; font-weight: bold; padding: 10px;")
            self.confidence_label.setText('Độ tin cậy: N/A')
        elif label:
            self.result_label.setText(f"<b>Mệnh giá:</b> {label.replace('_vnd', ' VND').upper()}")
            self.confidence_label.setText(f"<b>Độ tin cậy:</b> {confidence*100:.2f}%")
            self.result_label.setStyleSheet("color: #27ae60; font-size: 16px; padding: 10px;")
            self.confidence_label.setStyleSheet("color: #2980b9; font-size: 14px; padding: 5px;")
            
            if confidence < 0.7: # Ngưỡng tin cậy thấp
                self.result_label.setText(f"<b>Mệnh giá:</b> {label.replace('_vnd', ' VND').upper()} (Độ tin cậy thấp!)")
                self.result_label.setStyleSheet("color: #e67e22; font-size: 16px; padding: 10px;")

        else:
            self.result_label.setText("Không thể xử lý ảnh hoặc nhận diện tiền tệ.")
            self.confidence_label.setText('Độ tin cậy: N/A')
            self.result_label.setStyleSheet("color: #c0392b; font-weight: bold; padding: 10px;")


if __name__ == '__main__':
    app = QApplication([])
    window = CurrencyRecognitionApp()
    window.show()
    app.exec_()