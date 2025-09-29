import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt

# --- Cấu hình dữ liệu và mô hình ---
DATA_DIR = 'currency_dataset'  # Thư mục gốc chứa các mệnh giá tiền
IMG_SIZE = (64, 64)           # Kích thước ảnh đầu vào cho mô hình (Width, Height)
MODEL_OUTPUT_PATH = 'nhan_dien_tien_cnn.h5' # Tên file mô hình CNN sẽ được lưu

# Hàm tiền xử lý ảnh
def preprocess_image_for_training(image_path, target_size):
    """
    Tải ảnh, thay đổi kích thước và chuẩn hóa pixel.
    """
    img = cv2.imread(image_path)
    if img is None:
        print(f"Warning: Could not read image {image_path}. Skipping.")
        return None

    # Chuyển đổi sang RGB (TensorFlow/Keras thường mong đợi RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Thay đổi kích thước ảnh
    img_resized = cv2.resize(img_rgb, target_size)

    # Chuẩn hóa giá trị pixel từ [0, 255] về [0, 1]
    img_normalized = img_resized.astype('float32') / 255.0
    
    return img_normalized

def load_currency_data(data_dir, target_size):
    """
    Tải và tiền xử lý dữ liệu từ các thư mục mệnh giá tiền.
    """
    images = []
    labels = []
    class_names = sorted(os.listdir(data_dir))
    
    # Lọc chỉ các thư mục (loại bỏ file .zip hoặc các file khác)
    class_names = [name for name in class_names if os.path.isdir(os.path.join(data_dir, name))]

    print(f"Các lớp mệnh giá tiền tìm thấy: {class_names}")

    if not class_names:
        raise ValueError(f"Không tìm thấy thư mục mệnh giá tiền nào trong '{data_dir}'. "
                         "Vui lòng kiểm tra lại cấu trúc thư mục.")

    for i, class_name in enumerate(class_names):
        class_path = os.path.join(data_dir, class_name)
        if os.path.isdir(class_path):
            print(f"Đang xử lý thư mục: {class_name} ({i+1}/{len(class_names)})")
            for filename in os.listdir(class_path):
                if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                    image_path = os.path.join(class_path, filename)
                    processed_image = preprocess_image_for_training(image_path, target_size)
                    if processed_image is not None:
                        images.append(processed_image)
                        labels.append(class_name)
    
    return np.array(images), np.array(labels), class_names

# --- Bước 1: Chuẩn bị dữ liệu ---
print("Bắt đầu tải và tiền xử lý dữ liệu tiền tệ...")
X, y, class_names = load_currency_data(DATA_DIR, IMG_SIZE)

if len(X) == 0:
    print("Không tìm thấy dữ liệu ảnh tiền tệ hợp lệ. Vui lòng kiểm tra lại thư mục và ảnh.")
    exit()

print(f"Tổng số ảnh tiền tệ đã xử lý: {len(X)}")
print(f"Số lượng lớp (mệnh giá): {len(class_names)}")
print(f"Tên các lớp: {class_names}")

# Mã hóa nhãn văn bản thành số nguyên
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
num_classes = len(class_names)

# Mã hóa nhãn thành one-hot encoding
y_categorical = to_categorical(y_encoded, num_classes=num_classes)

# Chia dữ liệu thành tập huấn luyện và tập kiểm tra
# Sử dụng stratify để đảm bảo tỷ lệ các mệnh giá được giữ nguyên
X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42, stratify=y_encoded)

print(f"Kích thước tập huấn luyện: {X_train.shape}, {y_train.shape}")
print(f"Kích thước tập kiểm tra: {X_test.shape}, {y_test.shape}")

# --- Bước 2: Xây dựng mô hình CNN ---
# Input shape sẽ là (IMG_SIZE[0], IMG_SIZE[1], 3) ví dụ (64, 64, 3)
model = Sequential([
    # Lớp tích chập đầu tiên
    Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    MaxPooling2D((2, 2)),
    # Lớp tích chập thứ hai
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    # Lớp tích chập thứ ba
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    # Làm phẳng đầu ra của lớp tích chập để đưa vào lớp Dense
    Flatten(),
    # Lớp Dropout để tránh overfitting
    Dropout(0.5), # Tắt ngẫu nhiên 50% nơ-ron trong quá trình huấn luyện
    # Các lớp Dense (fully connected)
    Dense(128, activation='relu'),
    Dense(num_classes, activation='softmax') # Lớp đầu ra với softmax cho phân loại đa lớp
])

# --- Bước 3: Huấn luyện mô hình ---
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

print("\nBắt đầu huấn luyện mô hình CNN nhận diện tiền tệ...")
history = model.fit(X_train, y_train, 
                    epochs=70,         # Số lượng epoch có thể cần nhiều hơn tùy vào độ phức tạp của dữ liệu
                    batch_size=32,     # Kích thước batch
                    validation_split=0.1, # 10% tập huấn luyện dùng làm tập xác thực
                    verbose=1)         # Hiển thị tiến trình huấn luyện

# --- Bước 4: Đánh giá và lưu mô hình ---
print("\nĐánh giá mô hình trên tập kiểm tra...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Độ chính xác trên tập kiểm tra: {accuracy*100:.2f}%")

# Lưu mô hình đã huấn luyện
model.save(MODEL_OUTPUT_PATH)
print(f"Mô hình CNN đã được lưu vào '{MODEL_OUTPUT_PATH}'")

# --- Trực quan hóa kết quả huấn luyện (tùy chọn) ---
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Accuracy over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Loss over Epochs')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()