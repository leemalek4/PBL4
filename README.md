# HƯỚNG DẪN CÀI ĐẶT VÀ CHẠY CHI TIẾT DỰ ÁN SALIENCY MAMBA

Mã nguồn này được phát triển dựa trên bài báo gốc **SaliencyMamba (AAAI 2025)**. Để đảm bảo mã nguồn gọn nhẹ khi đưa lên GitHub cũng như tránh các xung đột hệ điều hành khi chạy thử, em đã lược bỏ các thư mục nặng (Checkpoints đã train, Dataset và các file thư viện đã biên dịch sẵn).

Dưới đây là hướng dẫn cài đặt và chạy thử nghiệm chi tiết từng bước một dành cho thầy.

---

##  LINK THAM KHẢO & TÀI NGUYÊN
* **Bài báo gốc & GitHub tác giả:** [zhao-chunyu/SaliencyMamba](https://github.com/zhao-chunyu/SaliencyMamba)
* **Dataset TrafficGaze (Hugging Face):** [TrafficGaze Dataset](https://huggingface.co/datasets/springyu/TrafficGaze)
* **Dataset DrFixD_rainy (Hugging Face):** [DrFixD_rainy Dataset](https://huggingface.co/datasets/springyu/DrFixD_rainy)
* **Model (Nhóm  train sẵn):** [Google Driv](https://drive.google.com/drive/folders/1TmWt7VDt6CfdOiPQ5g6ju1aQ9TPqAZYR?usp=sharing) (Tải file `model_best_salmm.tar` và `model_best_salmm_v2 .tar`)

---

## I. YÊU CẦU HỆ THỐNG & CÀI ĐẶT MÔI TRƯỜNG

Mô hình dựa trên kiến trúc **Mamba (State Space Model)**, yêu cầu biên dịch trực tiếp các module CUDA trên hệ thống. 
* **Hệ điều hành khuyên dùng:** Linux (Ubuntu) để quá trình biên dịch thư viện Mamba không bị lỗi.
* **Phần cứng:** Máy tính có GPU NVIDIA hỗ trợ CUDA.
* **Môi trường:** Python 3.10+ và CUDA Toolkit phù hợp với phiên bản PyTorch.

### Các bước cài đặt chi tiết:
1. Mở Terminal tại thư mục gốc của dự án (`SaliencyMamba`).
2. Khởi tạo và kích hoạt môi trường ảo (ví dụ dùng `conda` hoặc `venv`):
   ```bash
   conda create -n salm python=3.10 -y
   conda activate salm
   ```
3. Cài đặt các thư viện cơ bản trong `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```
4. **Biên dịch và cài đặt các module CUDA lõi (Bắt buộc):**
   Do các file biên dịch sẵn (`.so`) đã được xóa để tránh xung đột phần cứng  cần chạy 2 lệnh sau để hệ thống tự động build lại thư viện tương thích với máy chạy:
   ```bash
   pip install -e utils/models/causal-conv1d
   pip install -e utils/models/mamba
   ```

---

## II. CHUẨN BỊ DỮ LIỆU & CHECKPOINT

1. **Chuẩn bị Dữ liệu:**
   * Tải bộ dữ liệu muốn chạy (ví dụ `TrafficGaze`) từ link Hugging Face ở trên.
   * Giải nén thư mục dữ liệu vào trong thư mục `datasets`. 
   * *Đảm bảo đường dẫn có cấu trúc:* `SaliencyMamba/datasets/TrafficGaze/trafficframe/...` và `SaliencyMamba/datasets/TrafficGaze/fixdata/...`
2. **Chuẩn bị Checkpoint (Model Weights):**
   * Tải file model đã train sẵn `model_best_salmm.tar` và `model_best_salmm_v2.tar` từ link Google Drive ở trên và đặt vào trong thư mục `ckpts/TrafficGaze/salmm_20260405-02:18:12`.
   * *Đảm bảo đường dẫn:* `SaliencyMamba/ckpts/TrafficGaze/salmm_20260405-02:18:12/model_best_salmm.tar` hoặc `SaliencyMamba/ckpts/DrFixD_rainy/salmm_v2_20260606-01:56:17/model_best_salmm_v2.tar` nếu dùng bộ `DrFixD_rainy`.

---

## III. HƯỚNG DẪN CHẠY CHI TIẾT (2 TRƯỜNG HỢP)

---

### TRƯỜNG HỢP 1: Chạy đánh giá & xem kết quả trực quan bằng MODEL ĐÃ TRAIN SẴN (Của )

ử dụng file model đã train sẵn để tiến hành đánh giá nhanh và trực quan hóa kết quả đầu ra (Saliency Map).

#### 1. Đánh giá nhanh trên Python (Tính toán các chỉ số CC, SIM, KLD, NSS, AUC):
Chạy lệnh sau trên Terminal:
```bash
python evaluate_metrics.py --network salmm --b 1 --g 0 --category TrafficGaze --root ./datasets/TrafficGaze --test_weight ./ckpts/TrafficGaze/salmm_20260405-02:18:12/model_best_salmm.tar
```
*(Kết quả các chỉ số đánh giá trung bình sẽ hiển thị trực tiếp trên màn hình Terminal sau khi chạy xong).*

#### 2. Trực quan hóa kết quả (Xuất ảnh Saliency Map):
Chạy lệnh sau để model dự đoán và vẽ bản đồ chú ý (Saliency Map) đè lên ảnh gốc:
```bash
python visualization.py --network salmm --b 1 --g 0 --category TrafficGaze --root ./datasets/TrafficGaze --test_weight ./ckpts/TrafficGaze/salmm_20260405-02:18:12/model_best_salmm.tar
```
* **Đầu ra:** Các ảnh kết quả sẽ được tự động lưu vào thư mục `visualResults/` ở thư mục gốc của dự án để tiện quan sát.

---

### TRƯỜNG HỢP 2: Huấn luyện (Train) lại mô hình từ đầu & Đánh giá chuẩn bằng MATLAB

Đây là cách huấn luyện lại mô hình từ số 0, xuất kết quả dự đoán và dùng script MATLAB chính thức của tác giả để chấm điểm.

#### Bước 1: Huấn luyện (Train) mô hình
Chạy lệnh sau để bắt đầu huấn luyện mô hình:
```bash
python train.py --network salmm --b  --g 0 --category TrafficGaze --root ./datasets/TrafficGaze
```
* *Giải thích tham số:* `--b ` là Batch Size, `--g 0` là ID của GPU sử dụng.
* **Đầu ra:** Trong quá trình train, mô hình tốt nhất qua các Epoch sẽ được tự động lưu checkpoint tại đường dẫn có định dạng: `ckpts/TrafficGaze/salmm_[ngày_tháng_năm]/model_best_salmm.tar`.

#### Bước 2: Xuất kết quả dự đoán ra file `.mat`
Do công cụ đánh giá chính thức của bài báo được viết bằng MATLAB, cần convert kết quả dự đoán của mô hình (sau khi train xong ở Bước 1) sang định dạng `.mat` bằng lệnh:
```bash
python saveMat.py --network salmm --b 1 --g 0 --category TrafficGaze --root ./datasets/TrafficGaze --test_weight ./ckpts/TrafficGaze/salmm_[thư_mục_vừa_train_xong]/model_best_salmm.tar
```
* **Đầu ra:** Lệnh này sẽ tạo ra một thư mục con tên là `outputMat` bên trong thư mục checkpoint chứa  file `.mat` dự đoán.

#### Bước 3: Đánh giá bằng MATLAB (Chỉ số chuẩn của bài báo)
Mở phần mềm MATLAB và thực hiện đánh giá theo cách hạy bằng Giao diện MATLAB GUI
1. Mở phần mềm MATLAB, truy cập và mở file `metrics/runForGUI.m`.
2. Sửa 4 tham số đầu file tương ứng với đường dẫn thực tế trên máy:
   ```matlab
   data_cls = 'TrafficGaze';
   path1 = '../ckpts/TrafficGaze/salmm_[thư_mục_vừa_train_xong]/outputMat/';
   path2 = '../datasets/TrafficGaze/fixdata/fixdata';
   path3 = '../datasets/TrafficGaze/fixdata/test.mat';
   ```
3. Nhấn **Run** trên thanh công cụ của MATLAB. Bảng kết quả các metrics chính thức (AUC-Judd, SIM, CC, NSS, KLD) sẽ được tính toán và in trực tiếp ra Command Window của MATLAB.

---
Dự án được thực hiện trong khuôn khổ học phần PBL4 với mục đích học thuật nhằm tái hiện, tìm hiểu và đánh giá mô hình SaliencyMamba. Mọi đóng góp về kiến trúc và phương pháp thuộc về nhóm tác giả của công trình gốc.
