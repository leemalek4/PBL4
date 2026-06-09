import os
import torch
import json
import cv2
import numpy as np
import scipy.io as sio
import imageio as io
from scipy.ndimage import filters
from utils.options import parser
from utils.bulid_models import build_model
import warnings

warnings.simplefilter("ignore")

# --- Các hàm hỗ trợ ---

def getLabel(root, vid_index, frame_index, target_shape):
    """Trích xuất Ground Truth heatmap từ file .mat"""
    fixdatafile = os.path.join(root, 'fixdata', f'fixdata{vid_index}.mat')
    if not os.path.exists(fixdatafile):
        print(f"Cảnh báo: Không tìm thấy file {fixdatafile}")
        return np.zeros(target_shape, dtype='float32')

    data = sio.loadmat(fixdatafile)
    # Lấy tọa độ mắt nhìn từ MATLAB data format
    fix_x = data['fixdata'][frame_index - 1][0][:, 3].astype('int')
    fix_y = data['fixdata'][frame_index - 1][0][:, 2].astype('int')
    
    mask = np.zeros((720, 1280), dtype='float32') # Kích thước gốc chuẩn của video TrafficGaze
    for i in range(len(fix_x)):
        if 0 <= fix_x[i] < 720 and 0 <= fix_y[i] < 1280:
            mask[fix_x[i], fix_y[i]] = 1

    # Làm mờ Gaussian để tạo thành Heatmap
    mask = filters.gaussian_filter(mask, 40)
    mask = np.array(mask, dtype='float32')
    
    # Resize về kích thước ảnh gốc để lát nữa overlay khớp 100%
    mask = cv2.resize(mask, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_CUBIC)
    
    if mask.max() > 0:
        mask = (mask - mask.min()) / (mask.max() - mask.min())
    return mask

def img2tensor(img, img_shape):
    """Chuyển ảnh gốc (RGB) sang dạng Tensor 4 chiều để đưa vào mô hình"""
    img_resized = cv2.resize(img, img_shape, interpolation=cv2.INTER_CUBIC)
    img_float = img_resized.astype('float32') / 255.0
    img_tensor = torch.from_numpy(np.ascontiguousarray(img_float.transpose(2, 0, 1)))
    return img_tensor.unsqueeze(0).cuda()

def create_overlay(bg_img, mask, alpha=0.5):
    """Đè heatmap (bản đồ nhiệt màu) lên ảnh gốc"""
    mask_uint8 = (mask * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(mask_uint8, cv2.COLORMAP_JET)
    
    if bg_img.dtype != np.uint8:
        bg_img = (bg_img * 255).astype(np.uint8)
        
    if bg_img.shape[:2] != heatmap.shape[:2]:
        bg_img = cv2.resize(bg_img, (heatmap.shape[1], heatmap.shape[0]))

    overlay = cv2.addWeighted(bg_img, 1 - alpha, heatmap, alpha, 0)
    return overlay

def add_text_margin(img, text):
    """Thêm một khoảng trắng bên trái ảnh và ghi text vào đó (như SalM2, Ground Truth)"""
    h, w, c = img.shape
    margin_w = 200 # Độ rộng lề chữ
    margin = np.ones((h, margin_w, c), dtype=np.uint8) * 255
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2
    color = (0, 0, 0) # Chữ đen
    
    text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
    text_x = (margin_w - text_size[0]) // 2
    text_y = (h + text_size[1]) // 2
    
    cv2.putText(margin, text, (text_x, text_y), font, font_scale, color, thickness, cv2.LINE_AA)
    
    return cv2.hconcat([margin, img])

def main():
    args = parser.parse_args()
    torch.cuda.set_device(int(args.gpu))
    
    # --- 1. SET UP MODEL ---
    # Tự động tìm Checkpoint mới nhất (Khi train xong bạn chỉ cần chạy script này)
    base_dir = f"/home/nam666/SaliencyMamba/ckpts/{args.category}"
    if not os.path.exists(base_dir):
        print(f"Thư mục checkpoint {base_dir} không tồn tại.")
        return
        
    subdirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith("salmm")]
    if not subdirs:
        print(f"Không tìm thấy thư mục checkpoint nào bắt đầu bằng 'salmm' trong {base_dir}")
        return
    latest_ckpt = max(subdirs, key=os.path.getmtime)
    
    weight_path = os.path.join(latest_ckpt, f'model_best_{args.network}.tar')
    if not os.path.exists(weight_path):
        # Tự động phát hiện mạng (network name) từ file trọng số trong thư mục checkpoint
        for file in os.listdir(latest_ckpt):
            if file.startswith("model_best_") and file.endswith(".tar"):
                weight_path = os.path.join(latest_ckpt, file)
                detected_net = file.replace("model_best_", "").replace(".tar", "")
                args.network = detected_net
                print(f"Tự động phát hiện --network: {detected_net} từ file {file}")
                break
            
    if not os.path.exists(weight_path):
        # Fallback tìm file .tar bất kỳ
        for file in os.listdir(latest_ckpt):
            if file.endswith('.tar'):
                 weight_path = os.path.join(latest_ckpt, file)
                 break
                 
    if not os.path.exists(weight_path):
        print(f"Không tìm thấy file trọng số .tar nào trong {latest_ckpt}")
        return
    
    print(f"Đang sử dụng model weights: {weight_path}")

    model = build_model(args=args).cuda()
    try:
        checkpoint = torch.load(weight_path, map_location="cpu")
        if any(key.startswith('module.') for key in checkpoint['state_dict'].keys()):
            model.load_state_dict({k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()})
        else:
            model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        print("Tải trọng số thành công!")
    except Exception as e:
        print(f"Lỗi tải trọng số: {e}.")
        return

    # --- 2. GET TEST DATA ---
    root_dataset = args.root
    test_json_path = os.path.join(root_dataset, 'test.json')
    
    with open(test_json_path, 'r') as f:
        test_imgs = [json.loads(line) for line in f]
    
    # --- 3. LỰA CHỌN MẪU (BẠN CÓ THỂ ĐỔI SỐ Ở ĐÂY SAU NÀY) ---
    # Ví dụ tôi chọn 5 ảnh cố định để đại diện, bạn có thể chỉnh chỉ số (index) tùy ý để lựa ảnh đẹp nhất
    selected_indices = [50, 150, 250, 350, 450] 
    selected_samples = [test_imgs[i] for i in selected_indices if i < len(test_imgs)]
    
    pre_overlays = []
    gt_overlays = []
    
    print("Đang tiến hành Dự đoán và Lấy Ground Truth trực tiếp kết hợp...")
    for rel_path in selected_samples:
        full_img_path = os.path.join(root_dataset, 'trafficframe', rel_path)
        print(f"  -> Xử lý ảnh: {rel_path}")
        
        # Đọc ảnh gốc
        bg_rgb = cv2.imread(full_img_path)
        if bg_rgb is None:
             print(f"     Lỗi đọc ảnh: {full_img_path}")
             continue
        bg_rgb = cv2.cvtColor(bg_rgb, cv2.COLOR_BGR2RGB) # OpenCV mặc định BGR, đổi sang RGB
        
        h_ori, w_ori = bg_rgb.shape[:2]
        
        # -- Lưới AI Dự đoán (Prediction)
        shape_input = tuple(args.img_shape) if hasattr(args, 'img_shape') else (224, 224)
        input_tensor = img2tensor(bg_rgb, tuple(shape_input))
        with torch.no_grad():
            pre_mask, _ = model(input_tensor)
        
        pre_mask = pre_mask.detach().cpu().squeeze().numpy()
        pre_mask_resized = cv2.resize(pre_mask, (w_ori, h_ori), interpolation=cv2.INTER_LINEAR)
        if pre_mask_resized.max() > 0:
            pre_mask_resized = (pre_mask_resized - pre_mask_resized.min()) / (pre_mask_resized.max() - pre_mask_resized.min())
        
        # -- Truy xuất Ground Truth từ file .mat 
        vid_index = int(rel_path[0:2])
        frame_index = int(rel_path[3:9])
        gt_mask = getLabel(root_dataset, vid_index, frame_index, (h_ori, w_ori))
        
        # -- Đè heatmap lên ảnh gốc
        pre_overlay = create_overlay(bg_rgb, pre_mask_resized, alpha=0.5)
        gt_overlay = create_overlay(bg_rgb, gt_mask, alpha=0.5)
        
        # Thêm khung viền phân cách đen giữa các ảnh (tùy chọn)
        pre_overlay = cv2.copyMakeBorder(pre_overlay, 0, 0, 2, 2, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        gt_overlay = cv2.copyMakeBorder(gt_overlay, 0, 0, 2, 2, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        
        pre_overlays.append(pre_overlay)
        gt_overlays.append(gt_overlay)

    if not pre_overlays:
         print("Không có ảnh nào được tạo thành công.")
         return

    # --- 4. NỐI ẢNH VÀ XUẤT RA ---
    row_pre = cv2.hconcat(pre_overlays)
    row_gt = cv2.hconcat(gt_overlays)
    
    row_pre_text = add_text_margin(row_pre, "SalM2")
    row_gt_text = add_text_margin(row_gt, "Ground Truth")
    
    final_image = cv2.vconcat([row_pre_text, row_gt_text])
    
    save_dir = "/home/nam666/SaliencyMamba/visualResults/ReportSamples"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "SaliencyMamba_Comparison_Grid.png")
    
    # Đổi về BGR để OpenCV save đúng màu
    final_image_bgr = cv2.cvtColor(final_image, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, final_image_bgr)
    
    print(f"\n[THÀNH CÔNG] Đã tạo thành công bảng so sánh giống y hệt bài báo khoa học!")
    print(f"File lưu tại: {save_path}")

if __name__ == "__main__":
    main()
