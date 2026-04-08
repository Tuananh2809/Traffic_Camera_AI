import json
import os
import cv2
import torch
from torch.utils.data import Dataset
from transformers import AutoProcessor

class TrafficVideoDataset(Dataset):
    def __init__(self, json_path, video_dir, num_frames=8):
        """
        json_path: Đường dẫn tới file train_dataset.json
        video_dir: Thư mục chứa video gốc
        num_frames: Số lượng frame (ảnh) sẽ trích xuất từ mỗi đoạn vi phạm (VD: cắt 8 ảnh để AI xem mượt như ảnh GIF)
        """
        # read JSON
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
            
        self.video_dir = video_dir
        self.num_frames = num_frames
        
        self.processor = AutoProcessor.from_pretrained("microsoft/xclip-base-patch32")

    def __len__(self):
        return len(self.data)

    def extract_frames(self, video_path, start_time_str, end_time_str):
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        def time_to_sec(t_str):
            m, s = map(int, str(t_str).split(':'))
            return m * 60 + s
            
        start_sec = time_to_sec(start_time_str)
        end_sec = time_to_sec(end_time_str)
        
        start_frame_idx = int(start_sec * fps)
        end_frame_idx = int(end_sec * fps)
        
        frames = []
        step = max(1, (end_frame_idx - start_frame_idx) // self.num_frames)
        
        for i in range(self.num_frames):
            frame_idx = start_frame_idx + i * step
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
            else:
                break
                
        cap.release()
        return frames

    def __getitem__(self, idx):
        """Mỗi lần gọi xin dữ liệu, hàm này sẽ trả về 1 cặp [Video_Tensors, Text_Tensors]"""
        item = self.data[idx]
        
        video_path = os.path.join(self.video_dir, item['video_file'])
        
        frames = self.extract_frames(video_path, item['event_start'], item['event_end'])
        
        text_query = item['queries'][0] 
        
        inputs = self.processor(
            text=[text_query], 
            videos=list(frames),
            return_tensors="pt",
            padding=True
        )
        
        return inputs

# test dataset
if __name__ == "__main__":
    print("Đang khởi tạo Dataset...")
    my_dataset = TrafficVideoDataset(
        json_path="data/annotations/train_dataset.json",
        video_dir="data/videos/",
        num_frames=8
    )
    
    print(f"Tổng số sự kiện vi phạm đang có: {len(my_dataset)}")
    
    sample_input = my_dataset[0]
    print("Kích thước Tensor của Video:", sample_input['pixel_values'].shape)
    print("Kích thước Tensor của Text:", sample_input['input_ids'].shape)
    print("✅ DATALOADER HOẠT ĐỘNG HOÀN HẢO!")