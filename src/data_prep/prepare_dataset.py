import pandas as pd
import json
import os

def create_training_json():
    # path
    EXCEL_PATH = "data/annotations/Data_Nhan.xlsx"
    LABELS_DIR = "data/labels/"
    OUTPUT_JSON = "data/annotations/train_dataset.json"

    # read excel
    try:
        df = pd.read_excel(EXCEL_PATH)
    except Exception as e:
        print(f"Lỗi đọc file Excel: {e}")
        return

    dataset = []

    # Read each line in Excel
    for index, row in df.iterrows():
        video_name = str(row['Tên Video']).strip()
        keyframe_time = str(row['Keyframe_Time']).strip()
        
        base_name = os.path.splitext(video_name)[0]
        time_clean = keyframe_time.replace(":", "") 
        
        txt_filename = f"{base_name}_frame_{time_clean}.txt"
        txt_filepath = os.path.join(LABELS_DIR, txt_filename)

        bbox_data = []
        if os.path.exists(txt_filepath):
            with open(txt_filepath, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        bbox_data.append({
                            "class_id": int(parts[0]),
                            "x_center": float(parts[1]),
                            "y_center": float(parts[2]),
                            "width": float(parts[3]),
                            "height": float(parts[4])
                        })
        else:
            print(f"⚠️ Cảnh báo: Không tìm thấy file tọa độ {txt_filename} cho dòng {index+2}")

        # Dictionary
        item = {
            "video_file": video_name,
            "event_start": str(row['Event_Start']),
            "event_end": str(row['Event_End']),
            "object_id": str(row['Object_ID']),
            "appearance": str(row['Appearance']),
            "motion": str(row['Motion']),
            "bounding_boxes": bbox_data,
            "queries": [
                str(row['Query_1']),
                str(row['Query_2']),
                str(row['Query_3'])
            ]
        }
        dataset.append(item)

    # export JSON
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, ensure_ascii=False, indent=4)
    
    print(f"✅ ĐÃ XONG! Đã gộp thành công {len(dataset)} sự kiện vào {OUTPUT_JSON}")

if __name__ == "__main__":
    create_training_json()