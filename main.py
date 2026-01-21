from fastapi import FastAPI
from pydantic import BaseModel, HttpUrl
import httpx
from PIL import Image
import io
import numpy as np

# 1. Import YOLO
from ultralytics import YOLO
# 2. Import ตัวอ่าน Barcode
from pyzbar.pyzbar import decode

app = FastAPI()

# --- Load Model ---
# โหลด YOLO Model จากไฟล์ best.pt ของคุณ
print("Loading YOLO model...")
model_detection = YOLO('best.pt')
print("Model loaded.")

class ImageInput(BaseModel):
    url: HttpUrl

@app.post("/predict-from-url")
async def process_image(data: ImageInput):
    response_data = {
        "url": str(data.url),
        "pea_no": None,     # ค่าที่จะอ่านจาก Barcode
        "barcode_found": False,
        "success": False,
        "error_message": None
    }

    try:
        # --- Step 1: โหลดรูปจาก URL ---
        async with httpx.AsyncClient() as client:
            resp = await client.get(str(data.url), timeout=10.0)
            if resp.status_code != 200:
                raise Exception("Cannot download image")
        
        image_bytes = resp.content
        original_image = Image.open(io.BytesIO(image_bytes))

        # --- Step 2: ให้ YOLO หาตำแหน่ง Barcode ---
        results = model_detection(original_image)
        detections = results[0].boxes

        # วนลูปหากล่องที่ YOLO เจอ
        for box in detections:
            class_id = int(box.cls[0])
            class_name = model_detection.names[class_id]
            
            # ** เช็คชื่อ Class ให้ตรงกับที่คุณเทรนมา **
            # สมมติว่าใน best.pt คุณตั้งชื่อ class ว่า 'barcode'
            if 'barcode' in class_name.lower() or 'qr' in class_name.lower():
                
                # 1. ตัดภาพ (Crop) เอาเฉพาะส่วน Barcode
                # (การ crop ช่วยให้อ่านง่ายขึ้น ลดสัญญาณรบกวนจากพื้นหลัง)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                cropped_image = original_image.crop((x1, y1, x2, y2))
                
                # 2. ส่งเข้าเครื่องอ่าน Barcode (pyzbar)
                decoded_objects = decode(cropped_image)
                
                # 3. ถ้าอ่านค่าได้
                if decoded_objects:
                    # pyzbar อาจเจอหลายค่าในภาพเดียว เราเอาค่าแรกที่เจอ
                    first_match = decoded_objects[0]
                    
                    # แปลงค่าจาก bytes เป็น string (เช่น b'123456' -> "123456")
                    barcode_value = first_match.data.decode('utf-8')
                    
                    # บันทึกผลลัพธ์
                    response_data["pea_no"] = barcode_value
                    response_data["barcode_found"] = True
                    
                    # เจอแล้ว หยุดหาทันที (Break loop)
                    break
        
        # กรณีสำรอง: ถ้า YOLO ไม่เจอ หรือ Crop แล้วอ่านไม่ออก 
        # ลองส่ง "ภาพเต็มๆ" ให้ pyzbar อ่านอีกทีเผื่อฟลุ๊ค
        if response_data["pea_no"] is None:
             decoded_objects = decode(original_image)
             if decoded_objects:
                 response_data["pea_no"] = decoded_objects[0].data.decode('utf-8')
                 response_data["barcode_found"] = True

        response_data["success"] = True

    except Exception as e:
        response_data["success"] = False
        response_data["error_message"] = str(e)

    return response_data