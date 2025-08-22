import cv2
import fitz  # PyMuPDF
from doclayout_yolo import YOLOv10
import numpy as np
from pathlib import Path

class PDFLayoutDetector:
    def __init__(self, model_path="doclayout_yolo_docstructbench_imgsz1024.pt"):

        self.model = YOLOv10(model_path)
        
    def pdf_to_images(self, pdf_path, dpi=150):

        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            mat = fitz.Matrix(dpi/72, dpi/72)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            images.append(img)
            
        doc.close()
        return images
    
    def detect_layout(self, image):

        results = self.model(image)
        return results[0]
    
    def process_pdf(self, pdf_path, output_dir="output"):
 
        Path(output_dir).mkdir(exist_ok=True)
        images = self.pdf_to_images(pdf_path)
        
        all_results = []
        
        for i, image in enumerate(images):
            print(f"Processing page {i+1}...")
            result = self.detect_layout(image)
            annotated_img = result.plot()
            output_path = f"{output_dir}/page_{i+1}_layout.jpg"
            cv2.imwrite(output_path, annotated_img)
            page_results = {
                'page': i+1,
                'detections': []
            }
            
            if result.boxes is not None:
                for box in result.boxes:
                    detection = {
                        'class': result.names[int(box.cls)],
                        'confidence': float(box.conf),
                        'bbox': box.xyxy[0].tolist()
                    }
                    page_results['detections'].append(detection)
            
            all_results.append(page_results)
            print(f"Found {len(page_results['detections'])} segments")
        
        return all_results

def main():

    detector = PDFLayoutDetector()
    pdf_path = "input/test.pdf" 
    results = detector.process_pdf(pdf_path)
    

    for page_result in results:
        print(f"\nPage {page_result['page']}:")
        for detection in page_result['detections']:
            print(f"  {detection['class']}: {detection['confidence']:.2f}")

if __name__ == "__main__":
    main()