import base64
import requests

API_URL = "http://10.10.50.55:8080/ocr"
# file_path = "./demo.jpg"
file_path = r"D:\Desktop\ocr_test.png"

with open(file_path, "rb") as file:
    file_bytes = file.read()
    file_data = base64.b64encode(file_bytes).decode("ascii")

payload = {"file": file_data,
           "fileType": 1,
           "visualize": False}

import time
start_time = time.time()
response = requests.post(API_URL, json=payload)
end_time = time.time()
print(f"Time taken: {end_time - start_time} seconds")
assert response.status_code == 200
result = response.json()["result"]
for i, res in enumerate(result["ocrResults"]):
    print(res["prunedResult"])
    ocr_img_path = f"ocr_{i}.jpg"
    # with open(ocr_img_path, "wb") as f:
    #     f.write(base64.b64decode(res["ocrImage"]))
    # print(f"Output image saved at {ocr_img_path}")