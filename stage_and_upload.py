import os
import requests

API_KEY = os.environ["EI_API_KEY"]  # set EI_API_KEY in your shell; never commit the key
URL = "https://ingestion.edgeimpulse.com/api/training/data"

# Test with just one staged image
test_img = "edge_scenario_staging/city_street"
sample_file = [os.path.join(test_img, f) for f in os.listdir(test_img) if f.endswith('.jpg')][0]

headers = {
    "x-api-key": API_KEY,
    "x-label": "city_street",
    "x-disallow-duplicates": "0"
}

with open(sample_file, "rb") as f:
    # Use standard multipart files mapping with explicit tuple
    files = {"data": (os.path.basename(sample_file), f, "image/jpeg")}
    res = requests.post(URL, headers=headers, files=files)

print("Status:", res.status_code)
print("Response:", res.text)