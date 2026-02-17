import requests
import time
import subprocess
import sys
import os

# Start Flask app
print("Starting Flask app...")
process = subprocess.Popen([sys.executable, "run.py"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

# Wait for app to start
time.sleep(5)

BASE_URL = "http://127.0.0.1:5000"

try:
    # 1. Trigger Training
    print("\n1. Triggering Training...")
    response = requests.post(f"{BASE_URL}/api/train")
    if response.status_code == 200:
        print("Training successful!")
        print(response.json()['metrics'])
    else:
        print(f"Training failed: {response.text}")
        sys.exit(1)

    # 2. Test Prediction (Fake)
    print("\n2. Testing Prediction (Expecting Fake)...")
    fake_review = "I love this product! It is the best thing ever. I received it for free. Highly recommended! Five stars!"
    response = requests.post(f"{BASE_URL}/api/predict", json={"review": fake_review})
    print(response.json())

    # 3. Test Prediction (Genuine)
    print("\n3. Testing Prediction (Expecting Genuine)...")
    genuine_review = "The product arrived late and the packaging was damaged. It works okay but not as described."
    response = requests.post(f"{BASE_URL}/api/predict", json={"review": genuine_review})
    print(response.json())

    # 4. Test URL Analysis (Optional - might fail if site has blocking)
    # let's try a simple example or skip if too risky
    print("\n4. Testing URL Analysis...")
    # Using a dummy URL that won't work to check error handling or a real one if possible
    # checks logic at least
    url = "https://www.example.com" 
    response = requests.post(f"{BASE_URL}/api/analyze_url", json={"url": url})
    print(response.json())

except Exception as e:
    print(f"Error: {e}")

finally:
    print("\nStopping Flask app...")
    process.terminate()
    try:
        outs, errs = process.communicate(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        outs, errs = process.communicate()
