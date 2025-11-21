import os
from dotenv import load_dotenv

load_dotenv()

key = os.getenv("GOOGLE_API_KEY")

if not key:
    print("❌ ERROR: No API Key found. Python cannot see your .env file.")
    print("Make sure the file is named '.env' and is in the same folder as this script.")
elif key == "PASTE_YOUR_API_KEY_HERE":
    print("❌ ERROR: You haven't pasted your real key yet!")
else:
    print(f"✅ SUCCESS: Key found! It starts with: {key[:5]}...")