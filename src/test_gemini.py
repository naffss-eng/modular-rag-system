import os
import sys
from dotenv import load_dotenv
load_dotenv()
import google.genai as genai
from google.genai import types

def test_gemini_connectivity():
    print("--- Gemini Connectivity Test ---")
    
    # 1. Check Environment
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not found in environment.")
        return
    
    print(f"API Key Detected: Yes (Starts with: {api_key[:5]}...)")
    
    # 2. Print Version Info
    try:
        # In newer versions of the SDK, version might be in different places
        # but usually we can check package metadata or the module itself
        import importlib.metadata
        version = importlib.metadata.version("google-genai")
        print(f"SDK Version: {version}")
    except Exception:
        print("SDK Version: Unknown")

    model_name = "gemini-2.5-flash"
    print(f"Target Model: {model_name}")
    print("--------------------------------\n")

    # 3. Initialize Client (Matching answer_question.py)
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version='v1beta')
    )

    # 4. Attempt Request
    print(f"Sending test prompt to {model_name}...")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents="Reply with exactly: Gemini connection successful",
            config=types.GenerateContentConfig(temperature=0.0)
        )
        
        print("\nSUCCESS!")
        print(f"Full Response Text: {response.text.strip()}")
        
    except Exception as e:
        print("\nFAILURE!")
        print(f"Exception Type: {type(e).__name__}")
        print("-" * 20)
        print("Full Error Details:")
        print(e)
        print("-" * 20)
        
        # If it's a ClientError (like 429), the payload is often in the .args or .message
        if hasattr(e, 'status_code'):
            print(f"Status Code: {e.status_code}")
        
        # Attempt to find quota info in the raw message if it's a 429
        if "RESOURCE_EXHAUSTED" in str(e):
            print("\nQUOTA ANALYSIS:")
            print("The error 'RESOURCE_EXHAUSTED' with 'limit: 0' usually means:")
            print("1. Your API key is valid but the project has no assigned quota yet.")
            print("2. The Free Tier is not available for this model/region.")
            print("3. There is a provisioning delay (wait ~30 mins).")

if __name__ == "__main__":
    test_gemini_connectivity()
