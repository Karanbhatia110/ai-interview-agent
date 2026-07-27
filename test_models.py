from dotenv import load_dotenv
load_dotenv()
import os
import requests as req

token = os.getenv("HF_API_TOKEN")
results = []

# Approach A: Direct HF API call (not through router)
models = [
    "mistralai/Mistral-7B-Instruct-v0.3",
    "HuggingFaceH4/zephyr-7b-beta",
    "google/gemma-2-2b-it",
]

for model in models:
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"inputs": "Say hello in one word:", "parameters": {"max_new_tokens": 20}}
    try:
        resp = req.post(url, headers=headers, json=payload, timeout=30)
        if resp.ok:
            results.append(f"DIRECT_OK: {model} -> {str(resp.json())[:80]}")
        else:
            results.append(f"DIRECT_FAIL: {model} -> {resp.status_code} {resp.text[:80]}")
    except Exception as e:
        results.append(f"DIRECT_ERR: {model} -> {str(e)[:80]}")

with open("test_results.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(results))
print("DONE")
