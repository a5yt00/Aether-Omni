import os
from huggingface_hub import HfApi, login

def upload():
    print("=" * 60)
    print("  HUGGING FACE HUB UPLOAD UTILITY")
    print("=" * 60)
    
    # Check token
    token = os.environ.get("HUGGINGFACE_TOKEN", None)
    if not token:
        token = input("Please enter your Hugging Face WRITE token: ").strip()
    
    if not token:
        print("Error: Hugging Face token is required to upload.")
        return
        
    try:
        login(token=token, write_permission=True)
        print("Successfully authenticated with Hugging Face Hub!")
    except Exception as e:
        print(f"Authentication failed: {e}")
        return

    repo_id = input("Enter the destination repo ID (e.g. username/aether-omni-2-poc): ").strip()
    if not repo_id:
        print("Error: Destination repo ID is required.")
        return

    api = HfApi()
    print(f"\nCreating repository '{repo_id}' (if it doesn't exist)...")
    try:
        api.create_repo(repo_id=repo_id, exist_ok=True, private=False)
        print("Repository is ready!")
    except Exception as e:
        print(f"Failed to create repository: {e}")
        return

    local_folder = r"d:\Athere\hf_model"
    print(f"\nUploading files from '{local_folder}' to '{repo_id}'...")
    try:
        api.upload_folder(
            folder_path=local_folder,
            repo_id=repo_id,
            repo_type="model"
        )
        print("\n" + "=" * 60)
        print("🎉 SUCCESS: Model and code successfully published to Hugging Face Hub!")
        print(f"URL: https://huggingface.co/{repo_id}")
        print("=" * 60)
        print("\nNext step (Leaderboard Submission):")
        print("1. Go to: https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard")
        print(f"2. Submit your model ID: {repo_id}")
        print("3. Check 'bfloat16' or 'float32' depending on precision.")
        print("4. Select Model Type: 'custom' (since it uses trust_remote_code=True).")
    except Exception as e:
        print(f"Upload failed: {e}")

if __name__ == "__main__":
    upload()
