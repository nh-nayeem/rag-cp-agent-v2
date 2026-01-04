from huggingface_hub import snapshot_download

print("Downloading BGE-small embedding model...")
snapshot_download(
    repo_id="BAAI/bge-small-en",
    local_dir="./models/embedding",
    local_dir_use_symlinks=False
)
