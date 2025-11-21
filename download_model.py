from modelscope import snapshot_download

# 下载 Qwen2.5-14B-Instruct-AWQ 到当前目录的 model_weights 文件夹
model_dir = snapshot_download(
    'qwen/Qwen2.5-14B-Instruct-AWQ', 
    cache_dir='./model_weights', 
    revision='master'
)
print(f"Model downloaded to: {model_dir}")
