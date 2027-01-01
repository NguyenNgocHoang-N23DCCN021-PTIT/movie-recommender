import os

# Test kiểm tra bộ cảm xúc mặc định, không phụ thuộc mô hình Colab có được cài trên máy hay không
os.environ["SENTIMENT_TRANSFORMER"] = "false"
# Không gọi Ollama thật khi chạy test, kể cả khi máy đang bật Ollama
os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:9"
