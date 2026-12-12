"""NumPy preprocessing; PyTorch modules are available in AGSTN_wo_AttAdj.model."""

# 保持頂層僅匯出 NumPy 函數；模型、Dataset 與訓練程式從各自模組匯入，
# 讓單獨使用前處理時不必先載入 PyTorch，也避免套件匯入就開始訓練。
from .preprocessing import build_adjacency_matrices, build_feature_tensor

__all__ = ["build_adjacency_matrices", "build_feature_tensor"]
