import os
from pathlib import Path
from openai import AsyncOpenAI  # <--- 必须是 AsyncOpenAI

# 模型配置
VLLM_API_URL = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
# 通用大模型（非 planner 场景用的，如果你现在没用可以先留着）
#BASE_MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507"
BASE_MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507-Planner"

# 专门给 planner 用的 LoRA 模型名（对应 --lora-modules 里左边的名字）
#PLANNER_MODEL_NAME = "planner-lora"
PLANNER_MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507-Planner"

# 兼容旧代码：如果有地方还引用 MODEL_NAME，就默认指向基础模型
MODEL_NAME = BASE_MODEL_NAME
# 文件路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "temp_data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# OpenAI 客户端单例
client = AsyncOpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_URL)

# config/models.py
MODEL_CONFIG = {
    BASE_MODEL_NAME: {
        "max_context": 4096,
        "default_max_output": 1024,
    },
    PLANNER_MODEL_NAME: {
        "max_context": 4096,          # LoRA 和基座模型 context 一样
        "default_max_output": 1024,   # 你也可以为 planner 单独调这个值
    },
}

RESOURCE_DIR = BASE_DIR / "resources"
AAL_ANNOTATIONS_ZH = RESOURCE_DIR / "aal_annotations_zh.json"
# Schaefer 100 ROI（7 networks）的注释表（模板）
SCHAEFER_100_7NET_ANNOTATIONS = RESOURCE_DIR / "schaefer_annotations_zh.json"

# BAT V1.1 enrichment resources
BAT_DIR = BASE_DIR / "BAT_V1.1"
BAT_TERM_ACTIVATION = BAT_DIR / "term_activation_217_111.mat"
BAT_TERM_NAME = BAT_DIR / "term_name.mat"
BAT_BRAIN_MASK = BAT_DIR / "test_image" / "Reslice_BrainMask_05_91x109x91.img"
BAT_GENE_EXP = BAT_DIR / "geneexp_normalized_arraged.mat"
BAT_GENE_NAMES = BAT_DIR / "genenames.mat"
BAT_ROI_IMAGE_3MM = BAT_DIR / "roi_image_3mm.mat"
BAT_ROI_IMAGE_6MM = BAT_DIR / "roi_image_6mm.mat"
BAT_ROI_IMAGE_9MM = BAT_DIR / "roi_image_9mm.mat"
# Offline AAL fallback map (avoid network download in restricted envs)
AAL_LOCAL_MAP = Path(
    os.getenv(
        "AAL_LOCAL_MAP",
        str(BAT_DIR / "test_image" / "Reslice_AAL2.nii"),
    )
)

# Neuromaps receptor catalog + local cache directory (optional)
RECEPTORS_YAML = BASE_DIR / "receptors.yaml"
NEUROMAPS_CACHE_DIR = BASE_DIR / "data" / "neuromaps_flat_cache"

# Connectome Workbench / fsLR32k surfaces (for CIFTI/GIfTI -> NIfTI projection)
WB_COMMAND = os.getenv("WB_COMMAND", "wb_command")
FSLR32_SURF_DIR = Path(os.getenv("FSLR32_SURF_DIR", "/home/zbr/fs_LR_32"))
FSLR32_L_MIDTHICKNESS = FSLR32_SURF_DIR / "fs_LR.32k.L.midthickness.surf.gii"
FSLR32_R_MIDTHICKNESS = FSLR32_SURF_DIR / "fs_LR.32k.R.midthickness.surf.gii"
FSLR32_L_WHITE = FSLR32_SURF_DIR / "fs_LR.32k.L.white.surf.gii"
FSLR32_R_WHITE = FSLR32_SURF_DIR / "fs_LR.32k.R.white.surf.gii"
FSLR32_L_PIAL = FSLR32_SURF_DIR / "fs_LR.32k.L.pial.surf.gii"
FSLR32_R_PIAL = FSLR32_SURF_DIR / "fs_LR.32k.R.pial.surf.gii"
