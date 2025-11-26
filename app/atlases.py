# app/config/atlases.py

from dataclasses import dataclass
from typing import Literal, Dict

AtlasModality = Literal["anatomical", "functional", "other"]

@dataclass
class AtlasInfo:
    id: str                # 逻辑 ID，比如 "aal", "schaefer_200"
    display_name: str      # UI 上的展示名
    modality: AtlasModality  # anatomical / functional / other
    roi_count: int | None  # ROI 数量（可选）
    family: str | None     # 同一家族归类（"AAL", "Schaefer 2018"...）

ATLAS_REGISTRY: Dict[str, AtlasInfo] = {
    "aal": AtlasInfo(
        id="aal",
        display_name="AAL (Anatomical Automatic Labeling)",
        modality="anatomical",
        roi_count=116,
        family="AAL",
    ),
    "schaefer_200": AtlasInfo(
        id="schaefer_200",
        display_name="Schaefer 2018 (200-ROI)",
        modality="functional",
        roi_count=200,
        family="Schaefer 2018",
    ),
    # 以后要加别的图谱，只改这里
}

def get_atlas_info(atlas_id: str) -> AtlasInfo | None:
    # 统一小写、去空格
    atlas_id_norm = atlas_id.strip().lower()
    return ATLAS_REGISTRY.get(atlas_id_norm)
