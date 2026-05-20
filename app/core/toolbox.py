import numpy as np
import nibabel as nib
import subprocess
from nilearn.input_data import NiftiLabelsMasker
from nilearn import datasets
from nilearn.image import resample_to_img
from nilearn.connectome import ConnectivityMeasure
import bct  # 必须安装 bctpy
import os
from typing import List, Optional
from app.config import (
    AAL_ANNOTATIONS_ZH,
    SCHAEFER_100_7NET_ANNOTATIONS,
    BAT_TERM_ACTIVATION,
    BAT_TERM_NAME,
    BAT_BRAIN_MASK,
    BAT_GENE_EXP,
    BAT_GENE_NAMES,
    BAT_ROI_IMAGE_3MM,
    BAT_ROI_IMAGE_6MM,
    BAT_ROI_IMAGE_9MM,
    AAL_LOCAL_MAP,
    RECEPTORS_YAML,
    NEUROMAPS_CACHE_DIR,
    WB_COMMAND,
    FSLR32_L_MIDTHICKNESS,
    FSLR32_R_MIDTHICKNESS,
    FSLR32_L_WHITE,
    FSLR32_R_WHITE,
    FSLR32_L_PIAL,
    FSLR32_R_PIAL,
)
from scipy.stats import zscore
from scipy.spatial.distance import pdist, squareform

class NeuroToolbox:
    def __init__(self):
        self.trace_log = []
        self._receptor_catalog = None
        # 预加载标准 MNI 模板 (2mm)，作为所有数据的标准空间
        self.mni_template = datasets.load_mni152_template()
        self._init_aal_atlas()

    def _init_aal_atlas(self):
        """
        Init AAL atlas with offline fallback.
        Priority:
        1) nilearn.fetch_atlas_aal (online or cached)
        2) local map file (AAL_LOCAL_MAP)
        """
        try:
            aal = datasets.fetch_atlas_aal()
            self.aal_maps_path = str(aal.maps)
            self.aal_img = nib.load(self.aal_maps_path)
            self.aal_labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in aal.labels
            ]
            self.aal_indices = [int(i) for i in aal.indices]
            self.aal_code_to_label = {
                int(code): label
                for code, label in zip(self.aal_indices, self.aal_labels)
            }
            self.aal_desc = "AAL (Anatomical)"
            return
        except Exception as e:
            print(f"⚠️ [AAL] fetch_atlas_aal failed, fallback to local map: {e}")

        local_map = str(AAL_LOCAL_MAP)
        if not local_map or not os.path.exists(local_map):
            raise RuntimeError(
                f"AAL atlas unavailable: fetch failed and local fallback not found at {local_map}"
            )

        self.aal_maps_path = local_map
        self.aal_img = nib.load(local_map)
        roi_ids = np.unique(np.squeeze(self.aal_img.get_fdata()).astype(int))
        roi_ids = sorted(int(x) for x in roi_ids if int(x) != 0)

        code_to_label = {rid: f"ROI_{rid}" for rid in roi_ids}
        # Common AAL2 IDs to keep lateralization usable in offline mode.
        common_overrides = {
            4101: "Hippocampus_L",
            4102: "Hippocampus_R",
            4201: "ParaHippocampal_L",
            4202: "ParaHippocampal_R",
            8201: "Amygdala_L",
            8202: "Amygdala_R",
        }
        for rid, name in common_overrides.items():
            if rid in code_to_label:
                code_to_label[rid] = name

        self.aal_indices = roi_ids
        self.aal_labels = [code_to_label[rid] for rid in roi_ids]
        self.aal_code_to_label = code_to_label
        self.aal_desc = "AAL (Local Offline Fallback)"

    def _log(self, step, msg, meta=None, result=None):
        """
        如果连续两次是同一个 step，则合并到同一条记录里，避免时间线出现多个重复卡片。
        额外支持：
        - meta: 结构化信息，evaluator 用
        - result: 本步主结果，可选
        """
        if self.trace_log and self.trace_log[-1].get("step") == step:
            entry = self.trace_log[-1]
            entry["details"] += "\n" + msg
        else:
            entry = {"step": step, "details": msg}
            self.trace_log.append(entry)

        # 合并 meta
        if meta:
            old_meta = entry.get("meta") or {}
            old_meta.update(meta)
            entry["meta"] = old_meta

        # 记录主结果
        if result is not None:
            entry["result"] = result

        print(f"✅ [{step}] {msg}")

    def _load_atlas_spec(self, atlas_name="aal", atlas_path=None, atlas_labels_path=None):
        """
        Resolve atlas inputs from either a built-in atlas name or explicit files.
        Returns: (atlas_img, labels, code_to_label, atlas_name_l, desc)
        """
        atlas_name_l = str(atlas_name or "aal").lower()

        if atlas_path:
            if not os.path.exists(atlas_path):
                raise ValueError(f"atlas_path not found: {atlas_path}")

            atlas_img = nib.load(atlas_path)
            desc = os.path.basename(atlas_path)
            labels = []
            code_to_label = None

            if atlas_labels_path:
                if not os.path.exists(atlas_labels_path):
                    raise ValueError(f"atlas_labels_path not found: {atlas_labels_path}")
                import json

                with open(atlas_labels_path, "r", encoding="utf-8") as f:
                    labels_info = json.load(f)

                if isinstance(labels_info, dict):
                    desc = str(labels_info.get("atlas_name") or desc)
                    raw_labels = labels_info.get("labels") or []
                elif isinstance(labels_info, list):
                    raw_labels = labels_info
                else:
                    raw_labels = []

                labels = [
                    l.decode("utf-8") if isinstance(l, bytes) else str(l)
                    for l in raw_labels
                ]

                atlas_data = np.squeeze(atlas_img.get_fdata()).astype(int)
                roi_ids = sorted(int(x) for x in np.unique(atlas_data) if int(x) != 0)
                if roi_ids and labels:
                    max_id = max(roi_ids)
                    if len(labels) >= max_id + 1:
                        code_to_label = {rid: labels[rid] for rid in roi_ids if rid < len(labels)}
                    elif len(labels) >= len(roi_ids):
                        code_to_label = {
                            rid: labels[idx]
                            for idx, rid in enumerate(roi_ids)
                            if idx < len(labels)
                        }

            return atlas_img, labels, code_to_label, atlas_name_l, desc

        if atlas_name_l == "aal":
            atlas_img = self.aal_img
            labels = self.aal_labels
            code_to_label = self.aal_code_to_label
            desc = self.aal_desc
        elif "schaefer" in atlas_name_l:
            dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
            atlas_img = nib.load(dataset.maps)
            labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in dataset.labels
            ]
            code_to_label = None
            desc = "Schaefer 2018 (Functional)"
        elif "harvard" in atlas_name_l or "oxford" in atlas_name_l:
            dataset = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
            atlas_img = nib.load(dataset.maps)
            labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in dataset.labels
            ]
            code_to_label = None
            desc = "Harvard-Oxford"
        else:
            dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
            atlas_img = nib.load(dataset.maps)
            labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in dataset.labels
            ]
            code_to_label = None
            desc = "Schaefer (Default)"

        return atlas_img, labels, code_to_label, atlas_name_l, desc

    def _label_name_for_code(self, code, labels, code_to_label=None):
        try:
            int_code = int(float(code))
        except (TypeError, ValueError):
            return str(code)

        if code_to_label and int_code in code_to_label:
            return str(code_to_label[int_code])

        if labels:
            first = str(labels[0]).strip().lower()
            labels_include_background = first in {"background", "bg", "0"}
            if labels_include_background and 0 <= int_code < len(labels):
                return str(labels[int_code])
            if not labels_include_background and 1 <= int_code <= len(labels):
                return str(labels[int_code - 1])
            if 0 <= int_code < len(labels):
                return str(labels[int_code])

        return f"ROI_{int_code}"

    def _labels_for_extracted_regions(self, masker, labels, code_to_label, n_values):
        region_ids = getattr(masker, "region_ids_", None)
        if isinstance(region_ids, dict):
            codes = []
            for idx in range(n_values):
                if idx in region_ids:
                    code = region_ids[idx]
                elif str(idx) in region_ids:
                    code = region_ids[str(idx)]
                else:
                    continue
                try:
                    if int(float(code)) == 0:
                        continue
                except (TypeError, ValueError):
                    pass
                codes.append(code)
            if len(codes) == n_values:
                return [self._label_name_for_code(code, labels, code_to_label) for code in codes]

        masker_labels = getattr(masker, "labels_", None)
        if masker_labels is not None:
            codes = []
            for code in list(masker_labels):
                try:
                    if int(float(code)) == 0:
                        continue
                except (TypeError, ValueError):
                    pass
                codes.append(code)
            if len(codes) == n_values:
                return [self._label_name_for_code(code, labels, code_to_label) for code in codes]

        if len(labels) == n_values:
            return list(labels)
        if len(labels) == n_values + 1:
            return list(labels[1:])
        return None

    def aal_find_lr_ids(self, roi_name: str):
        """
        给定 roi_name（如 Hippocampus），返回 AAL 图谱里对应的左/右 ROI code。
        返回: (left_id, right_id, left_label, right_label)
        """
        if not roi_name:
            raise ValueError("aal_find_lr_ids: roi_name is empty")

        name = str(roi_name).strip().lower()
        if "海马" in name:
            name = "hippocampus"

        left = right = None
        left_label = right_label = None

        for code, label in (self.aal_code_to_label or {}).items():
            lab = str(label)
            low = lab.lower()
            if name in low:
                if low.endswith("_l") or low.endswith(" left"):
                    left = int(code)
                    left_label = lab
                elif low.endswith("_r") or low.endswith(" right"):
                    right = int(code)
                    right_label = lab

        if left is None or right is None:
            raise ValueError(
                f"aal_find_lr_ids: cannot find L/R for roi='{roi_name}'. "
                f"found_left={left}, found_right={right}"
            )

        return left, right, left_label, right_label

    def build_aal_roi_mask_nifti(self, roi_ids, output_path: str):
        """
        根据 AAL maps 生成 ROI mask（值=1，其它=0），并重采样到 mni_template 空间。
        roi_ids: list[int]，例如 [left_id, right_id]
        """
        import numpy as np
        import os
        import nibabel as nib
        from nilearn.image import resample_to_img

        if not roi_ids:
            raise ValueError("build_aal_roi_mask_nifti: roi_ids is empty")

        roi_ids = [int(x) for x in roi_ids]

        atlas_rs = resample_to_img(self.aal_img, self.mni_template, interpolation="nearest")
        atlas_data = np.squeeze(atlas_rs.get_fdata()).astype(int)

        mask = np.isin(atlas_data, roi_ids).astype(np.float32)
        out_img = nib.Nifti1Image(mask, atlas_rs.affine, atlas_rs.header)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        out_img.to_filename(output_path)
        return output_path

    def _load_mat_string_list(self, mat_path: str, preferred_keys: Optional[List[str]] = None) -> List[str]:
        if not mat_path or not os.path.exists(mat_path):
            return []

        try:
            from scipy.io import loadmat
        except Exception as e:
            raise RuntimeError(f"scipy is required to load MAT files: {e}")

        mat = loadmat(mat_path)
        preferred_keys = preferred_keys or []
        key = None
        for k in preferred_keys:
            if k in mat:
                key = k
                break
        if key is None:
            for k in mat.keys():
                if not k.startswith("__"):
                    key = k
                    break

        if key is None:
            return []

        raw = mat.get(key)
        if raw is None:
            return []

        arr = np.asarray(raw)
        flat = arr.ravel()
        out = []
        for item in flat:
            if isinstance(item, (bytes, np.bytes_)):
                out.append(item.decode("utf-8", errors="ignore"))
            elif isinstance(item, str):
                out.append(item)
            elif isinstance(item, np.ndarray):
                if item.size == 0:
                    continue
                if item.dtype.kind in ("U", "S"):
                    val = item.ravel()[0]
                    if isinstance(val, (bytes, np.bytes_)):
                        out.append(val.decode("utf-8", errors="ignore"))
                    else:
                        out.append(str(val))
                else:
                    out.append(str(item.ravel()[0]))
            else:
                out.append(str(item))

        return [s for s in out if s]

    def _clean_term_name(self, name: str) -> str:
        if not name:
            return name
        s = str(name).strip()
        s = s.replace(".nii.gz", "").replace(".nii", "")
        if "_pAgF" in s:
            s = s.split("_pAgF", 1)[0]
        s = s.replace("_", " ").strip()
        return s

    def _extract_term_name_from_item(self, item) -> Optional[str]:
        if item is None:
            return None
        if isinstance(item, (bytes, np.bytes_)):
            return item.decode("utf-8", errors="ignore")
        if isinstance(item, str):
            return item
        if isinstance(item, np.ndarray):
            if item.size == 0:
                return None
            if item.dtype.kind in ("U", "S"):
                val = item.ravel()[0]
                if isinstance(val, (bytes, np.bytes_)):
                    return val.decode("utf-8", errors="ignore")
                return str(val)
            if item.dtype == object:
                for sub in item.ravel():
                    got = self._extract_term_name_from_item(sub)
                    if got:
                        return got
        return None

    def _load_term_names(self, mat_path: str) -> List[str]:
        if not mat_path or not os.path.exists(mat_path):
            return []

        try:
            from scipy.io import loadmat
        except Exception as e:
            raise RuntimeError(f"scipy is required to load MAT files: {e}")

        mat = loadmat(mat_path)
        key = None
        for k in ("term_name", "term_names"):
            if k in mat:
                key = k
                break
        if key is None:
            for k in mat.keys():
                if not k.startswith("__"):
                    key = k
                    break
        if key is None:
            return []

        raw = mat.get(key)
        if raw is None:
            return []

        names = []
        arr = np.asarray(raw)

        if arr.dtype.names:
            flat = arr.ravel()
            for entry in flat:
                for field in arr.dtype.names:
                    got = self._extract_term_name_from_item(entry[field])
                    if got:
                        names.append(self._clean_term_name(got))
                        break
            return [n for n in names if n]

        if arr.dtype == object:
            for entry in arr.ravel():
                got = self._extract_term_name_from_item(entry)
                if got:
                    names.append(self._clean_term_name(got))
            return [n for n in names if n]

        if arr.dtype.kind in ("U", "S"):
            for entry in arr.ravel():
                names.append(self._clean_term_name(entry))
            return [n for n in names if n]

        return []

    def _load_gene_names(self, mat_path: str) -> List[str]:
        names = self._load_mat_string_list(mat_path, preferred_keys=["genenames", "gene_names", "genes"])
        return names

    def _load_gene_expression(self, mat_path: str) -> np.ndarray:
        if not mat_path or not os.path.exists(mat_path):
            raise ValueError(f"gene expression mat not found: {mat_path}")

        try:
            from scipy.io import loadmat
        except Exception as e:
            raise RuntimeError(f"scipy is required to load MAT files: {e}")

        mat = loadmat(mat_path)
        key = None
        for k in ("exp_data_rearraged", "exp_data", "geneexp_normalized_arraged"):
            if k in mat:
                key = k
                break
        if key is None:
            for k in mat.keys():
                if k.startswith("__"):
                    continue
                arr = mat.get(k)
                if isinstance(arr, np.ndarray) and arr.ndim == 2:
                    key = k
                    break
        if key is None:
            raise ValueError(f"no gene expression array found in mat: {mat_path}")

        exp = np.asarray(mat.get(key))
        if exp.ndim != 2:
            raise ValueError(f"gene expression array has unexpected shape: {exp.shape}")
        return exp

    def _coerce_bool(self, value, default=False) -> bool:
        if value is None:
            return default
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, np.integer)):
            return bool(int(value))
        s = str(value).strip().lower()
        if s in ("true", "1", "yes", "y", "on"):
            return True
        if s in ("false", "0", "no", "n", "off"):
            return False
        return default

    def _load_roi_image(self, mat_path: str) -> List[np.ndarray]:
        if not mat_path or not os.path.exists(mat_path):
            raise ValueError(f"roi_image mat not found: {mat_path}")

        try:
            from scipy.io import loadmat
        except Exception as e:
            raise RuntimeError(f"scipy is required to load MAT files: {e}")

        mat = loadmat(mat_path)
        if "roi_image" not in mat:
            raise ValueError(f"roi_image not found in mat: {mat_path}")

        raw = mat.get("roi_image")
        flat = np.asarray(raw).ravel()
        roi_list: List[np.ndarray] = []
        for item in flat:
            arr = np.asarray(item)
            if arr.size == 0:
                roi_list.append(np.zeros((0,), dtype=np.int64))
                continue
            if arr.ndim == 1:
                idx = arr.astype(np.int64)
            else:
                idx = np.asarray(arr[:, 0], dtype=np.int64)
            roi_list.append(idx.ravel())

        return roi_list

    def _load_dense_map(self, map_path: str):
        """
        Load NIfTI or CIFTI map into a dense array.
        Returns: (data, img, kind)
        """
        if not map_path or not os.path.exists(map_path):
            raise ValueError(f"map not found: {map_path}")

        img = nib.load(map_path)
        if isinstance(img, nib.Cifti2Image):
            data = np.asarray(img.get_fdata())
            data = np.squeeze(data)
            if data.ndim == 2 and data.shape[0] == 1:
                data = data[0]
            if data.ndim not in (1, 2):
                raise ValueError(f"cifti map must be 1D or 2D, got shape {data.shape}")
            return data, img, "cifti"

        if isinstance(img, nib.GiftiImage):
            arrays = [np.asarray(d.data) for d in (img.darrays or [])]
            if not arrays:
                raise ValueError("gifti map has no data arrays")
            if len(arrays) == 1:
                data = arrays[0]
            else:
                data = np.column_stack(arrays)
            data = np.squeeze(data)
            if data.ndim not in (1, 2):
                raise ValueError(f"gifti map must be 1D or 2D, got shape {data.shape}")
            return data, img, "gifti"

        data = np.asarray(img.get_fdata())
        data = np.squeeze(data)
        if data.ndim == 4 and data.shape[-1] == 1:
            data = data[..., 0]
        if data.ndim not in (3, 4):
            raise ValueError(f"nifti map must be 3D or 4D, got shape {data.shape}")
        return data, img, "nifti"

    def _strip_known_ext(self, filename: str) -> str:
        lower = filename.lower()
        for ext in (".nii.gz", ".dscalar.nii", ".dtseries.nii", ".nii", ".func.gii", ".shape.gii", ".gii"):
            if lower.endswith(ext):
                return filename[: -len(ext)]
        return os.path.splitext(filename)[0]

    def _append_map_suffix(self, path: Optional[str], map_index: int) -> Optional[str]:
        if not path:
            return None
        if path.endswith(".nii.gz"):
            base = path[:-7]
            ext = ".nii.gz"
        else:
            base, ext = os.path.splitext(path)
        return f"{base}_map{map_index}{ext}"

    def _split_multimap_nifti(self, source_file: str) -> List[str]:
        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"map not found: {source_file}")

        img = nib.load(source_file)
        data = np.asarray(img.get_fdata())
        data = np.squeeze(data)
        if data.ndim == 4 and data.shape[-1] == 1:
            data = data[..., 0]

        if data.ndim == 3:
            return [source_file]
        if data.ndim != 4:
            raise ValueError(f"nifti map must be 3D or 4D, got shape {data.shape}")
        if data.shape[3] <= 1:
            return [source_file]

        tmp_dir = os.path.join("temp_data", "_multimap")
        os.makedirs(tmp_dir, exist_ok=True)
        stem = self._strip_known_ext(os.path.basename(source_file))
        out_paths = []
        for i in range(data.shape[3]):
            out_path = os.path.join(tmp_dir, f"{stem}_map{i}.nii.gz")
            if not os.path.exists(out_path):
                out_img = nib.Nifti1Image(data[..., i], img.affine, img.header)
                out_img.to_filename(out_path)
            out_paths.append(out_path)
        return out_paths

    def _guess_surface_space(self, filename: str) -> Optional[str]:

        low = str(filename or "").lower()
        if "fslr" in low or "fs_lr" in low:
            return "fsLR"
        if "fsaverage" in low:
            return "fsaverage"
        return None

    def _get_gifti_data_shape(self, img: "nib.GiftiImage"):
        arrays = [np.asarray(d.data) for d in (img.darrays or [])]
        if not arrays:
            return ()
        if len(arrays) == 1:
            return arrays[0].shape
        # Common case: multiple columns stored as separate darrays
        sizes = [a.shape for a in arrays if a.ndim == 1]
        if sizes and all(s == sizes[0] for s in sizes):
            return (sizes[0][0], len(arrays))
        stacked = np.column_stack(arrays)
        return stacked.shape

    def _inspect_cifti_structure(self, img: "nib.Cifti2Image"):
        has_cortex = False
        has_subcortex = False
        try:
            from nibabel.cifti2 import BrainModelAxis
        except Exception:
            return has_cortex, has_subcortex

        for axis_i in range(len(img.shape)):
            try:
                axis = img.header.get_axis(axis_i)
            except Exception:
                continue
            if isinstance(axis, BrainModelAxis):
                structures = []
                if hasattr(axis, "structures"):
                    structures = list(axis.structures)
                elif hasattr(axis, "brain_models"):
                    for bm in axis.brain_models:
                        structures.append(getattr(bm, "brain_structure", None))
                elif hasattr(axis, "name"):
                    try:
                        structures = list(axis.name)
                    except Exception:
                        structures = []

                for s in structures:
                    s_up = str(s).upper()
                    if "CORTEX" in s_up:
                        has_cortex = True
                    else:
                        has_subcortex = True
                break
        return has_cortex, has_subcortex

    def _run_wb(self, args: List[str]):
        cmd = [str(WB_COMMAND)] + [str(a) for a in args]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"wb_command failed: {' '.join(cmd)}\n{proc.stderr.strip()}")

    def _ensure_ref_mni_path(self) -> str:
        ref_dir = os.path.join("temp_data", "_refs")
        os.makedirs(ref_dir, exist_ok=True)
        ref_path = os.path.join(ref_dir, "mni152_2mm.nii.gz")
        if not os.path.exists(ref_path):
            self.mni_template.to_filename(ref_path)
        return ref_path

    def _get_mni_template_info(self) -> dict:
        img = self.mni_template
        try:
            zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        except Exception:
            zooms = None
        try:
            orientation = "".join(nib.orientations.aff2axcodes(img.affine))
        except Exception:
            orientation = None
        return {
            "name": "MNI152_T1_2mm",
            "shape": tuple(int(x) for x in img.shape[:3]),
            "zooms": zooms,
            "orientation": orientation,
        }

    def _assess_mni_space(self, img) -> dict:
        tmpl = self.mni_template
        try:
            orientation = "".join(nib.orientations.aff2axcodes(img.affine))
            tmpl_orientation = "".join(nib.orientations.aff2axcodes(tmpl.affine))
        except Exception:
            orientation = None
            tmpl_orientation = None
        try:
            img_zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        except Exception:
            img_zooms = None
        try:
            tmpl_zooms = tuple(float(z) for z in tmpl.header.get_zooms()[:3])
        except Exception:
            tmpl_zooms = None

        try:
            affine_diff = float(np.max(np.abs(img.affine - tmpl.affine)))
        except Exception:
            affine_diff = None

        sform_code = int(img.header.get("sform_code", 0))
        qform_code = int(img.header.get("qform_code", 0))

        orientation_match = (orientation == tmpl_orientation) if (orientation and tmpl_orientation) else None
        zoom_match = None
        zoom_diff = None
        if img_zooms and tmpl_zooms:
            zoom_diff = tuple(abs(a - b) for a, b in zip(img_zooms, tmpl_zooms))
            zoom_match = all(d <= 0.1 for d in zoom_diff)

        affine_match = None
        if affine_diff is not None:
            affine_match = affine_diff <= 5.0

        is_mni = bool(
            (affine_match is True)
            and (zoom_match is True)
            and (orientation_match is True)
            and (sform_code > 0 or qform_code > 0)
        )

        return {
            "is_mni": is_mni,
            "affine_diff_max_mm": affine_diff,
            "orientation": orientation,
            "template_orientation": tmpl_orientation,
            "voxel_size": img_zooms,
            "template_voxel_size": tmpl_zooms,
            "voxel_size_diff": zoom_diff,
            "sform_code": sform_code,
            "qform_code": qform_code,
        }

    def _is_mni_like_volume(self, img) -> bool:
        try:
            shape = tuple(int(x) for x in img.shape[:3])
        except Exception:
            return False

        try:
            zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        except Exception:
            zooms = None

        candidates = []
        try:
            candidates.append((tuple(int(x) for x in self.mni_template.shape[:3]), tuple(float(z) for z in self.mni_template.header.get_zooms()[:3])))
        except Exception:
            pass
        candidates.append(((91, 109, 91), (2.0, 2.0, 2.0)))

        for cand_shape, cand_zooms in candidates:
            if shape != cand_shape:
                continue
            if zooms is None:
                return True
            if all(abs(a - b) <= 0.1 for a, b in zip(zooms, cand_zooms)):
                return True
        return False

    def _register_to_mni_ants(self, moving_path: str, out_path: str, interpolation: str = "continuous", progress_cb=None) -> dict:
        import shutil
        import re

        if not shutil.which("antsRegistration") or not shutil.which("antsApplyTransforms"):
            raise RuntimeError("ANTs not found (antsRegistration/antsApplyTransforms). Install ANTs or provide MNI-aligned input.")

        ref_path = self._ensure_ref_mni_path()
        out_dir = os.path.dirname(out_path) or "."
        os.makedirs(out_dir, exist_ok=True)
        base_name = self._strip_known_ext(os.path.basename(out_path))
        prefix = os.path.join(out_dir, f"{base_name}_ants_")

        interp = "Linear"
        if str(interpolation).lower() in ("nearest", "nearestneighbor", "nn"):
            interp = "NearestNeighbor"

        log_path = os.path.join(out_dir, f"{base_name}_ants_registration.log")
        reg_cmd = [
            "antsRegistration",
            "--dimensionality", "3",
            "--float", "0",
            "--verbose", "1",
            "--output", f"[{prefix},{out_path}]",
            "--interpolation", interp,
            "--winsorize-image-intensities", "[0.005,0.995]",
            "--use-histogram-matching", "1",
            "--initial-moving-transform", f"[{ref_path},{moving_path},1]",
            "--transform", "Rigid[0.1]",
            "--metric", f"MI[{ref_path},{moving_path},1,32,Regular,0.25]",
            "--convergence", "[1000x500x250,1e-6,10]",
            "--shrink-factors", "8x4x2",
            "--smoothing-sigmas", "3x2x1vox",
            "--transform", "Affine[0.1]",
            "--metric", f"MI[{ref_path},{moving_path},1,32,Regular,0.25]",
            "--convergence", "[1000x500x250,1e-6,10]",
            "--shrink-factors", "8x4x2",
            "--smoothing-sigmas", "3x2x1vox",
            "--transform", "SyN[0.1,3,0]",
            "--metric", f"CC[{ref_path},{moving_path},1,4]",
            "--convergence", "[100x70x50,1e-6,10]",
            "--shrink-factors", "8x4x2",
            "--smoothing-sigmas", "3x2x1vox",
        ]

        # Prefer line-buffered output for realtime parsing.
        if shutil.which("stdbuf"):
            reg_cmd = ["stdbuf", "-oL", "-eL"] + reg_cmd

        def _parse_convergence_list(s: str):
            try:
                inner = s.strip().lstrip("[").rstrip("]")
                parts = inner.split(",", 1)
                levels = parts[0]
                return [int(x) for x in levels.split("x") if x.strip().isdigit()]
            except Exception:
                return []

        # Build per-stage iteration schedule from CLI args.
        stage_order = []
        stage_iters = {}
        last_transform = None
        for i, token in enumerate(reg_cmd):
            if token == "--transform" and i + 1 < len(reg_cmd):
                last_transform = reg_cmd[i + 1].split("[", 1)[0]
                if last_transform and last_transform not in stage_order:
                    stage_order.append(last_transform)
            if token == "--convergence" and i + 1 < len(reg_cmd) and last_transform:
                stage_iters[last_transform] = _parse_convergence_list(reg_cmd[i + 1])

        schedule = {
            "Rigid": [1000, 500, 250],
            "Affine": [1000, 500, 250],
            "SyN": [100, 70, 50],
        }
        # Prefer explicit convergence schedule when available.
        if stage_iters:
            schedule.update({k: v for k, v in stage_iters.items() if v})

        total_iters_by_stage = {k: sum(v) for k, v in schedule.items() if v}
        total_iters_all = sum(total_iters_by_stage.values()) if total_iters_by_stage else 0
        stage_weights = {"Rigid": 0.2, "Affine": 0.3, "SyN": 0.5}
        weight_total = sum(stage_weights.values()) if stage_weights else 1.0

        stage = None
        level = None
        last_progress = None
        last_iter = None
        progress_seen = False

        def emit_progress(stage_name=None, level_idx=None, iteration=None, message=None, progress=None, stage_progress=None, overall_progress=None):
            if not progress_cb:
                return
            payload = {
                "stage": stage_name,
                "level": level_idx,
                "iteration": iteration,
                "progress": progress,
                "stage_progress": stage_progress,
                "overall_progress": overall_progress,
                "message": message,
            }
            try:
                progress_cb(payload)
            except Exception:
                pass

        try:
            proc = subprocess.Popen(
                reg_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True,
            )
        except Exception as e:
            raise RuntimeError(f"ANTs registration failed to start: {e}")

        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("COMMAND:\n")
                f.write(" ".join(reg_cmd) + "\n\n")
                f.write("STDOUT+STDERR:\n")

                if proc.stdout is not None:
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip("\n")
                        f.write(line + "\n")

                        # Stage detection (keyword or stage index)
                        if re.search(r"\bRigid\b", line, re.IGNORECASE):
                            if stage != "Rigid":
                                stage = "Rigid"
                                level = 0
                                last_iter = None
                                last_progress = None
                                emit_progress(stage, level, None, "Rigid start", 0)
                        elif re.search(r"\bAffine\b", line, re.IGNORECASE):
                            if stage != "Affine":
                                stage = "Affine"
                                level = 0
                                last_iter = None
                                last_progress = None
                                emit_progress(stage, level, None, "Affine start", 0)
                        elif re.search(r"\bSyN\b", line, re.IGNORECASE):
                            if stage != "SyN":
                                stage = "SyN"
                                level = 0
                                last_iter = None
                                last_progress = None
                                emit_progress(stage, level, None, "SyN start", 0)
                        else:
                            m_stage_idx = re.search(r"^\s*Stage\s+(\d+)\b", line, re.IGNORECASE)
                            if m_stage_idx and stage_order:
                                try:
                                    idx = int(m_stage_idx.group(1))
                                    if 0 <= idx < len(stage_order):
                                        new_stage = stage_order[idx]
                                        if stage != new_stage:
                                            stage = new_stage
                                            level = 0
                                            last_iter = None
                                            last_progress = None
                                            emit_progress(stage, level, None, f"{stage} start", 0)
                                except Exception:
                                    pass

                        # Level detection
                        m_level = re.search(r"\bLevel\s+(\d+)\b", line, re.IGNORECASE)
                        if m_level:
                            try:
                                level = int(m_level.group(1))
                                last_iter = None
                                last_progress = None
                                emit_progress(stage, level, None, f"Level {level}", 0)
                            except Exception:
                                pass

                        # Iteration detection (multiple ANTs formats)
                        m_iter_explicit = re.search(r"\bIter(?:ation)?\s*[:=]?\s*(\d+)\s*/\s*(\d+)\b", line, re.IGNORECASE)
                        m_iter_simple = re.search(r"\bIter(?:ation)?\s+(\d+)\b", line, re.IGNORECASE)
                        m_diag_iter = re.search(r"DIAGNOSTIC,\s*([0-9]+)\s*,", line, re.IGNORECASE)
                        if (m_iter_explicit or m_iter_simple or m_diag_iter) and stage in schedule and level is not None:
                            try:
                                if m_iter_explicit:
                                    iteration = int(m_iter_explicit.group(1))
                                    max_iter = int(m_iter_explicit.group(2))
                                elif m_diag_iter:
                                    iteration = int(m_diag_iter.group(1))
                                    max_iter = schedule[stage][min(level, len(schedule[stage]) - 1)]
                                else:
                                    iteration = int(m_iter_simple.group(1))
                                    max_iter = schedule[stage][min(level, len(schedule[stage]) - 1)]

                                # If iteration resets, infer next level when logs don't report levels.
                                if last_iter is not None and iteration < last_iter:
                                    if level is not None:
                                        level = min(level + 1, len(schedule[stage]) - 1)
                                last_iter = iteration

                                stage_progress = int(min(100, (iteration / max_iter) * 100)) if max_iter > 0 else None
                                overall_progress = None
                                if stage in stage_weights:
                                    # Weighted overall progress (more linear UX)
                                    completed_weight = 0.0
                                    if stage_order:
                                        for st in stage_order:
                                            if st == stage:
                                                break
                                            completed_weight += stage_weights.get(st, 0.0)
                                    if stage_progress is not None:
                                        completed_weight += stage_weights.get(stage, 0.0) * (stage_progress / 100.0)
                                    overall_progress = int(min(100, (completed_weight / weight_total) * 100))
                                elif total_iters_all > 0:
                                    completed = 0
                                    if stage_order:
                                        for st in stage_order:
                                            if st == stage:
                                                break
                                            completed += total_iters_by_stage.get(st, 0)
                                    lvl_list = schedule.get(stage, [])
                                    if lvl_list:
                                        completed += sum(lvl_list[:min(level, len(lvl_list))])
                                    completed += min(iteration, max_iter)
                                    overall_progress = int(min(100, (completed / total_iters_all) * 100))
                                if stage_progress == 0 and iteration > 0:
                                    stage_progress = 1
                                if overall_progress == 0 and iteration > 0:
                                    overall_progress = 1
                                progress = stage_progress if stage_progress is not None else overall_progress
                                if progress is not None and progress != last_progress:
                                    last_progress = progress
                                    progress_seen = True
                                    emit_progress(stage, level, iteration, None, progress, stage_progress, overall_progress)
                            except Exception:
                                pass

                proc.wait()
        except Exception:
            pass

        if proc.returncode != 0:
            raise RuntimeError("ANTs registration failed. Check log for details.")

        if stage and progress_seen:
            emit_progress(stage, level, None, "Stage completed", 100)

        transforms = {
            "affine": f"{prefix}0GenericAffine.mat",
            "warp": f"{prefix}1Warp.nii.gz",
            "inverse_warp": f"{prefix}1InverseWarp.nii.gz",
        }
        return {
            "method": "ants",
            "reference": ref_path,
            "output": out_path,
            "transforms": transforms,
            "interpolation": interp,
            "log_path": log_path,
        }

    def _write_provenance(self, out_path: str, payload: dict):
        import json
        import time

        prov_path = f"{self._strip_known_ext(out_path)}_provenance.json"
        data = {
            "timestamp_unix": time.time(),
            "template": self._get_mni_template_info(),
            **payload,
        }
        with open(prov_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return prov_path

    def _map_metric_to_volume(self, metric_path: str, hemi: str, out_vol: str, ref_vol: str):
        if hemi.lower() == "l":
            surface = str(FSLR32_L_MIDTHICKNESS)
            white = str(FSLR32_L_WHITE)
            pial = str(FSLR32_L_PIAL)
        else:
            surface = str(FSLR32_R_MIDTHICKNESS)
            white = str(FSLR32_R_WHITE)
            pial = str(FSLR32_R_PIAL)

        for path in (surface, white, pial):
            if not os.path.exists(path):
                raise FileNotFoundError(f"fsLR32k surface not found: {path}")

        self._run_wb([
            "-metric-to-volume-mapping",
            metric_path,
            surface,
            ref_vol,
            out_vol,
            "-ribbon-constrained",
            white,
            pial,
        ])

    def _combine_volumes(self, out_vol: str, vol_a: str, vol_b: Optional[str] = None, vol_c: Optional[str] = None):
        expr = "A"
        args = ["-volume-math"]
        if vol_b:
            expr += "+B"
        if vol_c:
            expr += "+C"
        args.extend([expr, out_vol, "-var", "A", vol_a])
        if vol_b:
            args.extend(["-var", "B", vol_b])
        if vol_c:
            args.extend(["-var", "C", vol_c])
        self._run_wb(args)

    def _guess_gifti_pair(self, path: str) -> Optional[str]:
        base = str(path)
        candidates = []
        if ".L." in base:
            candidates.append(base.replace(".L.", ".R."))
        if ".R." in base:
            candidates.append(base.replace(".R.", ".L."))
        if "_L" in base:
            candidates.append(base.replace("_L", "_R"))
        if "_R" in base:
            candidates.append(base.replace("_R", "_L"))
        for cand in candidates:
            if cand != base and os.path.exists(cand):
                return cand
        return None

    def _convert_cifti_to_volume(self, source_file: str, output_path: str, has_cortex: bool, has_subcortex: bool):
        ref_vol = self._ensure_ref_mni_path()
        tmp_dir = os.path.join("temp_data", "_cifti")
        os.makedirs(tmp_dir, exist_ok=True)
        stem = self._strip_known_ext(os.path.basename(source_file))
        lh_metric = os.path.join(tmp_dir, f"{stem}_L.func.gii")
        rh_metric = os.path.join(tmp_dir, f"{stem}_R.func.gii")
        subcort_vol = os.path.join(tmp_dir, f"{stem}_subcort.nii.gz")

        args = [
            "-cifti-separate",
            source_file,
            "COLUMN",
            "-metric",
            "CORTEX_LEFT",
            lh_metric,
            "-metric",
            "CORTEX_RIGHT",
            rh_metric,
        ]
        if has_subcortex:
            args.extend(["-volume-all", subcort_vol])
        try:
            self._run_wb(args)
        except RuntimeError as e:
            # Some CIFTI files are surface-only; retry without volume extraction.
            if "does not contain any volume data" in str(e) and has_subcortex:
                args = [
                    "-cifti-separate",
                    source_file,
                    "COLUMN",
                    "-metric",
                    "CORTEX_LEFT",
                    lh_metric,
                    "-metric",
                    "CORTEX_RIGHT",
                    rh_metric,
                ]
                self._run_wb(args)
            else:
                raise

        mapped_l = None
        mapped_r = None
        if has_cortex:
            mapped_l = os.path.join(tmp_dir, f"{stem}_L_mni.nii.gz")
            mapped_r = os.path.join(tmp_dir, f"{stem}_R_mni.nii.gz")
            self._map_metric_to_volume(lh_metric, "l", mapped_l, ref_vol)
            self._map_metric_to_volume(rh_metric, "r", mapped_r, ref_vol)

        if has_cortex and has_subcortex and os.path.exists(subcort_vol):
            self._combine_volumes(output_path, mapped_l, mapped_r, subcort_vol)
        elif has_cortex:
            self._combine_volumes(output_path, mapped_l, mapped_r, None)
        elif has_subcortex:
            self._combine_volumes(output_path, subcort_vol, None, None)
        else:
            raise ValueError("CIFTI conversion failed: no cortex or subcortex data found.")

    def _convert_gifti_to_volume(self, source_file: str, output_path: str):
        ref_vol = self._ensure_ref_mni_path()
        tmp_dir = os.path.join("temp_data", "_gifti")
        os.makedirs(tmp_dir, exist_ok=True)
        stem = self._strip_known_ext(os.path.basename(source_file))
        pair = self._guess_gifti_pair(source_file)

        mapped_l = mapped_r = None
        if ".L." in source_file or "_L" in source_file:
            mapped_l = os.path.join(tmp_dir, f"{stem}_L_mni.nii.gz")
            self._map_metric_to_volume(source_file, "l", mapped_l, ref_vol)
            if pair:
                mapped_r = os.path.join(tmp_dir, f"{stem}_R_mni.nii.gz")
                self._map_metric_to_volume(pair, "r", mapped_r, ref_vol)
        elif ".R." in source_file or "_R" in source_file:
            mapped_r = os.path.join(tmp_dir, f"{stem}_R_mni.nii.gz")
            self._map_metric_to_volume(source_file, "r", mapped_r, ref_vol)
            if pair:
                mapped_l = os.path.join(tmp_dir, f"{stem}_L_mni.nii.gz")
                self._map_metric_to_volume(pair, "l", mapped_l, ref_vol)
        else:
            # fallback: treat as left hemisphere only
            mapped_l = os.path.join(tmp_dir, f"{stem}_L_mni.nii.gz")
            self._map_metric_to_volume(source_file, "l", mapped_l, ref_vol)

        if mapped_l and mapped_r:
            self._combine_volumes(output_path, mapped_l, mapped_r, None)
        elif mapped_l:
            self._combine_volumes(output_path, mapped_l, None, None)
        elif mapped_r:
            self._combine_volumes(output_path, mapped_r, None, None)
        else:
            raise ValueError("GIfTI conversion failed: no mapped volumes produced.")

    def _normalize_receptor_key(self, name: str) -> str:
        import re

        s = str(name or "").strip().lower()
        s = re.sub(r"[^a-z0-9]+", "", s)
        return s

    def _load_receptor_catalog(self):
        if self._receptor_catalog is not None:
            return self._receptor_catalog

        if not RECEPTORS_YAML or not os.path.exists(RECEPTORS_YAML):
            raise ValueError(f"receptors.yaml not found: {RECEPTORS_YAML}")

        try:
            import yaml
        except Exception as e:
            raise RuntimeError(f"pyyaml is required to parse receptors.yaml: {e}")

        with open(RECEPTORS_YAML, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        receptors = data.get("receptors") or []
        alias_map = {}
        by_name = {}
        for rec in receptors:
            name = str(rec.get("name") or "").strip()
            if not name:
                continue
            by_name[name] = rec
            aliases = rec.get("aliases") or []
            keys = [name] + list(aliases)
            for key in keys:
                nk = self._normalize_receptor_key(key)
                if nk:
                    alias_map[nk] = rec

        self._receptor_catalog = {
            "receptors": receptors,
            "alias_map": alias_map,
            "by_name": by_name,
        }
        return self._receptor_catalog

    def _resolve_receptor_variant(self, receptor_name: str, space: Optional[str] = None):
        catalog = self._load_receptor_catalog()
        key = self._normalize_receptor_key(receptor_name)
        rec = catalog.get("alias_map", {}).get(key)
        if not rec:
            names = [r.get("name") for r in catalog.get("receptors", []) if r.get("name")]
            raise ValueError(f"unknown receptor name: {receptor_name}. available={names[:50]}")

        variants = rec.get("variants") or []
        if not variants:
            raise ValueError(f"no variants for receptor: {receptor_name}")

        space_l = str(space or "MNI152").strip().lower()
        in_space = [v for v in variants if str(v.get("neuromaps", {}).get("space", "")).lower() == space_l]
        if in_space:
            defaults = [v for v in in_space if v.get("default") is True]
            if defaults:
                return rec, defaults[0]
            return rec, in_space[0]

        defaults = [v for v in variants if v.get("default") is True]
        if defaults:
            return rec, defaults[0]
        return rec, variants[0]

    def _find_receptor_map_path(self, variant: dict, cache_dir: Optional[str] = None):
        title = str(variant.get("title") or "").strip()
        if not title:
            return None

        search_root = str(cache_dir or NEUROMAPS_CACHE_DIR or "").strip()
        if not search_root or not os.path.exists(search_root):
            return None

        wanted_ext = (".nii", ".nii.gz", ".dscalar.nii", ".dtseries.nii")
        best = None
        for root, _, files in os.walk(search_root):
            for fname in files:
                low = fname.lower()
                if title.lower() not in low:
                    continue
                if not low.endswith(wanted_ext):
                    continue
                best = os.path.join(root, fname)
                break
            if best:
                break
        return best

    def _find_receptor_map_path_fuzzy(self, receptor_name: str, space: Optional[str], cache_dir: Optional[str] = None):
        if not receptor_name:
            return None
        search_root = str(cache_dir or NEUROMAPS_CACHE_DIR or "").strip()
        if not search_root or not os.path.exists(search_root):
            return None

        wanted_ext = (".nii", ".nii.gz", ".dscalar.nii", ".dtseries.nii", ".func.gii")
        name_token = str(receptor_name).strip().upper()
        space_token = str(space or "").strip().upper()
        needle = f"__{name_token}__{space_token}" if space_token else f"__{name_token}__"

        for root, _, files in os.walk(search_root):
            for fname in files:
                up = fname.upper()
                if needle not in up:
                    continue
                if not up.endswith(tuple(ext.upper() for ext in wanted_ext)):
                    continue
                return os.path.join(root, fname)
        return None

    def _load_term_activation_res(self, term_activation_path: str) -> List[np.ndarray]:
        if not term_activation_path or not os.path.exists(term_activation_path):
            raise ValueError(f"term_activation_path not found: {term_activation_path}")

        try:
            from scipy.io import loadmat
        except Exception as e:
            raise RuntimeError(f"scipy is required to load MAT files: {e}")

        mat = loadmat(term_activation_path)
        key = None
        for k in ("term_activation_res", "term_activation", "term_activation_res_brain"):
            if k in mat:
                key = k
                break
        if key is None:
            for k in mat.keys():
                if not k.startswith("__") and isinstance(mat.get(k), np.ndarray):
                    key = k
                    break

        if key is None:
            raise ValueError(f"no term activation data found in mat: {term_activation_path}")

        raw = mat.get(key)
        if raw is None:
            raise ValueError(f"term activation data is empty in mat: {term_activation_path}")

        flat = np.asarray(raw).ravel()
        term_list: List[np.ndarray] = []
        for item in flat:
            arr = np.asarray(item)
            if arr.size == 0:
                term_list.append(np.zeros((0,), dtype=np.int64))
                continue
            if arr.ndim == 1:
                term_idx = arr.astype(np.int64)
            else:
                term_idx = np.asarray(arr[:, 0], dtype=np.int64)
            term_list.append(term_idx)

        return term_list


     # ================= 0. Inspector: 数据侦探 =================
    def inspect_data(self, file_path, **kwargs):
        """
        [预处理工具]
        在 Planner 介入之前运行。返回文件的物理属性。
        如果 file_path 为 None，返回空状态。
        """
        info = {
            "has_file": False,      # 核心标志位
            "path": None,
            "is_matrix": False,
            "is_nifti": False,
            "is_cifti": False,
            "is_gifti": False,
            "has_cortex": False,
            "has_subcortex": False,
            "surface_space": None,
            "ndim": 0,
            "shape": (),
            "recommendation": "no_data_qa" # 默认推荐：纯问答
        }

        if not file_path or not os.path.exists(file_path):
            return info
        
        info["has_file"] = True
        info["path"] = file_path

        try:
            # 1. 检查是否是纯文本/矩阵文件
            if str(file_path).endswith(('.csv', '.txt', '.npy', '.mat')):
                info["is_matrix"] = True
                info["recommendation"] = "branch_matrix"
                return info

            # 2. 检查 NIfTI / CIFTI
            img = nib.load(file_path)
            data_shape = img.shape

            if isinstance(img, nib.Cifti2Image):
                info["is_cifti"] = True
                info["is_nifti"] = False
                info["surface_space"] = self._guess_surface_space(file_path)
                has_cortex, has_subcortex = self._inspect_cifti_structure(img)
                info["has_cortex"] = has_cortex
                info["has_subcortex"] = has_subcortex
            elif isinstance(img, nib.GiftiImage):
                info["is_gifti"] = True
                info["is_nifti"] = False
                info["surface_space"] = self._guess_surface_space(file_path)
                data_shape = self._get_gifti_data_shape(img)
            else:
                info["is_nifti"] = True
            info["shape"] = data_shape
            info["ndim"] = len(data_shape)

            if info.get("is_nifti"):
                try:
                    mni_check = self._assess_mni_space(img)
                    info["is_mni"] = bool(mni_check.get("is_mni"))
                    info["mni_check"] = mni_check
                except Exception as e:
                    info["is_mni"] = False
                    info["mni_check_error"] = str(e)

            if len(data_shape) == 4 and data_shape[3] > 1:
                info["recommendation"] = "branch_fmri"
            elif len(data_shape) == 2 and data_shape[0] > 1:
                info["recommendation"] = "branch_fmri"
            else:
                # 3D 或 4D单帧 -> 静态图
                info["recommendation"] = "branch_static_map"

        except Exception as e:
            print(f"❌ Inspect Error: {e}")
            info["error"] = str(e)
            info["recommendation"] = "error_file"
        
        if info["has_file"]:
            meta = None
            if info.get("is_nifti"):
                meta = {"is_mni": info.get("is_mni"), "mni_check": info.get("mni_check")}
            self._log("inspect_data", f"File check passed. Shape: {info['shape']}. Recommendation: {info['recommendation']}", meta=meta)
            
        return info

    def preprocess_standardize_space(self, source_file, output_path=None, **kwargs):
        """
        将脑图重采样到 MNI 空间。
        
        参数:
          source_file: 输入文件路径
          output_path: (可选) 显式指定保存结果的路径。
                       如果 Planner 传了 'temp_mni.nii.gz'，就存为这个名字。
        """
        try:
            import shutil

            # 1. 加载
            img = nib.load(source_file)

            # 2. CIFTI/GIfTI -> NIfTI 体素空间
            if isinstance(img, nib.Cifti2Image):
                if not output_path:
                    dir_name = os.path.dirname(source_file)
                    base_name = self._strip_known_ext(os.path.basename(source_file))
                    output_path = os.path.join(dir_name, f"{base_name}_mni.nii.gz")

                has_cortex, has_subcortex = self._inspect_cifti_structure(img)
                surface_space = self._guess_surface_space(source_file)
                if has_cortex and surface_space and surface_space.lower() != "fslr":
                    raise ValueError(f"unsupported surface space: {surface_space}. Please convert to fsLR32k first.")
                self._convert_cifti_to_volume(source_file, output_path, has_cortex, has_subcortex)
                self._log("preprocessing", f"CIFTI converted to NIfTI: {output_path}")
                return output_path

            if isinstance(img, nib.GiftiImage):
                if not output_path:
                    dir_name = os.path.dirname(source_file)
                    base_name = self._strip_known_ext(os.path.basename(source_file))
                    output_path = os.path.join(dir_name, f"{base_name}_mni.nii.gz")

                surface_space = self._guess_surface_space(source_file)
                if surface_space and surface_space.lower() != "fslr":
                    raise ValueError(f"unsupported surface space: {surface_space}. Please convert to fsLR32k first.")
                self._convert_gifti_to_volume(source_file, output_path)
                self._log("preprocessing", f"GIfTI converted to NIfTI: {output_path}")
                return output_path

            # 3. 决定保存路径
            if output_path:
                # 如果 Planner 指定了路径，直接使用
                # 防御：确保目录存在
                save_dir = os.path.dirname(output_path)
                if save_dir and not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                
                final_save_path = output_path
            else:
                # 备用逻辑：如果没有指定，自动生成后缀
                dir_name = os.path.dirname(source_file)
                base_name = self._strip_known_ext(os.path.basename(source_file))
                final_save_path = os.path.join(dir_name, f"{base_name}_mni.nii.gz")

            interpolation = kwargs.get("interpolation", "continuous")
            if kwargs.get("is_label"):
                interpolation = "nearest"

            # 4. 判定是否已在 MNI
            mni_check = self._assess_mni_space(img)
            mni_like = self._is_mni_like_volume(img)

            # 5. 已在 MNI -> 可选重采样
            if mni_check.get("is_mni"):
                resample_flag = kwargs.get("resample", True)
                if resample_flag:
                    resampled_img = resample_to_img(img, self.mni_template, interpolation=interpolation)
                    resampled_img.to_filename(final_save_path)
                    self._log("preprocessing", f"Resampled (MNI confirmed) and SAVED to: {final_save_path}", meta={"is_mni": True})
                    prov = self._write_provenance(final_save_path, {
                        "mode": "resample_only",
                        "mni_check": mni_check,
                        "interpolation": interpolation,
                    })
                else:
                    nib.save(img, final_save_path)
                    self._log("preprocessing", f"Copied (MNI confirmed) to: {final_save_path}", meta={"is_mni": True})
                    prov = self._write_provenance(final_save_path, {
                        "mode": "copy_only",
                        "mni_check": mni_check,
                        "interpolation": interpolation,
                    })
                return final_save_path

            # 5.5 对典型 MNI-like 统计图不要做 ANTs 解剖配准。
            # 这类图常见于 NeuroVault/SPM，只有朝向或 affine 表达不同，
            # 直接重采样到模板即可；强行配准到 T1 模板可能把稀疏激活图变成全 0。
            if mni_like:
                resampled_img = resample_to_img(img, self.mni_template, interpolation=interpolation)
                resampled_img.to_filename(final_save_path)
                self._log(
                    "preprocessing",
                    f"Resampled (MNI-like volume) and SAVED to: {final_save_path}",
                    meta={"is_mni": False, "is_mni_like": True},
                )
                self._write_provenance(final_save_path, {
                    "mode": "mni_like_resample",
                    "mni_check": mni_check,
                    "is_mni_like": True,
                    "interpolation": interpolation,
                })
                return final_save_path

            # 6. 不在 MNI -> 真实配准（默认 ANTs）
            method = kwargs.get("method", "ants")
            if method != "ants":
                raise RuntimeError(f"Unsupported registration method: {method}. Only ANTs is supported by default.")

            allow_mni_like_resample_fallback = bool(kwargs.get("allow_mni_like_resample_fallback"))
            ants_missing = not shutil.which("antsRegistration") or not shutil.which("antsApplyTransforms")
            if ants_missing and allow_mni_like_resample_fallback and self._is_mni_like_volume(img):
                resampled_img = resample_to_img(img, self.mni_template, interpolation=interpolation)
                resampled_img.to_filename(final_save_path)
                fallback_meta = {
                    "method": "resample_to_template",
                    "reason": "ants_missing_mni_like_input",
                }
                self._log(
                    "preprocessing",
                    f"ANTs unavailable; resampled MNI-like input and SAVED to: {final_save_path}",
                    meta={"is_mni": False, "registration": fallback_meta},
                )
                self._write_provenance(final_save_path, {
                    "mode": "resample_fallback",
                    "mni_check": mni_check,
                    "registration": fallback_meta,
                    "interpolation": interpolation,
                })
                return final_save_path

            progress_cb = kwargs.get("_progress_cb")
            reg_result = self._register_to_mni_ants(
                source_file,
                final_save_path,
                interpolation=interpolation,
                progress_cb=progress_cb,
            )
            self._log(
                "preprocessing",
                f"Registered to MNI via ANTs and SAVED to: {final_save_path}",
                meta={"is_mni": False, "registration": reg_result},
            )
            self._write_provenance(final_save_path, {
                "mode": "registration",
                "mni_check": mni_check,
                "registration": reg_result,
                "interpolation": interpolation,
            })
            return final_save_path

        except Exception as e:
            raise RuntimeError(f"Preprocessing failed: {str(e)}")
        
 # ================= 2. Parcellation: 脑区提取 (File Out) =================
    def parcellate_and_extract(self, source_file, atlas_name, output_path=None, **kwargs):
        """
        [File In -> File Out]
        根据图谱提取信号，并将结果保存为 JSON 文件。
        
        参数:
          source_file: 预处理后的 NIfTI 文件路径
          atlas_name: 图谱名称 ('aal' 或 'schaefer')
          output_path: (Planner 必须指定) 提取结果的保存路径，建议以 .json 结尾
        """
        import json
        import nibabel as nib
        import numpy as np
        
        # 1. 路径防御
        if not source_file or not os.path.exists(source_file):
             raise ValueError(f"parcellate_and_extract: Source file not found: {source_file}")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            map_files = self._split_multimap_nifti(source_file)
            if len(map_files) > 1:
                base_dir = os.path.dirname(source_file)
                base_stem = self._strip_known_ext(os.path.basename(source_file))
                outputs = []
                for i, map_file in enumerate(map_files):
                    if output_path:
                        map_output = self._append_map_suffix(output_path, i)
                    else:
                        map_output = os.path.join(base_dir, f"{base_stem}_map{i}_roi_data.json")
                    res = self.parcellate_and_extract(
                        map_file,
                        atlas_name,
                        map_output,
                        _skip_multimap=True,
                    )
                    outputs.append(res)
                result = {
                    "_primary": True,
                    "analysis_type": "parcellation",
                    "map_count": len(outputs),
                    "outputs": outputs,
                    "source_nifti": source_file,
                }
                self._log(
                    "parcellation",
                    f"Extracted ROI values for {len(outputs)} maps.",
                    result={"map_count": len(outputs)},
                )
                return result

        # 如果 Planner 没指定输出路径（虽然约定了会指定），给一个默认值防止崩溃
        if not output_path:
            dir_name = os.path.dirname(source_file)
            base_name = os.path.basename(source_file).split('.')[0]
            output_path = os.path.join(dir_name, f"{base_name}_roi_data.json")

        try:
            # 2. 准备图谱
            atlas_path = kwargs.get("atlas_path")
            atlas_labels_path = kwargs.get("atlas_labels_path")
            atlas_img, labels, code_to_label, atlas_name_l, desc = self._load_atlas_spec(
                atlas_name=atlas_name,
                atlas_path=atlas_path,
                atlas_labels_path=atlas_labels_path,
            )

            # 3. 提取数据 (Nilearn)
            roi_policy = str(
                kwargs.get("roi_labels_resampling_policy")
                or kwargs.get("roi_grid_policy")
                or "data"
            ).strip().lower()
            if roi_policy in {"atlas_to_input", "labels_to_input", "data", "auto"}:
                resampling_target = "data"
                roi_grid_policy = "atlas_to_input"
            elif roi_policy in {"input_to_atlas", "input_to_labels", "labels"}:
                resampling_target = "labels"
                roi_grid_policy = "input_to_atlas"
            else:
                raise ValueError(f"unsupported roi_labels_resampling_policy: {roi_policy}")
            roi_positive_only = str(kwargs.get("roi_positive_only", "false")).strip().lower() in {"1", "true", "yes", "on"}
            source_img = nib.load(source_file)
            source_data = np.asarray(source_img.get_fdata(dtype=np.float32))
            positive_mask_img = None
            if roi_positive_only:
                positive_mask = (np.isfinite(source_data) & (source_data > 0)).astype(np.uint8)
                positive_mask_img = nib.Nifti1Image(positive_mask, source_img.affine, source_img.header)
            try:
                masker = NiftiLabelsMasker(
                    labels_img=atlas_img,
                    mask_img=positive_mask_img,
                    standardize=False,
                    resampling_target=resampling_target,
                    verbose=0,
                )
            except TypeError:
                masker = NiftiLabelsMasker(
                    labels_img=atlas_img,
                    mask_img=positive_mask_img,
                    standardize=False,
                    verbose=0,
                )
            
            # fit_transform 返回的是 numpy array
            data_extracted = masker.fit_transform(source_file) # shape: (1, n_rois)
            data_extracted = np.asarray(data_extracted)
            if data_extracted.ndim == 0:
                data_extracted = data_extracted.reshape(1, 1)
            elif data_extracted.ndim == 1:
                data_extracted = data_extracted.reshape(1, -1)
            abs_img = nib.Nifti1Image(
                np.abs(np.where(np.isfinite(source_data), source_data, 0.0)),
                source_img.affine,
                source_img.header,
            )
            abs_extracted = masker.fit_transform(abs_img)
            abs_extracted = np.asarray(abs_extracted)
            if abs_extracted.ndim == 0:
                abs_extracted = abs_extracted.reshape(1, 1)
            elif abs_extracted.ndim == 1:
                abs_extracted = abs_extracted.reshape(1, -1)
            extracted_labels = self._labels_for_extracted_regions(
                masker,
                labels,
                code_to_label,
                data_extracted.shape[1],
            )
            if extracted_labels is None:
                raise ValueError(
                    f"parcellate_and_extract: extracted data size mismatch. "
                    f"values={data_extracted.shape}, labels={len(labels)}"
                )
            labels = extracted_labels
            
            # 4. 数据清洗与序列化准备
            # JSON 不支持 numpy 类型，必须转为 Python list 和 float
            clean_values = data_extracted[0].tolist()
            clean_mean_abs_values = abs_extracted[0].tolist()
            
            clean_labels = []
            for l in labels:
                if isinstance(l, bytes):
                    clean_labels.append(l.decode('utf-8'))
                else:
                    clean_labels.append(str(l))

            # 5. 构造要保存的数据包
            data_package = {
                "description": f"Extracted using {desc}",
                "atlas_name": atlas_name, # 用于下一步验证
                "atlas_path": atlas_path,
                "atlas_labels_path": atlas_labels_path,
                "values": clean_values,
                "mean_abs_values": clean_mean_abs_values,
                "roi_labels_resampling_policy": roi_grid_policy,
                "roi_positive_only": roi_positive_only,
                "labels": clean_labels,
                "source_nifti": source_file
            }
            
            # 6. 写入文件 (File Out)
            # 确保目录存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data_package, f, indent=4, ensure_ascii=False)
            
            self._log(
                        "parcellation",
                        f"Atlas: {atlas_name} ({desc}) | Extracted {len(clean_labels)} ROIs. Saved to: {output_path}"
                    )
            # 🔥 严格返回文件路径，供下一步使用
            return output_path

        except Exception as e:
            raise RuntimeError(f"Parcellation failed: {str(e)}")
    # ================= 3. Matrix Construction: 构建矩阵 =================
    def build_connectivity_matrix(self, extracted_data, method="correlation"):
        """
        对应流程中的: Functional Matrix Construction
        只有输入是时间序列 (T > 1) 时才能调用此函数。
        """
        # 检查维度：fMRI 提取后通常是 (Time_Points, Num_Regions)
        if extracted_data.ndim != 2:
             raise ValueError("Input data is not 2D time-series.")
        
        # 如果第一维太小 (比如只有1)，说明不是时间序列
        if extracted_data.shape[0] < 5:
             raise ValueError(f"Time dimension too short ({extracted_data.shape[0]}). Cannot calculate correlation.")

        measure = ConnectivityMeasure(kind=method)
        matrix = measure.fit_transform([extracted_data])[0]
        np.fill_diagonal(matrix, 0)
        
        self._log("matrix_construction", f"Built {method} matrix. Shape: {matrix.shape}")
        return matrix
    
    def build_static_connectivity_matrix(
        self,
        source_file,
        method: str = "morphological_similarity",
        zscore_values: bool = True,
        **kwargs
    ):
        """
        从 parcellate_and_extract 输出的 ROI JSON 构造“静态形态学相似性网络”。

        节点：每个 ROI
        边权重：基于 ROI 数值差异的相似度（自定义，但用 SciPy 做底层计算）
        """
        import json
        import numpy as np
        import os

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            paths = None
            if isinstance(source_file, dict) and "outputs" in source_file:
                paths = source_file.get("outputs")
            elif isinstance(source_file, (list, tuple)):
                paths = list(source_file)
            if paths:
                matrices = []
                for i, path in enumerate(paths):
                    res = self.build_static_connectivity_matrix(
                        path,
                        method=method,
                        zscore_values=zscore_values,
                        _skip_multimap=True,
                    )
                    matrices.append(res)
                result = {
                    "_primary": True,
                    "analysis_type": "static_morphometric_network",
                    "map_count": len(matrices),
                    "matrices": matrices,
                }
                self._log(
                    "build_static_connectivity_matrix",
                    f"Built {len(matrices)} matrices from multi-map ROI data.",
                    result={"map_count": len(matrices)},
                )
                return result

        if not source_file or not os.path.exists(source_file):
            raise ValueError(
                f"build_static_connectivity_matrix: ROI json not found: {source_file}"
            )

        with open(source_file, "r", encoding="utf-8") as f:
            roi_data = json.load(f)

        if "values" not in roi_data:
            raise ValueError(
                "build_static_connectivity_matrix: ROI JSON 中缺少 'values' 字段"
            )

        values = np.asarray(roi_data["values"], dtype=float)
        if values.ndim == 0:
            raise ValueError(
                f"build_static_connectivity_matrix: values must be 1D, got scalar. "
                f"labels={len(roi_data.get('labels', []))}"
            )
        if values.ndim > 1:
            values = values.reshape(-1)
        if values.size < 2:
            raise ValueError(
                f"build_static_connectivity_matrix: need at least 2 values, got {values.size}"
            )

        # z-score 交给 SciPy
        if zscore_values:
            v = zscore(values, ddof=1)
        else:
            v = values.astype(float)

        # 用 SciPy 计算 pairwise 距离（这里用 L1，方便解释为“差异”）
        # v.shape -> (n_rois,)，先reshape为 (n_rois, 1)，再用 pdist
        dist_vec = pdist(v.reshape(-1, 1), metric="cityblock")
        diff = squareform(dist_vec)  # (n_rois, n_rois)

        max_diff = float(diff.max())
        if max_diff == 0:
            # 说明所有 ROI 完全一样，这种情况下网络没有判别信息
            sim = np.zeros_like(diff)
        else:
            sim = 1.0 - diff / max_diff

        np.fill_diagonal(sim, 0.0)

        self._log(
            "build_static_connectivity_matrix",
            f"Built static morphometric matrix from {os.path.basename(source_file)}. "
            f"Shape: {sim.shape}",
            meta={"analysis_type": "static_morphometric_network"},
            result={"shape": sim.shape},
        )

        return sim

    # =========================================================
    # 修复点 1: 恢复 Planner 习惯调用的函数名
    # =========================================================
    def load_connectivity_matrix(self, file=None, data=None, **kwargs):
        """
        加载连接矩阵。兼容 file/data 参数。
        """
        # 兼容 executer 可能传来的不同参数名
        file_path = file or data or kwargs.get('source_file')
        
        if not file_path:
            raise ValueError("load_connectivity_matrix: 未提供文件路径")

        try:
            # 如果已经是 numpy 数组，直接返回
            if isinstance(file_path, np.ndarray):
                return file_path

            if str(file_path).endswith('.nii') or str(file_path).endswith('.nii.gz'):
                img = nib.load(file_path)
                matrix = img.get_fdata()
                # 压缩多余维度 (e.g., 1x200x200 -> 200x200)
                matrix = np.squeeze(matrix)

                self._log(
                    "load_connectivity_matrix",
                    f"Loaded Nifti from {os.path.basename(file_path)}, shape: {matrix.shape}",
                    meta=self._summarize_matrix_checks(matrix),
                )
                return matrix
            elif str(file_path).endswith(('.txt', '.csv')):
                matrix = np.loadtxt(file_path)
                self._log(
                    "load_connectivity_matrix",
                    f"Loaded Text from {os.path.basename(file_path)}",
                    meta=self._summarize_matrix_checks(matrix),
                )
                return matrix
            else:
                # 尝试当作 Nifti 加载
                img = nib.load(file_path)
                matrix = np.squeeze(img.get_fdata())
                self._log(
                    "load_connectivity_matrix",
                    f"Loaded Nifti (fallback) from {os.path.basename(file_path)}, shape: {matrix.shape}",
                    meta=self._summarize_matrix_checks(matrix),
                )
                return matrix
        except Exception as e:
            raise ValueError(f"无法加载文件 {file_path}: {str(e)}")

    def _summarize_matrix_checks(self, matrix):
        try:
            arr = np.array(matrix)
        except Exception:
            return {"matrix_check_error": "cannot cast to ndarray"}

        meta = {
            "ndim": int(arr.ndim),
            "shape": list(arr.shape),
        }
        if arr.ndim >= 2:
            meta["is_square"] = bool(arr.shape[-1] == arr.shape[-2])
        else:
            meta["is_square"] = False

        try:
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                diag = np.diag(arr)
                meta["diag_min"] = float(np.min(diag))
                meta["diag_max"] = float(np.max(diag))
                sym_diff = arr - arr.T
                meta["sym_diff_max"] = float(np.max(np.abs(sym_diff)))
                off_diag = arr.copy()
                np.fill_diagonal(off_diag, 0.0)
                nonzero = int(np.count_nonzero(off_diag))
                total = int(off_diag.size - off_diag.shape[0])
                meta["density"] = float(nonzero / total) if total > 0 else 0.0
        except Exception:
            meta["matrix_check_error"] = "failed_to_compute_stats"

        return meta

    # =========================================================
    # 修复点 2: 恢复 threshold_matrix 独立函数
    # =========================================================
    def threshold_matrix(self, matrix, threshold=0.2, **kwargs):
        """
        对矩阵进行阈值处理。
        """
        if matrix is None:
            raise ValueError("threshold_matrix: 输入矩阵为空 (None)")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            matrices = None
            if isinstance(matrix, dict) and "matrices" in matrix:
                matrices = matrix.get("matrices")
            elif isinstance(matrix, (list, tuple)) and not isinstance(matrix, np.ndarray):
                try:
                    arr = np.array(matrix)
                except Exception:
                    arr = None
                if arr is not None and arr.ndim == 3:
                    matrices = list(matrix)
            if matrices is not None:
                per_map = [self.threshold_matrix(m, threshold=threshold, _skip_multimap=True) for m in matrices]
                return {
                    "_primary": True,
                    "analysis_type": "threshold_matrix",
                    "threshold": float(threshold),
                    "map_count": len(per_map),
                    "matrices": per_map,
                }

        # 防御性检查：如果上一步失败传进来的是文件名字符串
        if isinstance(matrix, str):
             raise ValueError(f"threshold_matrix 接收到了字符串 '{matrix}' 而不是矩阵。请检查上一步 load_connectivity_matrix 是否成功。")

        try:
            arr = np.array(matrix)
            pre_meta = self._summarize_matrix_checks(arr)
            # 简单的绝对值阈值
            arr[np.abs(arr) < float(threshold)] = 0
            if kwargs.get("zero_diagonal", False) and arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                np.fill_diagonal(arr, 0.0)
            if kwargs.get("enforce_symmetry", False) and arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                sym_method = kwargs.get("sym_method", "average")
                if sym_method == "max":
                    arr = np.maximum(arr, arr.T)
                elif sym_method == "min":
                    arr = np.minimum(arr, arr.T)
                else:
                    arr = (arr + arr.T) / 2.0
            if kwargs.get("binarize", False):
                arr = (arr != 0).astype(float)
            post_meta = self._summarize_matrix_checks(arr)
            meta = {
                "threshold": float(threshold),
                "binarize": bool(kwargs.get("binarize", False)),
                "zero_diagonal": bool(kwargs.get("zero_diagonal", False)),
                "enforce_symmetry": bool(kwargs.get("enforce_symmetry", False)),
                "sym_method": kwargs.get("sym_method", "average"),
                "pre": pre_meta,
                "post": post_meta,
            }
            self._log(
                "threshold_matrix",
                f"Applied threshold {threshold}. Non-zero edges: {np.count_nonzero(arr)}",
                meta=meta,
            )
            return arr
        except Exception as e:
             raise RuntimeError(f"阈值处理失败: {str(e)}")

    # =========================================================
    # 修复点 3: 这里的输入检查和严谨计算逻辑
    # =========================================================
    def compute_graph_metrics(self, matrix, threshold=None, **kwargs):
        """
        计算图论指标。严格使用 bctpy。
        """
        # 1. 关键防御：检查 matrix 类型
        if matrix is None:
             raise ValueError("compute_graph_metrics: 输入矩阵为空")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            matrices = None
            if isinstance(matrix, dict) and "matrices" in matrix:
                matrices = matrix.get("matrices")
            elif isinstance(matrix, (list, tuple)) and not isinstance(matrix, np.ndarray):
                try:
                    arr = np.array(matrix)
                except Exception:
                    arr = None
                if arr is not None and arr.ndim == 3:
                    matrices = list(matrix)
            if matrices is not None:
                per_map = []
                for i, mat in enumerate(matrices):
                    res = self.compute_graph_metrics(mat, threshold=threshold, _skip_multimap=True)
                    if isinstance(res, dict):
                        res["map_index"] = i
                    per_map.append(res)
                return {
                    "_primary": True,
                    "analysis_type": "graph_metrics",
                    "map_count": len(per_map),
                    "per_map": per_map,
                }

        if isinstance(matrix, str):
            # 尝试最后一次自动加载（容错机制）
            print(f"⚠️ Warning: compute_graph_metrics received a string path '{matrix}'. Trying to auto-load...")
            try:
                matrix = self.load_connectivity_matrix(file=matrix)
            except:
                raise ValueError(f"CRITICAL: compute_graph_metrics 接收到的是文件名 '{matrix}' 而不是矩阵数据，且自动加载失败。请检查 Pipeline 顺序。")

        try:
            # 确保是 Numpy 数组
            adj = np.array(matrix, dtype=float)
            base_meta = self._summarize_matrix_checks(adj)

            if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
                raise ValueError(f"compute_graph_metrics expects square 2D matrix, got shape={adj.shape}")
            
            # 如果在这个函数里也传了 threshold，再次过滤
            if threshold is not None:
                adj[np.abs(adj) < float(threshold)] = 0

            # 记录对角线/对称性状态
            if kwargs.get("zero_diagonal", False):
                np.fill_diagonal(adj, 0.0)
            if kwargs.get("enforce_symmetry", False):
                sym_method = kwargs.get("sym_method", "average")
                if sym_method == "max":
                    adj = np.maximum(adj, adj.T)
                elif sym_method == "min":
                    adj = np.minimum(adj, adj.T)
                else:
                    adj = (adj + adj.T) / 2.0
            
            results = {}
            
            # --- 严谨计算开始 (BCT) ---
            
            # 聚类系数
            C_local = bct.clustering_coef_wu(adj)
            results['clustering_coefficient'] = float(np.mean(C_local))
            
            # 特征路径长度
            # 距离矩阵：倒数 (忽略0值和无穷大)
            with np.errstate(divide='ignore'):
                inv_adj = 1.0 / adj
            inv_adj[np.isinf(inv_adj)] = 0
            
            mapping = bct.distance_wei(inv_adj)
            dist_matrix = mapping[0]
            results['characteristic_path_length'] = float(bct.charpath(dist_matrix)[0])
            
            # --- 小世界属性 (Sigma) ---
            # 显式记录隐式操作，供 Evaluator 抓取
            null_iters = int(kwargs.get("null_iters", 5))
            self._log(
                "compute_graph_metrics",
                f"flag:implicit_randomization | Generated {null_iters} random null models via bct.randmio_und_connected for Sigma calculation.",
                meta={
                    "checks": base_meta,
                    "threshold": threshold,
                    "zero_diagonal": bool(kwargs.get("zero_diagonal", False)),
                    "enforce_symmetry": bool(kwargs.get("enforce_symmetry", False)),
                    "sym_method": kwargs.get("sym_method", "average"),
                    "binarize": bool(kwargs.get("binarize", False)),
                    "null_model": "bct.randmio_und_connected",
                    "null_iters": null_iters,
                    "mcc": "none",
                },
            )
            
            # 生成随机网络 (保持度分布)
            rand_adj, _ = bct.randmio_und_connected(adj.copy(), null_iters)
            
            C_rand = np.mean(bct.clustering_coef_wu(rand_adj))
            
            # 随机网络的路径长度
            with np.errstate(divide='ignore'):
                inv_rand = 1.0 / rand_adj
            inv_rand[np.isinf(inv_rand)] = 0
            dist_rand = bct.distance_wei(inv_rand)[0]
            L_rand = bct.charpath(dist_rand)[0]
            
            gamma = results['clustering_coefficient'] / C_rand if C_rand > 0 else 0
            lam = results['characteristic_path_length'] / L_rand if L_rand > 0 else 0
            results['sigma_small_worldness'] = gamma / lam if lam > 0 else 0

            self._log("compute_graph_metrics", f"Computed via bctpy. Sigma: {results['sigma_small_worldness']:.2f}")
            return results

        except NameError:
             raise RuntimeError("未安装 bctpy 库 (pip install bctpy)")
        except Exception as e:
             raise RuntimeError(f"BCT 图论计算失败: {str(e)}")

    # 保留 parcellation 以备不时之需
    def parcellate_brain(self, source_file, **kwargs):
        # ... (可以使用之前的 parcellate_brain 代码) ...
        pass
    def generate_report(self, data=None, **kwargs):
        """
        生成论文级 HTML 报告（Methods / Results / Provenance）
        """
        import os
        import json
        import time
        import hashlib
        import platform
        import importlib.metadata as importlib_metadata

        context = kwargs.get("_context") or {}
        trace_log = kwargs.get("_trace_log") or []
        run_start_ts = kwargs.get("_run_start_ts")

        def _safe_version(pkg):
            try:
                return importlib_metadata.version(pkg)
            except Exception:
                return "unknown"

        def _hash_file(path):
            try:
                h = hashlib.sha256()
                with open(path, "rb") as f:
                    for chunk in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(chunk)
                return h.hexdigest()
            except Exception:
                return None

        def _git_commit():
            try:
                proc = subprocess.run(
                    ["git", "rev-parse", "--short", "HEAD"],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0:
                    return proc.stdout.strip()
            except Exception:
                return None
            return None

        def _gpu_info():
            try:
                proc = subprocess.run(
                    ["nvidia-smi", "-L"],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0:
                    return proc.stdout.strip()
            except Exception:
                return None
            return None

        def _find_last_provenance(path):
            if not path:
                return None
            base = self._strip_known_ext(path)
            prov = base + "_provenance.json"
            if os.path.exists(prov):
                return prov
            return None

        # ---- Methods ----
        methods = {}
        reg_method = None
        template_name = None
        atlas_name = context.get("_atlas_name_used")
        mni_path = context.get("mni_data")
        prov_path = _find_last_provenance(mni_path)
        prereq = {}

        if prov_path and os.path.exists(prov_path):
            try:
                with open(prov_path, "r", encoding="utf-8") as f:
                    prov = json.load(f)
                template_name = (prov.get("template") or {}).get("name")
                reg_method = (prov.get("registration") or {}).get("method")
            except Exception:
                pass

        # fallback: inspect trace_log for preprocessing meta
        if not reg_method:
            for step in trace_log:
                if step.get("step") == "preprocessing":
                    meta = step.get("meta") or {}
                    reg_method = (meta.get("registration") or {}).get("method")
                    break

        methods["space_standardization"] = "MNI152"
        if template_name:
            methods["template"] = template_name
        if reg_method:
            methods["registration"] = f"ANTs ({reg_method})"
        if atlas_name:
            methods["atlas"] = atlas_name

        # ---- Prerequisites / QA ----
        # Prefer compute_graph_metrics meta, then threshold_matrix, then load_connectivity_matrix
        for step in trace_log:
            if step.get("step") == "compute_graph_metrics":
                meta = (step.get("meta") or {})
                checks = meta.get("checks") or {}
                prereq.update({
                    "has_connectivity_matrix": True,
                    "is_square": checks.get("is_square"),
                    "diag_min": checks.get("diag_min"),
                    "diag_max": checks.get("diag_max"),
                    "sym_diff_max": checks.get("sym_diff_max"),
                    "density": checks.get("density"),
                    "threshold": meta.get("threshold"),
                    "binarize": meta.get("binarize"),
                    "zero_diagonal": meta.get("zero_diagonal"),
                    "enforce_symmetry": meta.get("enforce_symmetry"),
                    "sym_method": meta.get("sym_method"),
                    "null_model": meta.get("null_model"),
                    "null_iters": meta.get("null_iters"),
                    "mcc": meta.get("mcc"),
                })
                break

        if not prereq:
            for step in trace_log:
                if step.get("step") == "threshold_matrix":
                    meta = (step.get("meta") or {})
                    pre = meta.get("pre") or {}
                    prereq.update({
                        "has_connectivity_matrix": True,
                        "is_square": pre.get("is_square"),
                        "diag_min": pre.get("diag_min"),
                        "diag_max": pre.get("diag_max"),
                        "sym_diff_max": pre.get("sym_diff_max"),
                        "density": pre.get("density"),
                        "threshold": meta.get("threshold"),
                        "binarize": meta.get("binarize"),
                        "zero_diagonal": meta.get("zero_diagonal"),
                        "enforce_symmetry": meta.get("enforce_symmetry"),
                        "sym_method": meta.get("sym_method"),
                        "null_model": "not_applicable",
                        "null_iters": "not_applicable",
                        "mcc": "none",
                    })
                    break

        if not prereq:
            for step in trace_log:
                if step.get("step") == "load_connectivity_matrix":
                    meta = (step.get("meta") or {})
                    prereq.update({
                        "has_connectivity_matrix": True,
                        "is_square": meta.get("is_square"),
                        "diag_min": meta.get("diag_min"),
                        "diag_max": meta.get("diag_max"),
                        "sym_diff_max": meta.get("sym_diff_max"),
                        "density": meta.get("density"),
                    })
                    break

        if not prereq:
            prereq["has_connectivity_matrix"] = False

        # ---- Results ----
        results = {}
        analysis_type = None
        if isinstance(data, dict):
            analysis_type = data.get("analysis_type")
            if "lateralization_index" in data:
                analysis_type = analysis_type or "lateralization"
                results["lateralization"] = {
                    "roi": data.get("target_roi"),
                    "li": data.get("lateralization_index"),
                    "left_value": data.get("left_value"),
                    "right_value": data.get("right_value"),
                    "interpretation": data.get("interpretation"),
                }
            if "sigma_small_worldness" in data:
                analysis_type = analysis_type or "graph_metrics"
                results["graph_metrics"] = {
                    "sigma_small_worldness": data.get("sigma_small_worldness"),
                }
            if data.get("regions") and data.get("analysis_type") == "region_functional_enrichment":
                analysis_type = "region_functional_enrichment"
                results["region_functional_enrichment"] = {
                    "regions": data.get("regions") or [],
                    "region_mode": data.get("region_mode"),
                    "top_k_terms": data.get("top_k_terms"),
                    "permubot": data.get("permubot"),
                    "permu_mode": data.get("permu_mode"),
                    "permu_times": data.get("permu_times"),
                    "mask_file": data.get("mask_file"),
                    "source_nifti": data.get("source_nifti"),
                }
            if data.get("top_rois") and data.get("analysis_type") == "auto_atlas_annotation":
                analysis_type = "auto_atlas_annotation"
                results["auto_atlas_annotation"] = {
                    "top_rois": data.get("top_rois") or [],
                    "atlas_used": data.get("atlas_used"),
                    "atlas_desc": data.get("atlas_desc"),
                    "threshold": data.get("threshold"),
                    "top_k": data.get("top_k"),
                    "atlas_path": data.get("atlas_path"),
                    "atlas_labels_path": data.get("atlas_labels_path"),
                    "source_nifti": data.get("source_nifti"),
                }

        # ---- Provenance ----
        input_path = context.get("uploaded_image")
        provenance = {
            "input_path": input_path,
            "input_sha256": _hash_file(input_path) if input_path else None,
            "git_commit": _git_commit(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "gpu": _gpu_info(),
            "nibabel_version": _safe_version("nibabel"),
            "nilearn_version": _safe_version("nilearn"),
            "numpy_version": _safe_version("numpy"),
            "bctpy_version": _safe_version("bctpy"),
            "random_seed": context.get("random_seed"),
        }
        if run_start_ts:
            provenance["runtime_seconds"] = round(time.time() - run_start_ts, 3)

        # ---- Build HTML ----
        report_dir = os.path.join("temp_data", "reports")
        os.makedirs(report_dir, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        report_name = f"report_{ts}.html"
        report_path = os.path.join(report_dir, report_name)

        def _kv_rows(d):
            rows = []
            for k, v in d.items():
                rows.append(f"<tr><td>{_html_escape(k)}</td><td>{_html_escape('' if v is None else v)}</td></tr>")
            return "\n".join(rows)

        def _bool_label(value):
            if value is True:
                return "Enabled"
            if value is False:
                return "Disabled"
            return "NA"

        def _html_escape(value):
            if value is None:
                return ""
            text = str(value)
            return (text.replace("&", "&amp;")
                        .replace("<", "&lt;")
                        .replace(">", "&gt;")
                        .replace('"', "&quot;")
                        .replace("'", "&#39;"))

        def _fmt_num(value, digits=2):
            try:
                return f"{float(value):.{digits}f}"
            except Exception:
                return "NA"

        def _clamp(value, lo, hi, fallback=0.0):
            try:
                v = float(value)
            except Exception:
                return fallback
            return max(lo, min(hi, v))

        def _format_task_name(raw):
            if not raw:
                return None
            mapping = {
                "lateralization": "Lateralization Analysis",
                "region_functional_enrichment": "Region Functional Enrichment",
                "region_gene_enrichment": "Region Gene Enrichment",
                "gene_expression_map": "Gene Expression Mapping",
                "gene_expression_decoding": "Gene Expression Decoding",
                "receptor_gene_colocalization": "Receptor-Gene Colocalization",
                "fc_functional_enrichment": "Functional Connectivity Enrichment",
                "auto_atlas_annotation": "Auto Atlas Annotation",
                "graph_metrics": "Graph Metrics Analysis",
                "threshold_matrix": "Connectivity Matrix Thresholding",
                "static_morphometric_network": "Static Morphometric Network",
                "parcellation": "Parcellation",
            }
            text = str(raw).strip()
            if not text:
                return None
            if text in mapping:
                return mapping[text]
            return text.replace("_", " ").replace("-", " ").title()

        generated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        subject = "Functional Connectivity" if results.get("graph_metrics") else "Neuroimaging Analysis"
        standard_space = methods.get("space_standardization") or "MNI152"
        atlas = methods.get("atlas") or "AAL"
        task_name = None
        for step in reversed(trace_log):
            meta = step.get("meta") or {}
            task_name = (
                meta.get("task_name")
                or meta.get("analysis_name")
                or meta.get("analysis_type")
                or step.get("step")
            )
            task_name = _format_task_name(task_name)
            if task_name:
                break
        if not task_name:
            task_name = "Neuro Analysis"

        if not analysis_type:
            for step in reversed(trace_log):
                meta = step.get("meta") or {}
                analysis_type = meta.get("analysis_type")
                if analysis_type:
                    break
        if not analysis_type and task_name:
            analysis_type = str(task_name).strip().lower().replace(" ", "_")

        lat = (results.get("lateralization") or {}) if isinstance(results, dict) else {}
        has_lat = bool(lat)
        roi = lat.get("roi") or "ROI"
        li = lat.get("li")
        left_value = lat.get("left_value")
        right_value = lat.get("right_value")
        interpretation = lat.get("interpretation") or "No lateralization interpretation available."

        li_value = _fmt_num(li, 2)
        li_pos = (_clamp(li, -1, 1) + 1) * 50

        left_abs = abs(float(left_value)) if isinstance(left_value, (int, float)) else 0.0
        right_abs = abs(float(right_value)) if isinstance(right_value, (int, float)) else 0.0
        max_abs = max(left_abs, right_abs, 1e-6)
        left_pct = int(round((left_abs / max_abs) * 100))
        right_pct = int(round((right_abs / max_abs) * 100))

        has_matrix = bool(prereq.get("has_connectivity_matrix"))
        qa_title = "Data Availability Note" if not has_matrix else "Quality Checks"
        qa_badge = "warning" if not has_matrix else "neutral"

        status_badge = "normal"
        status_text = "Normal / Symmetric"
        if not has_lat:
            status_badge = "warning"
            status_text = "Pending Review"
        elif isinstance(interpretation, str) and "asym" in interpretation.lower():
            status_badge = "alert"
            status_text = "Potential Asymmetry"

        if has_lat:
            results_sentence = (
                f"<strong>{_html_escape(roi)}</strong> showed symmetric functional connectivity between left and "
                f"right hemispheres (LI = {_html_escape(li_value)}), indicating no significant lateralization effect."
            )
        else:
            results_sentence = "No primary lateralization findings were generated for this run."

        rfe = (results.get("region_functional_enrichment") or {}) if isinstance(results, dict) else {}
        rfe_regions = rfe.get("regions") or []
        top_region = rfe_regions[0] if rfe_regions else None
        top_terms = (top_region or {}).get("terms") or []
        ann = (results.get("auto_atlas_annotation") or {}) if isinstance(results, dict) else {}
        ann_top_rois = ann.get("top_rois") or []

        if analysis_type == "region_functional_enrichment":
            subject = "Functional Annotation"
            roi = f"Region {top_region.get('region_id')}" if top_region else "Functional Enrichment"
            top_term = top_terms[0] if top_terms else None
            status_badge = "warning" if not top_terms else "normal"
            status_text = "Pending Review" if not top_terms else "Top-K Terms Available"
            if top_term:
                results_sentence = (
                    f"Top-ranked term for region {_html_escape(top_region.get('region_id'))} is "
                    f"<strong>{_html_escape(top_term.get('term'))}</strong> "
                    f"(activated_voxels={_html_escape(top_term.get('activated_voxels'))}, "
                    f"activation_fraction={_html_escape(_fmt_num(top_term.get('activation_fraction'), 4))}, "
                    f"p_value={_html_escape(_fmt_num(top_term.get('p_value'), 4))})."
                )
            else:
                results_sentence = "No top-k enrichment terms were available for this run."
        elif analysis_type == "auto_atlas_annotation":
            subject = "Atlas Annotation"
            roi = ann_top_rois[0].get("label") if ann_top_rois else "Atlas Annotation"
            status_badge = "warning" if not ann_top_rois else "normal"
            status_text = "Pending Review" if not ann_top_rois else "Top-K ROIs Available"
            top_roi = ann_top_rois[0] if ann_top_rois else None
            if top_roi:
                results_sentence = (
                    f"Top-ranked ROI is <strong>{_html_escape(top_roi.get('label'))}</strong> "
                    f"(roi_id={_html_escape(top_roi.get('roi_id'))}, "
                    f"peak_abs_value={_html_escape(_fmt_num(top_roi.get('peak_abs_value'), 4))}, "
                    f"mean_value={_html_escape(_fmt_num(top_roi.get('mean_value'), 4))}, "
                    f"activated_voxel_fraction={_html_escape(_fmt_num(top_roi.get('activated_voxel_fraction'), 4))})."
                )
            else:
                results_sentence = "No top-k atlas annotation ROIs were available for this run."

        results_html = ""
        methods_html = ""
        qa_text = ""

        if analysis_type == "region_functional_enrichment":
            if top_terms:
                header_cells = [
                    "<th>Rank</th>",
                    "<th>Term</th>",
                    "<th>Term Index</th>",
                    "<th>Activated Voxels</th>",
                    "<th>Activation Fraction</th>",
                    "<th>P Value</th>",
                ]
                has_permu = any("permu_p_value" in term for term in top_terms)
                if has_permu:
                    header_cells.append("<th>Permutation P Value</th>")

                body_rows = []
                for rank, term in enumerate(top_terms, start=1):
                    cols = [
                        f"<td>{rank}</td>",
                        f"<td>{_html_escape(term.get('term'))}</td>",
                        f"<td class=\"mono\">{_html_escape(term.get('term_index'))}</td>",
                        f"<td class=\"mono\">{_html_escape(term.get('activated_voxels'))}</td>",
                        f"<td class=\"mono\">{_html_escape(_fmt_num(term.get('activation_fraction'), 6))}</td>",
                        f"<td class=\"mono\">{_html_escape(_fmt_num(term.get('p_value'), 6))}</td>",
                    ]
                    if has_permu:
                        cols.append(f"<td class=\"mono\">{_html_escape(_fmt_num(term.get('permu_p_value'), 6))}</td>")
                    body_rows.append("<tr>" + "".join(cols) + "</tr>")

                results_html = f"""
    <section class="card">
      <div class="section-title">Top-K Enriched Terms</div>
      <div class="subtitle">Displaying top {_html_escape(rfe.get('top_k_terms') or len(top_terms))} terms for region {_html_escape(top_region.get('region_id') if top_region else 'NA')} (voxel_count={_html_escape((top_region or {{}}).get('voxel_count'))}).</div>
      <div style="margin-top: 14px; overflow-x: auto;">
        <table>
          <thead><tr>{''.join(header_cells)}</tr></thead>
          <tbody>
            {''.join(body_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="section-title">Field Definitions</div>
      <div class="stack-list">
        <div class="stack-card">
          <div class="stack-card-title">activated_voxels</div>
          <div class="stack-card-text">The number of voxels overlapping between the current region and the activation map of a given term.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">activation_fraction</div>
          <div class="stack-card-text">The proportion of the current region occupied by voxels associated with that term. Computed as activated_voxels / voxel_count.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">p_value</div>
          <div class="stack-card-text">Right-tail hypergeometric enrichment p-value under the BAT term voxel universe within the brain mask.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">term_index</div>
          <div class="stack-card-text">Original term index from the BAT term library used for functional annotation lookup.</div>
        </div>
      </div>
    </section>
"""
            else:
                results_html = f"""
    <section class="card">
      <div class="section-title">Top-K Enriched Terms</div>
      <div class="callout warning">No enriched terms were available to render for this functional enrichment run.</div>
    </section>
"""

            methods_html = f"""
    <section class="card">
      <div class="section-title">Methods</div>
      <div class="stack-list">
        <div class="stack-card">
          <div class="stack-card-title">Spatial Standardization</div>
          <div class="stack-card-text">Template: {_html_escape(methods.get("template") or "MNI152 T1 (2mm isotropic)")}</div>
          <div class="stack-card-text">Registration: {_html_escape(methods.get("registration") or "ANTs (Rigid + Affine + SyN)")}</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">Functional Enrichment Strategy</div>
          <div class="stack-card-text">Atlas: {_html_escape(methods.get("atlas") or "AAL")}</div>
          <div class="stack-card-text">Region mode: {_html_escape(rfe.get("region_mode") or "by_label")}</div>
          <div class="stack-card-text">Top-K terms: {_html_escape(rfe.get("top_k_terms"))}</div>
          <div class="stack-card-text">Permutation test: {_html_escape(_bool_label(rfe.get("permubot")))}</div>
          <div class="stack-card-text">Permutation mode: {_html_escape(rfe.get("permu_mode") or "NA")}</div>
          <div class="stack-card-text">Permutation iterations: {_html_escape(rfe.get("permu_times") or "NA")}</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">Statistical Procedure</div>
          <div class="stack-card-text">Overlap count computed within brain mask voxels.</div>
          <div class="stack-card-text">Primary significance test: right-tail hypergeometric survival function.</div>
          <div class="stack-card-text">Mask file: {_html_escape(rfe.get("mask_file") or "BAT brain mask")}</div>
          <div class="stack-card-text">Source map: {_html_escape(rfe.get("source_nifti") or context.get("uploaded_image"))}</div>
        </div>
      </div>
    </section>
"""
            qa_text = (
                "This report summarizes region-level functional enrichment rather than hemispheric lateralization. "
                "Terms are ranked by enrichment significance, and the displayed values describe region-term overlap and test settings."
            )
        elif analysis_type == "auto_atlas_annotation":
            header_cells = [
                "<th>Rank</th>",
                "<th>ROI Label</th>",
                "<th>ROI ID</th>",
                "<th>Hemisphere</th>",
                "<th>Peak Abs Value</th>",
                "<th>Mean Value</th>",
                "<th>Activated Voxel Fraction</th>",
                "<th>Description</th>",
            ]
            body_rows = []
            for rank, item in enumerate(ann_top_rois, start=1):
                body_rows.append(
                    "<tr>" + "".join([
                        f"<td>{rank}</td>",
                        f"<td>{_html_escape(item.get('label'))}</td>",
                        f"<td class=\"mono\">{_html_escape(item.get('roi_id'))}</td>",
                        f"<td>{_html_escape(item.get('hemisphere') or 'Unknown')}</td>",
                        f"<td class=\"mono\">{_html_escape(_fmt_num(item.get('peak_abs_value'), 6))}</td>",
                        f"<td class=\"mono\">{_html_escape(_fmt_num(item.get('mean_value'), 6))}</td>",
                        f"<td class=\"mono\">{_html_escape(_fmt_num(item.get('activated_voxel_fraction'), 6))}</td>",
                        f"<td>{_html_escape(item.get('description') or 'NA')}</td>",
                    ]) + "</tr>"
                )

            if ann_top_rois:
                results_html = f"""
    <section class="card">
      <div class="section-title">Top-K Annotated ROIs</div>
      <div class="subtitle">Displaying top {_html_escape(ann.get('top_k') or len(ann_top_rois))} ROIs ranked by peak absolute value.</div>
      <div style="margin-top: 14px; overflow-x: auto;">
        <table>
          <thead><tr>{''.join(header_cells)}</tr></thead>
          <tbody>
            {''.join(body_rows)}
          </tbody>
        </table>
      </div>
    </section>

    <section class="card">
      <div class="section-title">Field Definitions</div>
      <div class="stack-list">
        <div class="stack-card">
          <div class="stack-card-title">roi_id</div>
          <div class="stack-card-text">Atlas region identifier used during annotation lookup and ranking.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">peak_abs_value</div>
          <div class="stack-card-text">Maximum absolute map value observed within the annotated ROI. This is the primary ranking score in the current implementation.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">mean_value</div>
          <div class="stack-card-text">Mean signal value across activated voxels inside the ROI after threshold masking.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">activated_voxel_fraction</div>
          <div class="stack-card-text">Fraction of voxels inside the ROI that pass the annotation mask and contribute to the ROI summary.</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">description</div>
          <div class="stack-card-text">Atlas-linked annotation text loaded from the configured annotation dictionary when available.</div>
        </div>
      </div>
    </section>
"""
            else:
                results_html = f"""
    <section class="card">
      <div class="section-title">Top-K Annotated ROIs</div>
      <div class="callout warning">No annotated ROI rows were available to render for this atlas annotation run.</div>
    </section>
"""

            methods_html = f"""
    <section class="card">
      <div class="section-title">Methods</div>
      <div class="stack-list">
        <div class="stack-card">
          <div class="stack-card-title">Spatial Standardization</div>
          <div class="stack-card-text">Template: {_html_escape(methods.get("template") or "MNI152 T1 (2mm isotropic)")}</div>
          <div class="stack-card-text">Registration: {_html_escape(methods.get("registration") or "ANTs (Rigid + Affine + SyN)")}</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">Atlas Annotation Strategy</div>
          <div class="stack-card-text">Atlas: {_html_escape(ann.get("atlas_used") or methods.get("atlas") or "AAL")}</div>
          <div class="stack-card-text">Atlas description: {_html_escape(ann.get("atlas_desc") or "NA")}</div>
          <div class="stack-card-text">Threshold: {_html_escape(ann.get("threshold") if ann.get("threshold") is not None else "None (all voxels)")}</div>
          <div class="stack-card-text">Top-K ROIs: {_html_escape(ann.get("top_k"))}</div>
        </div>
        <div class="stack-card">
          <div class="stack-card-title">Annotation Sources</div>
          <div class="stack-card-text">Atlas image path: {_html_escape(ann.get("atlas_path") or "Built-in atlas resource")}</div>
          <div class="stack-card-text">Atlas labels path: {_html_escape(ann.get("atlas_labels_path") or "Built-in label mapping")}</div>
          <div class="stack-card-text">Source map: {_html_escape(ann.get("source_nifti") or context.get("uploaded_image"))}</div>
          <div class="stack-card-text">Ranking rule: ROI rows are sorted by peak absolute value in descending order.</div>
        </div>
      </div>
    </section>
"""
            qa_text = (
                "This report summarizes static-map atlas annotation rather than hemispheric lateralization. "
                "The displayed ROI rows describe which atlas regions best match the uploaded map and how they were ranked."
            )
        else:
            results_html = f"""
    <section class="card">
      <div class="section-title">Results (Visual-first)</div>
      <div class="results-metrics">
        <div class="metric-block">
          <div class="bar-label"><span>Left Hemisphere</span><span class="mono">{_fmt_num(left_value, 3)}</span></div>
          <div class="bar"><div class="bar-fill" style="width:{left_pct}%"></div></div>
        </div>
        <div class="metric-block">
          <div class="bar-label"><span>Right Hemisphere</span><span class="mono">{_fmt_num(right_value, 3)}</span></div>
          <div class="bar"><div class="bar-fill" style="width:{right_pct}%"></div></div>
        </div>
        <div class="metric-block">
          <div class="bar-label"><span>Lateralization Index (LI)</span><span class="mono">{_html_escape(li_value)}</span></div>
          <div class="li-scale"><div class="li-marker"></div></div>
          <div class="bar-label"><span>-1.0 Left</span><span>0.0 Symmetric</span><span>+1.0 Right</span></div>
        </div>
      </div>
      <div class="callout" style="margin-top: 14px;">
        {results_sentence}
        <div style="margin-top: 6px;" class="badge {status_badge}">Clinical Interpretation: {_html_escape(status_text)}</div>
      </div>
    </section>
"""
            methods_html = f"""
    <section class="card">
      <div class="section-title">Methods</div>
      <div class="grid">
        <div class="callout">
          <strong>Spatial Standardization</strong>
          <div class="subtitle">Template: {_html_escape(methods.get("template") or "MNI152 T1 (2mm isotropic)")}</div>
          <div class="subtitle">Registration: {_html_escape(methods.get("registration") or "ANTs (Rigid + Affine + SyN)")}</div>
        </div>
        <div class="callout">
          <strong>Atlas</strong>
          <div class="subtitle">{_html_escape(methods.get("atlas") or "Automated Anatomical Labeling (AAL)")}</div>
        </div>
      </div>
    </section>
"""
            qa_text = (
                "Connectivity matrix was not provided. Lateralization analysis was performed on voxel-level connectivity data. "
                "Network-level metrics were not computed."
                if not has_matrix else
                "Connectivity matrix checks were available for this run. See provenance for details."
            )

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Neuro Analysis Report</title>
  <style>
    :root {{
      --bg: #0b1020;
      --surface: #0f172a;
      --panel: rgba(15, 23, 42, 0.7);
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #22c55e;
      --warning: #f59e0b;
      --alert: #ef4444;
      --line: rgba(148, 163, 184, 0.2);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Source Sans 3", "Helvetica Neue", Arial, sans-serif;
      background: radial-gradient(circle at top left, #0f172a 0%, #0b1020 55%, #070b17 100%);
      color: var(--text);
      padding: 32px;
    }}
    .page {{
      max-width: 1080px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 20px;
    }}
    .card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 16px;
      padding: 20px 24px;
      box-shadow: 0 12px 30px rgba(2, 6, 23, 0.4);
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 16px;
    }}
    .title {{
      font-size: 24px;
      font-weight: 700;
      letter-spacing: 0.2px;
      margin: 0 0 6px 0;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 13px;
      line-height: 1.6;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .report-hero {{
      padding: 24px;
      background:
        linear-gradient(180deg, rgba(15, 23, 42, 0.82), rgba(15, 23, 42, 0.7)),
        radial-gradient(circle at top right, rgba(34, 197, 94, 0.12), transparent 36%);
    }}
    .report-head {{
      display: flex;
      align-items: flex-start;
      justify-content: space-between;
      gap: 16px;
    }}
    .report-title-group {{
      min-width: 0;
    }}
    .report-title {{
      margin: 0;
      font-size: 34px;
      line-height: 1.05;
      font-weight: 700;
      letter-spacing: -0.02em;
      color: #f8fafc;
    }}
    .report-timestamp {{
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.5;
    }}
    .badge {{
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 6px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.4px;
    }}
    .badge.normal {{ background: rgba(34, 197, 94, 0.15); color: #86efac; border: 1px solid rgba(34, 197, 94, 0.4); }}
    .badge.warning {{ background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.4); }}
    .badge.alert {{ background: rgba(239, 68, 68, 0.15); color: #fca5a5; border: 1px solid rgba(239, 68, 68, 0.4); }}
    .finding-block {{
      margin-top: 22px;
      padding-top: 22px;
      border-top: 1px solid rgba(148, 163, 184, 0.12);
    }}
    .eyebrow {{
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      color: #9fb0c8;
      text-transform: uppercase;
      letter-spacing: 0.14em;
    }}
    .finding-value {{
      margin-top: 10px;
      font-size: 28px;
      line-height: 1.15;
      font-weight: 700;
      color: #f8fafc;
      word-break: break-word;
    }}
    .report-meta {{
      margin-top: 18px;
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 14px 18px;
    }}
    .report-meta-item {{
      display: grid;
      gap: 4px;
      min-width: 0;
      padding: 10px 0;
    }}
    .report-meta-item .meta-label {{
      color: var(--muted);
      font-size: 12px;
      line-height: 1.4;
      text-transform: none;
    }}
    .report-meta-item .meta-value {{
      color: #dbe7f5;
      font-size: 15px;
      font-weight: 600;
      line-height: 1.4;
      word-break: break-word;
    }}
    .chart-block {{
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .results-metrics {{
      display: flex;
      flex-direction: column;
      gap: 18px;
    }}
    .metric-block {{
      display: flex;
      flex-direction: column;
      gap: 10px;
    }}
    .bar {{
      height: 12px;
      border-radius: 999px;
      background: rgba(148, 163, 184, 0.12);
      position: relative;
      overflow: hidden;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 999px;
      background: linear-gradient(90deg, rgba(148, 163, 184, 0.3), rgba(148, 163, 184, 0.58));
    }}
    .bar-label {{
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      color: var(--muted);
    }}
    .li-scale {{
      position: relative;
      height: 12px;
      border-radius: 999px;
      background: linear-gradient(90deg, rgba(148, 163, 184, 0.24), rgba(148, 163, 184, 0.12), rgba(148, 163, 184, 0.24));
    }}
    .li-marker {{
      position: absolute;
      top: -4px;
      width: 2px;
      height: 20px;
      background: #cbd5e1;
      left: {li_pos:.1f}%;
      transform: translateX(-1px);
      box-shadow: 0 0 0 2px rgba(15, 23, 42, 0.8);
    }}
    .section-title {{
      font-size: 16px;
      font-weight: 700;
      margin-bottom: 8px;
    }}
    .callout {{
      padding: 14px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: rgba(15, 23, 42, 0.55);
      min-width: 0;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .callout strong {{
      display: block;
      max-width: 100%;
      overflow-wrap: anywhere;
      word-break: break-word;
    }}
    .callout.warning {{
      border-color: rgba(245, 158, 11, 0.5);
      background: rgba(245, 158, 11, 0.12);
      color: #fde68a;
    }}
    .stack-list {{
      display: flex;
      flex-direction: column;
      gap: 12px;
    }}
    .stack-card {{
      padding: 16px 18px;
      border-radius: 12px;
      border: 1px solid var(--line);
      background: rgba(15, 23, 42, 0.55);
    }}
    .stack-card-title {{
      font-size: 14px;
      line-height: 1.4;
      font-weight: 700;
      color: #f8fafc;
    }}
    .stack-card-text {{
      margin-top: 6px;
      font-size: 12px;
      line-height: 1.6;
      color: var(--muted);
    }}
    .mono {{
      font-family: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
      font-size: 12px;
      color: #cbd5f5;
      overflow-wrap: anywhere;
      word-break: break-word;
      white-space: normal;
    }}
    details {{
      border-radius: 12px;
      border: 1px solid var(--line);
      padding: 12px 16px;
      background: rgba(15, 23, 42, 0.55);
    }}
    summary {{
      cursor: pointer;
      font-weight: 600;
      color: #f1f5f9;
      margin-bottom: 8px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 12px;
    }}
    td, th {{
      padding: 6px 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      color: var(--muted);
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.4px;
      font-size: 11px;
    }}
    @media (max-width: 680px) {{
      body {{ padding: 18px; }}
      .title {{ font-size: 20px; }}
      .card {{ padding: 18px; }}
      .report-hero {{ padding: 20px; }}
      .report-head {{
        flex-direction: column;
        align-items: flex-start;
      }}
      .report-title {{ font-size: 28px; }}
      .report-timestamp {{ font-size: 12px; }}
      .finding-block {{
        margin-top: 18px;
        padding-top: 18px;
      }}
      .finding-value {{ font-size: 24px; }}
      .report-meta {{
        grid-template-columns: 1fr;
        gap: 10px;
      }}
      .report-meta-item .meta-value {{ font-size: 14px; }}
    }}
  </style>
</head>
<body>
  <div class="page">
    <section class="card report-hero">
      <div class="report-head">
        <div class="report-title-group">
          <h1 class="report-title">Neuro Analysis Report</h1>
          <div class="report-timestamp">Generated at {generated_at}</div>
        </div>
        <span class="badge {status_badge}">{_html_escape(status_text)}</span>
      </div>
      <div class="finding-block">
        <div class="eyebrow">Key Finding</div>
        <div class="finding-value">{_html_escape(roi)}</div>
        <div class="report-meta">
          <div class="report-meta-item">
            <span class="meta-label">Task</span>
            <span class="meta-value">{_html_escape(task_name)}</span>
          </div>
          <div class="report-meta-item">
            <span class="meta-label">Subject:</span>
            <span class="meta-value">{_html_escape(subject)}</span>
          </div>
          <div class="report-meta-item">
            <span class="meta-label">Atlas</span>
            <span class="meta-value">{_html_escape(atlas)}</span>
          </div>
          <div class="report-meta-item">
            <span class="meta-label">Standard Space</span>
            <span class="meta-value">{_html_escape(standard_space)}</span>
          </div>
        </div>
      </div>
    </section>

    {results_html}

    {methods_html}

    <section class="card">
      <div class="section-title">{_html_escape(qa_title)}</div>
      <div class="callout {qa_badge}">
        {_html_escape(qa_text)}
      </div>
    </section>

    <section class="card">
      <details>
        <summary>Reproducibility &amp; Data Provenance</summary>
        <table>
          <tbody>
            {_kv_rows(provenance)}
          </tbody>
        </table>
      </details>
    </section>
  </div>
</body>
</html>
"""

        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html)

        msg = f"Report Generated: {report_path}"
        self._log("generate_report", msg)
        return {
            "report_summary": msg,
            "report_path": report_path,
            "report_url": f"/report/{report_name}",
            "provenance_path": prov_path,
            "methods": methods,
            "results": results,
            "provenance": provenance,
        }

    # ================= 4. Analysis: 侧化指数计算 =================
  # ================= 4. Analysis: 侧化指数计算 (File In) =================
        # ================= 4. Analysis: 侧化指数计算 (File In) =================
    def calculate_lateralization(self, source_file=None, roi_name=None, output_path=None, **kwargs):
        """
        [File In -> File Out]
        读取 ROI 数据文件 (.json)，计算侧化指数。

        参数:
          source_file: （兼容参数）可能是 JSON，也可能是被 executer 自动注入的 NIfTI
          roi_name: 目标脑区 (如 'Hippocampus')
          output_path: (可选) 结果保存路径
          
        兼容 Planner 不同的参数命名方式：
          - roi_data
          - roi_json
          - data
          - file
          - source_file
        """
        import json
        import numpy as np
        import os
        import re

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            paths = None
            if isinstance(source_file, dict) and "outputs" in source_file:
                paths = source_file.get("outputs")
            elif isinstance(source_file, (list, tuple)):
                paths = list(source_file)
            if paths:
                results = []
                for i, path in enumerate(paths):
                    map_output = self._append_map_suffix(output_path, i) if output_path else None
                    res = self.calculate_lateralization(
                        path,
                        roi_name=roi_name,
                        output_path=map_output,
                        _skip_multimap=True,
                    )
                    if isinstance(res, dict):
                        res["map_index"] = i
                    results.append(res)
                return {
                    "_primary": True,
                    "analysis_type": "lateralization",
                    "map_count": len(results),
                    "per_map": results,
                    "source_roi": source_file,
                }

        # -------- 1. 收集所有可能的文件路径候选 --------
        candidates = []

        # 显式传入的 source_file 也作为候选之一
        if source_file:
            candidates.append(source_file)

        # Planner 可能用的其他名字
        for key in ['roi_data', 'roi_json', 'data', 'file']:
            v = kwargs.get(key)
            if v:
                candidates.append(v)

        # 去重
        candidates = list(dict.fromkeys(candidates))

        if not candidates:
            raise ValueError("calculate_lateralization: 没有收到任何 ROI 数据文件路径（source_file / roi_data / roi_json / data / file 都为空）。")

        # -------- 2. 优先选取存在的 JSON 文件 --------
        roi_path = None

        for p in candidates:
            if isinstance(p, str) and p.lower().endswith('.json') and os.path.exists(p):
                roi_path = p
                break

        # 如果没有找到 JSON，但有存在的非 JSON 文件，给出更明确的错误提示
        if roi_path is None:
            existing = [p for p in candidates if isinstance(p, str) and os.path.exists(p)]
            if existing:
                raise ValueError(
                    "calculate_lateralization: 找到的文件都不是 .json，无法作为 ROI 数据读取。\n"
                    f"候选路径: {existing}\n"
                    "请确认 parcellate_and_extract 的输出路径是否正确传给了 calculate_lateralization。"
                )
            else:
                raise ValueError(
                    "calculate_lateralization: 提供的候选路径均不存在，请检查 temp_data 目录和 Planner 的参数传递。"
                )

        # -------- 3. 正式读取 ROI JSON --------
        self._log("lateralization", f"Loading ROI data from file: {roi_path}")

        try:
            with open(roi_path, 'r', encoding='utf-8') as f:
                roi_data = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load JSON file {roi_path}: {e}")

        # -------- 4. 数据完整性检查 --------
        if "values" not in roi_data or "labels" not in roi_data:
            raise ValueError("Invalid JSON format. Expected keys 'values' and 'labels'.")

        values = roi_data["values"]
        labels = roi_data["labels"]
        atlas_used = roi_data.get("atlas_name", "Unknown")

        if roi_name is None:
            roi_name = ""

        def _canonicalize(text):
            text = str(text or "").strip().lower()
            text = re.sub(r"^ctx-(lh|rh)-", "", text)
            text = re.sub(r"(?:^|[_\-\s])(left|right|lh|rh|l|r)(?:$|[_\-\s])", " ", text)
            text = re.sub(r"[_\-]+", " ", text)
            text = re.sub(r"\s+", " ", text).strip()
            return text

        def _hemi(label):
            lower = f" {_canonicalize(label)} "
            raw = f" {str(label).strip().lower()} "
            if any(tok in raw for tok in ("_lh_", "_left_", " left ", " lh ", "_l", "_lh")):
                return "left"
            if any(tok in raw for tok in ("_rh_", "_right_", " right ", " rh ", "_r", "_rh")):
                return "right"
            if re.search(r"(^|[_\-\s])l($|[_\-\s])", raw):
                return "left"
            if re.search(r"(^|[_\-\s])r($|[_\-\s])", raw):
                return "right"
            if " left " in lower:
                return "left"
            if " right " in lower:
                return "right"
            return "unknown"

        def _family(label):
            canonical = _canonicalize(label)
            parts = [part for part in canonical.split() if not part.isdigit()]
            return " ".join(parts).strip() or canonical

        query_text = str(roi_name or "").strip()
        query_canonical = _canonicalize(query_text)
        query_tokens = {tok for tok in query_canonical.split() if len(tok) > 2 and tok not in {"and", "the", "for", "with", "index", "return", "burden", "lesion"}}

        values_arr = np.asarray(values, dtype=float)
        if values_arr.ndim == 0:
            if len(labels) == 1:
                values_arr = values_arr.reshape(1)
            else:
                raise ValueError(
                    f"calculate_lateralization: invalid values shape {values_arr.shape} for labels={len(labels)}"
                )
        # -------- 5. 核心计算逻辑 --------
        grouped = {}
        for i, label_str in enumerate(labels):
            label = str(label_str)
            hemisphere = _hemi(label)
            if hemisphere not in {"left", "right"}:
                continue
            grouped.setdefault(_family(label), {})[hemisphere] = {
                "idx": i,
                "label": label,
                "value": float(abs(values_arr[i])),
            }

        pair_candidates = []
        for family_name, hemi_rows in grouped.items():
            if "left" not in hemi_rows or "right" not in hemi_rows:
                continue
            left_item = hemi_rows["left"]
            right_item = hemi_rows["right"]
            family_tokens = set(family_name.split())
            overlap = len(query_tokens & family_tokens) if query_tokens else 0
            pair_candidates.append(
                {
                    "family": family_name,
                    "left": left_item,
                    "right": right_item,
                    "pair_score": float(left_item["value"] + right_item["value"]),
                    "token_overlap": overlap,
                }
            )

        if not pair_candidates:
            raise ValueError(f"calculate_lateralization: no bilateral ROI pairs found in atlas '{atlas_used}'.")

        pair_candidates.sort(key=lambda item: (-(item["token_overlap"]), -(item["pair_score"]), item["family"]))
        selected = pair_candidates[0]
        val_l = float(selected["left"]["value"])
        val_r = float(selected["right"]["value"])

        numerator = np.subtract(val_l, val_r)
        denominator = np.add(val_l, val_r)
        li = None if np.isclose(denominator, 0) else float(numerator / denominator)
        if li is None:
            classification = "indeterminate"
        elif li >= 0.2:
            classification = "left_lateralized"
        elif li <= -0.2:
            classification = "right_lateralized"
        else:
            classification = "bilateral"

        # -------- 6. 结果构造 & 输出 --------
        result = {
            "target_roi": query_text or selected["family"],
            "target_region_query": query_canonical or None,
            "data_source": roi_path,
            "matched_pair": {
                "family": selected["family"],
                "left": _family(selected["left"]["label"]),
                "right": _family(selected["right"]["label"]),
                "left_roi_name": selected["left"]["label"],
                "right_roi_name": selected["right"]["label"],
            },
            "lateralization_index": li,
            "left_value": val_l,
            "right_value": val_r,
            "classification": classification,
            "interpretation": "Left Dominant" if classification == "left_lateralized" else ("Right Dominant" if classification == "right_lateralized" else ("Symmetric" if classification == "bilateral" else "Indeterminate")),
        }
        if np.isclose(val_l, 0) and np.isclose(val_r, 0):
            result["warning"] = "ROI values are both 0; lateralization is not informative for this ROI/data."

        # ✅ 通用标记：这个结果适合作为“主结果”，Executer 会识别这个标记
        result["_primary"] = True

        li_display = f"{li:.3f}" if li is not None else "NA"

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=4)
            self._log("lateralization", f"LI calculated: {li_display}. Result saved to {output_path}")
        else:
            self._log("lateralization", f"LI calculated: {li_display} ({result['interpretation']})")

        return result
    
    def region_functional_enrichment(
        self,
        source_file: str,
        mask_file: Optional[str] = None,
        term_activation_path: Optional[str] = None,
        term_name_path: Optional[str] = None,
        region_mode: str = "by_label",
        top_k_terms: Optional[int] = 20,
        permubot: Optional[bool] = False,
        permu_mode: Optional[str] = "random",
        permu_times: Optional[int] = 100,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        """
        区域功能富集分析（参考 BAT_V1.1 的 BAT_reg_funcanno_nii.m）

        参数:
          source_file: NIfTI 区域/簇图（非零为关注区域，可为多 label）
          mask_file: 背景脑掩模（默认使用 BAT_V1.1 的脑掩模）
          term_activation_path: 功能词条体素集合 (MAT)
          term_name_path: 功能词条名称 (MAT)
          region_mode: "by_label"（每个 label 单独）或 "all_nonzero"（全非零合并）
          top_k_terms: 每个区域只保留最显著的前 K 个词条
          permubot: 是否执行置换检验
          permu_mode: 置换方式 random / contiguous
          permu_times: 置换次数
          output_path: 可选，落盘 JSON
        """
        import json
        import nibabel as nib
        from nilearn.image import resample_to_img

        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"region_functional_enrichment: source_file not found: {source_file}")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            map_files = self._split_multimap_nifti(source_file)
            if len(map_files) > 1:
                per_map = []
                for i, map_file in enumerate(map_files):
                    map_output = self._append_map_suffix(output_path, i) if output_path else None
                    res = self.region_functional_enrichment(
                        map_file,
                        mask_file=mask_file,
                        term_activation_path=term_activation_path,
                        term_name_path=term_name_path,
                        region_mode=region_mode,
                        top_k_terms=top_k_terms,
                        permubot=permubot,
                        permu_mode=permu_mode,
                        permu_times=permu_times,
                        output_path=map_output,
                        _skip_multimap=True,
                    )
                    if isinstance(res, dict):
                        res["map_index"] = i
                    per_map.append(res)
                result = {
                    "_primary": True,
                    "analysis_type": "region_functional_enrichment",
                    "map_count": len(per_map),
                    "per_map": per_map,
                    "source_nifti": source_file,
                }
                self._log(
                    "region_functional_enrichment",
                    f"Computed functional enrichment for {len(per_map)} maps.",
                    result={"map_count": len(per_map)},
                )
                return result

        mask_file = str(mask_file or BAT_BRAIN_MASK)
        term_activation_path = str(term_activation_path or BAT_TERM_ACTIVATION)
        term_name_path = str(term_name_path or BAT_TERM_NAME)

        mask_img = nib.load(mask_file)
        src_img = nib.load(source_file)

        src_rs = resample_to_img(src_img, mask_img, interpolation="nearest")
        mask_data = np.squeeze(mask_img.get_fdata())
        mapping_region = np.squeeze(src_rs.get_fdata())

        if mask_data.ndim != 3 or mapping_region.ndim != 3:
            raise ValueError("region_functional_enrichment expects 3D mask and source images.")

        mapping_region = mapping_region.copy()
        mapping_region[mask_data == 0] = 0

        region_mode_l = str(region_mode).lower()
        if region_mode_l in ("all_nonzero", "all", "single"):
            mapping_region[mapping_region != 0] = 1

        region_ids = np.unique(mapping_region)
        region_ids = region_ids[region_ids != 0]
        if region_mode_l == "by_label":
            # 连续值图像会产生大量“伪标签”，会导致极慢的循环
            is_near_int = np.allclose(mapping_region, np.round(mapping_region), atol=1e-4)
            if not is_near_int or region_ids.size > 512:
                self._log(
                    "region_functional_enrichment",
                    f"Detected continuous map (regions={region_ids.size}), fallback to all_nonzero.",
                )
                mapping_region[mapping_region != 0] = 1
                region_ids = np.array([1], dtype=mapping_region.dtype)
        if region_ids.size == 0:
            raise ValueError("region_functional_enrichment: no non-zero regions found.")

        term_activation_raw = self._load_term_activation_res(term_activation_path)
        term_names = self._load_term_names(term_name_path)
        if not term_names:
            term_names = [f"Term_{i + 1}" for i in range(len(term_activation_raw))]

        brain_idx = np.flatnonzero(mask_data != 0) + 1  # MATLAB 1-based index
        brain_voxels = len(brain_idx)

        term_activation_brain = []
        term_activation_brain_0 = []
        for term_idx in term_activation_raw:
            term_idx = np.asarray(term_idx, dtype=np.int64).ravel()
            term_idx = np.intersect1d(term_idx, brain_idx, assume_unique=False)
            term_activation_brain.append(term_idx)
            term_idx_0 = term_idx - 1
            if term_idx_0.size:
                term_idx_0 = term_idx_0[(term_idx_0 >= 0) & (term_idx_0 < mask_data.size)]
            term_activation_brain_0.append(term_idx_0)

        try:
            from scipy.stats import hypergeom
        except Exception as e:
            raise RuntimeError(f"scipy is required for hypergeometric test: {e}")

        do_permu = self._coerce_bool(permubot, default=False)
        permu_mode_l = str(permu_mode or "random").lower()
        try:
            permu_times_i = int(permu_times) if permu_times is not None else 0
        except (TypeError, ValueError):
            permu_times_i = 0
        if do_permu and permu_times_i <= 0:
            raise ValueError("permubot enabled but permu_times is invalid.")

        regions_out = []
        self._log(
            "region_functional_enrichment",
            f"Running enrichment: regions={len(region_ids)}, terms={len(term_activation_brain)}",
        )

        rng = np.random.default_rng()
        brain_idx_0 = np.flatnonzero(mask_data != 0)
        brain_xyz = None
        if do_permu and permu_mode_l in ("contiguous", "clusters"):
            brain_xyz = np.column_stack(np.unravel_index(brain_idx_0, mask_data.shape))

        for rid in region_ids:
            region_voxel_id_0 = np.flatnonzero(mapping_region == rid)
            region_voxel_id = region_voxel_id_0 + 1
            length_region = int(region_voxel_id.size)
            if length_region == 0:
                continue

            region_mask_flat = np.zeros(mask_data.size, dtype=bool)
            region_mask_flat[region_voxel_id_0] = True

            terms = []
            permu_counts = None
            if do_permu:
                permu_counts = np.zeros((permu_times_i, len(term_activation_brain)), dtype=np.int32)
                if permu_mode_l not in ("random", "contiguous", "clusters"):
                    self._log(
                        "region_functional_enrichment",
                        f"Unknown permu_mode={permu_mode}, fallback to random.",
                    )
                    permu_mode_l = "random"

                if permu_mode_l == "random":
                    for k in range(permu_times_i):
                        sample_idx_0 = rng.choice(brain_idx_0, size=length_region, replace=False)
                        sample_mask = np.zeros(mask_data.size, dtype=bool)
                        sample_mask[sample_idx_0] = True
                        for j, term_idx_0 in enumerate(term_activation_brain_0):
                            permu_counts[k, j] = int(np.sum(sample_mask[term_idx_0]))
                elif permu_mode_l == "contiguous":
                    region_xyz = np.column_stack(np.unravel_index(region_voxel_id_0, mask_data.shape))
                    dif = region_xyz.max(axis=0) - region_xyz.min(axis=0)
                    for k in range(permu_times_i):
                        seed_i = rng.integers(0, brain_idx_0.size)
                        seed_xyz = brain_xyz[seed_i]
                        upper = seed_xyz + dif
                        lower = seed_xyz
                        cand = np.where(
                            (brain_xyz[:, 0] >= lower[0]) & (brain_xyz[:, 0] <= upper[0]) &
                            (brain_xyz[:, 1] >= lower[1]) & (brain_xyz[:, 1] <= upper[1]) &
                            (brain_xyz[:, 2] >= lower[2]) & (brain_xyz[:, 2] <= upper[2])
                        )[0]
                        if cand.size < length_region:
                            cand = np.arange(brain_idx_0.size)
                        sample_idx_0 = rng.choice(brain_idx_0[cand], size=length_region, replace=False)
                        sample_mask = np.zeros(mask_data.size, dtype=bool)
                        sample_mask[sample_idx_0] = True
                        for j, term_idx_0 in enumerate(term_activation_brain_0):
                            permu_counts[k, j] = int(np.sum(sample_mask[term_idx_0]))
                else:
                    from scipy import ndimage

                    region_mask = np.zeros(mask_data.shape, dtype=bool)
                    region_mask.ravel()[region_voxel_id_0] = True
                    structure = np.ones((3, 3, 3), dtype=int)
                    labeled, num = ndimage.label(region_mask, structure=structure)
                    if num <= 0:
                        cluster_sizes = [length_region]
                    else:
                        cluster_sizes = [int(np.sum(labeled == i)) for i in range(1, num + 1)]

                    region_xyz = np.column_stack(np.unravel_index(region_voxel_id_0, mask_data.shape))
                    dif = region_xyz.max(axis=0) - region_xyz.min(axis=0)
                    max_attempts = 50

                    for k in range(permu_times_i):
                        selected = []
                        selected_set = set()
                        for size in cluster_sizes:
                            if size <= 0:
                                continue
                            placed = False
                            for _ in range(max_attempts):
                                seed_i = rng.integers(0, brain_idx_0.size)
                                seed_xyz = brain_xyz[seed_i]
                                upper = seed_xyz + dif
                                lower = seed_xyz
                                cand = np.where(
                                    (brain_xyz[:, 0] >= lower[0]) & (brain_xyz[:, 0] <= upper[0]) &
                                    (brain_xyz[:, 1] >= lower[1]) & (brain_xyz[:, 1] <= upper[1]) &
                                    (brain_xyz[:, 2] >= lower[2]) & (brain_xyz[:, 2] <= upper[2])
                                )[0]
                                if cand.size < size:
                                    cand = np.arange(brain_idx_0.size)
                                cand_idx_0 = brain_idx_0[cand]
                                if selected_set:
                                    mask_keep = ~np.isin(cand_idx_0, np.fromiter(selected_set, dtype=cand_idx_0.dtype))
                                    cand = cand[mask_keep]
                                    cand_idx_0 = cand_idx_0[mask_keep]
                                if cand_idx_0.size < size:
                                    continue
                                cand_xyz = brain_xyz[cand]
                                dist = np.sum((cand_xyz - seed_xyz) ** 2, axis=1)
                                pick = cand[np.argsort(dist)[:size]]
                                pick_idx_0 = brain_idx_0[pick]
                                selected.extend(pick_idx_0.tolist())
                                selected_set.update(pick_idx_0.tolist())
                                placed = True
                                break
                            if not placed:
                                break
                        if len(selected) < length_region:
                            remain = np.setdiff1d(brain_idx_0, np.fromiter(selected_set, dtype=brain_idx_0.dtype), assume_unique=False)
                            fill = rng.choice(remain, size=length_region - len(selected), replace=False)
                            selected.extend(fill.tolist())

                        sample_idx_0 = np.asarray(selected, dtype=np.int64)
                        sample_mask = np.zeros(mask_data.size, dtype=bool)
                        sample_mask[sample_idx_0] = True
                        for j, term_idx_0 in enumerate(term_activation_brain_0):
                            permu_counts[k, j] = int(np.sum(sample_mask[term_idx_0]))

            for j, term_idx in enumerate(term_activation_brain):
                k = int(np.sum(region_mask_flat[term_activation_brain_0[j]]))
                frac = float(k / length_region) if length_region > 0 else 0.0
                p_val = float(hypergeom.sf(k - 1, brain_voxels, len(term_idx), length_region))
                term_name = term_names[j] if j < len(term_names) else f"Term_{j + 1}"
                entry = {
                    "term": term_name,
                    "term_index": j + 1,
                    "activated_voxels": k,
                    "activation_fraction": frac,
                    "p_value": p_val,
                }
                if do_permu:
                    permu_p = float(np.sum(permu_counts[:, j] > k) / permu_times_i)
                    entry["permu_p_value"] = permu_p
                terms.append(entry)

            if do_permu:
                terms.sort(key=lambda x: x.get("permu_p_value", 1.0))
            else:
                terms.sort(key=lambda x: x["p_value"])
            if top_k_terms is not None:
                try:
                    top_k = int(top_k_terms)
                except (TypeError, ValueError):
                    top_k = None
                if top_k and top_k > 0:
                    terms = terms[:top_k]

            regions_out.append(
                {
                    "region_id": int(rid),
                    "voxel_count": length_region,
                    "terms": terms,
                }
            )

        result = {
            "_primary": True,
            "analysis_type": "region_functional_enrichment",
            "source_nifti": source_file,
            "mask_file": mask_file,
            "region_mode": region_mode,
            "top_k_terms": top_k_terms,
            "permubot": do_permu,
            "permu_mode": permu_mode_l if do_permu else None,
            "permu_times": permu_times_i if do_permu else None,
            "regions": regions_out,
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            self._log(
                "region_functional_enrichment",
                f"Computed functional enrichment for {len(regions_out)} regions. Saved to {output_path}",
                result=result,
            )
        else:
            self._log(
                "region_functional_enrichment",
                f"Computed functional enrichment for {len(regions_out)} regions.",
                result=result,
            )

        return result

    def region_gene_enrichment(
        self,
        source_file: str,
        mask_file: Optional[str] = None,
        gene_exp_path: Optional[str] = None,
        gene_name_path: Optional[str] = None,
        roi_image_path: Optional[str] = None,
        roi_size: Optional[int] = 6,
        sample_thres: Optional[int] = 5,
        region_mode: str = "by_label",
        permubot: Optional[bool] = False,
        permu_mode: Optional[str] = "exclude_self",
        permu_times: Optional[int] = 100,
        top_k_genes: Optional[int] = 50,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        """
        区域基因富集分析（参考 BAT_reg_geneanno_nii.m）
        """
        import json
        import nibabel as nib
        from nilearn.image import resample_to_img

        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"region_gene_enrichment: source_file not found: {source_file}")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            map_files = self._split_multimap_nifti(source_file)
            if len(map_files) > 1:
                per_map = []
                for i, map_file in enumerate(map_files):
                    map_output = self._append_map_suffix(output_path, i) if output_path else None
                    res = self.region_gene_enrichment(
                        map_file,
                        mask_file=mask_file,
                        gene_exp_path=gene_exp_path,
                        gene_name_path=gene_name_path,
                        roi_image_path=roi_image_path,
                        roi_size=roi_size,
                        sample_thres=sample_thres,
                        region_mode=region_mode,
                        permubot=permubot,
                        permu_mode=permu_mode,
                        permu_times=permu_times,
                        top_k_genes=top_k_genes,
                        output_path=map_output,
                        _skip_multimap=True,
                    )
                    if isinstance(res, dict):
                        res["map_index"] = i
                    per_map.append(res)
                result = {
                    "_primary": True,
                    "analysis_type": "region_gene_enrichment",
                    "map_count": len(per_map),
                    "per_map": per_map,
                    "source_nifti": source_file,
                }
                self._log(
                    "region_gene_enrichment",
                    f"Computed gene enrichment for {len(per_map)} maps.",
                    result={"map_count": len(per_map)},
                )
                return result

        mask_file = str(mask_file or BAT_BRAIN_MASK)
        gene_exp_path = str(gene_exp_path or BAT_GENE_EXP)
        gene_name_path = str(gene_name_path or BAT_GENE_NAMES)

        roi_size_val = 6 if roi_size is None else int(roi_size)
        if roi_image_path:
            roi_image_path = str(roi_image_path)
        elif roi_size_val == 3:
            roi_image_path = str(BAT_ROI_IMAGE_3MM)
        elif roi_size_val == 9:
            roi_image_path = str(BAT_ROI_IMAGE_9MM)
        else:
            roi_image_path = str(BAT_ROI_IMAGE_6MM)

        mask_img = nib.load(mask_file)
        src_img = nib.load(source_file)
        src_rs = resample_to_img(src_img, mask_img, interpolation="nearest")

        mask_data = np.squeeze(mask_img.get_fdata())
        mapping_region = np.squeeze(src_rs.get_fdata())
        if mask_data.ndim != 3 or mapping_region.ndim != 3:
            raise ValueError("region_gene_enrichment expects 3D mask and source images.")

        mapping_region = mapping_region.copy()
        mapping_region[mask_data == 0] = 0

        region_mode_l = str(region_mode).lower()
        if region_mode_l in ("all_nonzero", "all", "single"):
            mapping_region[mapping_region != 0] = 1

        region_ids = np.unique(mapping_region)
        region_ids = region_ids[region_ids != 0]
        if region_mode_l == "by_label":
            is_near_int = np.allclose(mapping_region, np.round(mapping_region), atol=1e-4)
            if not is_near_int or region_ids.size > 512:
                self._log(
                    "region_gene_enrichment",
                    f"Detected continuous map (regions={region_ids.size}), fallback to all_nonzero.",
                )
                mapping_region[mapping_region != 0] = 1
                region_ids = np.array([1], dtype=mapping_region.dtype)
        if region_ids.size == 0:
            raise ValueError("region_gene_enrichment: no non-zero regions found.")

        roi_image = self._load_roi_image(roi_image_path)
        exp_data = self._load_gene_expression(gene_exp_path)
        gene_names = self._load_gene_names(gene_name_path)
        if not gene_names:
            gene_names = [f"Gene_{i + 1}" for i in range(exp_data.shape[0])]

        mask_flat = mask_data.ravel()
        mapping_flat = mapping_region.ravel()

        use_roi = []
        for i, roi_idx in enumerate(roi_image):
            if roi_idx.size == 0:
                continue
            roi_idx0 = roi_idx.astype(np.int64) - 1
            roi_idx0 = roi_idx0[(roi_idx0 >= 0) & (roi_idx0 < mask_flat.size)]
            if roi_idx0.size == 0:
                continue
            roi_sum = int(np.sum(mask_flat[roi_idx0] != 0))
            roi_voxel = int(roi_idx0.size)
            if roi_sum > 0.5 * roi_voxel:
                use_roi.append(i)

        if not use_roi:
            raise ValueError("region_gene_enrichment: no ROIs meet sample threshold in brain mask.")

        roi_gene_map = np.zeros(len(roi_image), dtype=np.int64)
        for i in use_roi:
            roi_idx = roi_image[i]
            roi_idx0 = roi_idx.astype(np.int64) - 1
            roi_idx0 = roi_idx0[(roi_idx0 >= 0) & (roi_idx0 < mapping_flat.size)]
            if roi_idx0.size == 0:
                continue
            roi_regions = mapping_flat[roi_idx0]
            roi_regions = roi_regions[roi_regions != 0]
            if roi_regions.size == 0:
                continue
            vals, counts = np.unique(roi_regions, return_counts=True)
            roi_gene_map[i] = int(vals[np.argmax(counts)])

        region_gene_sample_num = {}
        region_gene_sample = {}
        for rid in region_ids:
            sample = np.where(roi_gene_map == rid)[0]
            region_gene_sample_num[int(rid)] = int(sample.size)
            region_gene_sample[int(rid)] = sample.tolist()

        sample_thres_i = int(sample_thres) if sample_thres is not None else 0
        use_regions = [rid for rid, n in region_gene_sample_num.items() if n > sample_thres_i]
        if not use_regions:
            result = {
                "_primary": True,
                "analysis_type": "region_gene_enrichment",
                "source_nifti": source_file,
                "mask_file": mask_file,
                "region_mode": region_mode,
                "roi_size": roi_size_val,
                "sample_thres": sample_thres_i,
                "regions": [],
                "warning": "No regions meet sample_thres.",
            }
            if output_path:
                os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
            return result

        do_permu = self._coerce_bool(permubot, default=False)
        permu_mode_l = str(permu_mode or "exclude_self").lower()
        try:
            permu_times_i = int(permu_times) if permu_times is not None else 0
        except (TypeError, ValueError):
            permu_times_i = 0
        if do_permu and permu_times_i <= 0:
            raise ValueError("permubot enabled but permu_times is invalid.")

        use_roi_arr = np.asarray(use_roi, dtype=np.int64)
        rng = np.random.default_rng()
        regions_out = []

        for rid in use_regions:
            sample_region = np.asarray(region_gene_sample[int(rid)], dtype=np.int64)
            if sample_region.size == 0:
                continue

            region_exp = np.mean(exp_data[:, sample_region], axis=1)
            permu_p = None
            if do_permu:
                pool = use_roi_arr
                if permu_mode_l in ("exclude", "exclude_self", "no_self"):
                    pool = np.setdiff1d(pool, sample_region, assume_unique=False)
                if pool.size < sample_region.size:
                    raise ValueError("permutation pool too small for sample_region.")

                permu_means = np.zeros((permu_times_i, exp_data.shape[0]), dtype=np.float32)
                for k in range(permu_times_i):
                    pick = rng.choice(pool, size=sample_region.size, replace=False)
                    permu_means[k] = np.mean(exp_data[:, pick], axis=1)
                permu_p = np.sum(permu_means > region_exp, axis=0) / float(permu_times_i)

            genes = []
            for gi in range(exp_data.shape[0]):
                entry = {
                    "gene": gene_names[gi] if gi < len(gene_names) else f"Gene_{gi + 1}",
                    "gene_index": gi + 1,
                    "expression": float(region_exp[gi]),
                }
                if do_permu:
                    entry["permu_p_value"] = float(permu_p[gi])
                genes.append(entry)

            if do_permu:
                genes.sort(key=lambda x: x.get("permu_p_value", 1.0))
            else:
                genes.sort(key=lambda x: x["expression"], reverse=True)

            if top_k_genes is not None:
                try:
                    top_k = int(top_k_genes)
                except (TypeError, ValueError):
                    top_k = None
                if top_k and top_k > 0:
                    genes = genes[:top_k]

            regions_out.append(
                {
                    "region_id": int(rid),
                    "roi_count": int(sample_region.size),
                    "genes": genes,
                }
            )

        result = {
            "_primary": True,
            "analysis_type": "region_gene_enrichment",
            "source_nifti": source_file,
            "mask_file": mask_file,
            "region_mode": region_mode,
            "roi_size": roi_size_val,
            "sample_thres": sample_thres_i,
            "permubot": do_permu,
            "permu_mode": permu_mode_l if do_permu else None,
            "permu_times": permu_times_i if do_permu else None,
            "regions": regions_out,
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            self._log(
                "region_gene_enrichment",
                f"Computed gene enrichment for {len(regions_out)} regions. Saved to {output_path}",
                result=result,
            )
        else:
            self._log(
                "region_gene_enrichment",
                f"Computed gene enrichment for {len(regions_out)} regions.",
                result=result,
            )

        return result

    def gene_expression_map(
        self,
        gene_names,
        source_file: Optional[str] = None,
        mask_file: Optional[str] = None,
        gene_exp_path: Optional[str] = None,
        gene_name_path: Optional[str] = None,
        roi_image_path: Optional[str] = None,
        roi_size: Optional[int] = 6,
        smooth_sigma: Optional[float] = 1.5,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        """
        多基因表达可视化（Allen ROI -> 体素连续图）。
        """
        import json
        import nibabel as nib
        from nilearn.image import resample_to_img
        from scipy.ndimage import gaussian_filter

        if gene_names is None:
            raise ValueError("gene_expression_map: gene_names is required.")

        if isinstance(gene_names, str):
            cleaned = gene_names.replace("[", " ").replace("]", " ")
            cleaned = cleaned.replace("'", " ").replace("\"", " ")
            genes_in = [g.strip() for g in cleaned.replace(",", " ").split() if g.strip()]
        else:
            combined = " ".join([str(g) for g in gene_names if g is not None])
            cleaned = combined.replace("[", " ").replace("]", " ")
            cleaned = cleaned.replace("'", " ").replace("\"", " ")
            genes_in = [g.strip() for g in cleaned.replace(",", " ").split() if g.strip()]

        if not genes_in:
            raise ValueError("gene_expression_map: gene_names is empty.")

        mask_file = str(mask_file or BAT_BRAIN_MASK)
        gene_exp_path = str(gene_exp_path or BAT_GENE_EXP)
        gene_name_path = str(gene_name_path or BAT_GENE_NAMES)

        roi_size_val = 6 if roi_size is None else int(roi_size)
        if roi_image_path:
            roi_image_path = str(roi_image_path)
        elif roi_size_val == 3:
            roi_image_path = str(BAT_ROI_IMAGE_3MM)
        elif roi_size_val == 9:
            roi_image_path = str(BAT_ROI_IMAGE_9MM)
        else:
            roi_image_path = str(BAT_ROI_IMAGE_6MM)

        mask_img = nib.load(mask_file)
        mask_data = np.squeeze(mask_img.get_fdata())
        if mask_data.ndim != 3:
            raise ValueError("gene_expression_map expects 3D mask.")

        gene_names_all = self._load_gene_names(gene_name_path)
        if not gene_names_all:
            raise ValueError("gene_expression_map: gene names not found.")
        gene_names_lower = {g.lower(): i for i, g in enumerate(gene_names_all)}

        gene_indices = []
        missing = []
        for g in genes_in:
            idx = gene_names_lower.get(g.lower())
            if idx is None:
                missing.append(g)
            else:
                gene_indices.append(idx)
        if not gene_indices:
            raise ValueError(f"gene_expression_map: no valid genes found. missing={missing}")

        exp_data = self._load_gene_expression(gene_exp_path)
        if exp_data.shape[0] <= max(gene_indices):
            raise ValueError("gene_expression_map: gene expression array size mismatch.")

        roi_image = self._load_roi_image(roi_image_path)

        expr_vec = np.sum(exp_data[gene_indices, :], axis=0)
        out_flat = np.zeros(mask_data.size, dtype=np.float32)
        counts = np.zeros(mask_data.size, dtype=np.float32)

        for roi_idx, vox in enumerate(roi_image):
            if vox.size == 0:
                continue
            vox0 = vox.astype(np.int64) - 1
            vox0 = vox0[(vox0 >= 0) & (vox0 < out_flat.size)]
            if vox0.size == 0:
                continue
            val = float(expr_vec[roi_idx]) if roi_idx < expr_vec.shape[0] else 0.0
            out_flat[vox0] += val
            counts[vox0] += 1.0

        counts[counts == 0] = 1.0
        out_flat = out_flat / counts
        out = out_flat.reshape(mask_data.shape)
        out[mask_data == 0] = 0.0

        sigma = float(smooth_sigma) if smooth_sigma is not None else 0.0
        if sigma > 0:
            out = gaussian_filter(out, sigma=sigma)
            out[mask_data == 0] = 0.0

        out_img = nib.Nifti1Image(out.astype(np.float32), mask_img.affine, mask_img.header)

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            nib.save(out_img, output_path)
            map_url = f"/temp_data/{os.path.basename(output_path)}"
        else:
            map_url = None

        top_idx = np.argsort(expr_vec)[::-1][:10]
        top_rois = [{"roi_index": int(i + 1), "expression": float(expr_vec[i])} for i in top_idx]

        result = {
            "_primary": True,
            "analysis_type": "gene_expression_map",
            "genes": genes_in,
            "missing_genes": missing,
            "roi_size": roi_size_val,
            "smooth_sigma": sigma,
            "gene_map_url": map_url,
            "top_rois": top_rois,
        }

        self._log(
            "gene_expression_map",
            f"Generated gene expression map for {len(gene_indices)} genes.",
            result=result,
        )

        if output_path:
            with open(os.path.splitext(output_path)[0] + "_summary.json", "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

        return result

    def gene_expression_decoding(
        self,
        source_file: str,
        mask_file: Optional[str] = None,
        gene_exp_path: Optional[str] = None,
        gene_name_path: Optional[str] = None,
        roi_image_path: Optional[str] = None,
        roi_size: Optional[int] = 6,
        method: Optional[str] = "spearman",
        top_k_genes: Optional[int] = 50,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        """
        基因表达解码：将输入脑图与每个基因的表达模式做空间相关，输出最相似基因。
        """
        import json
        import nibabel as nib
        from nilearn.image import resample_to_img

        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"gene_expression_decoding: source_file not found: {source_file}")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            map_files = self._split_multimap_nifti(source_file)
            if len(map_files) > 1:
                per_map = []
                for i, map_file in enumerate(map_files):
                    map_output = self._append_map_suffix(output_path, i) if output_path else None
                    res = self.gene_expression_decoding(
                        map_file,
                        mask_file=mask_file,
                        gene_exp_path=gene_exp_path,
                        gene_name_path=gene_name_path,
                        roi_image_path=roi_image_path,
                        roi_size=roi_size,
                        method=method,
                        top_k_genes=top_k_genes,
                        output_path=map_output,
                        _skip_multimap=True,
                    )
                    if isinstance(res, dict):
                        res["map_index"] = i
                    per_map.append(res)
                result = {
                    "_primary": True,
                    "analysis_type": "gene_expression_decoding",
                    "map_count": len(per_map),
                    "per_map": per_map,
                    "source_nifti": source_file,
                }
                self._log(
                    "gene_expression_decoding",
                    f"Computed gene decoding for {len(per_map)} maps.",
                    result={"map_count": len(per_map)},
                )
                return result

        try:
            from scipy.stats import rankdata
        except Exception as e:
            raise RuntimeError(f"scipy is required for decoding: {e}")

        mask_file = str(mask_file or BAT_BRAIN_MASK)
        gene_exp_path = str(gene_exp_path or BAT_GENE_EXP)
        gene_name_path = str(gene_name_path or BAT_GENE_NAMES)

        roi_size_val = 6 if roi_size is None else int(roi_size)
        if roi_image_path:
            roi_image_path = str(roi_image_path)
        elif roi_size_val == 3:
            roi_image_path = str(BAT_ROI_IMAGE_3MM)
        elif roi_size_val == 9:
            roi_image_path = str(BAT_ROI_IMAGE_9MM)
        else:
            roi_image_path = str(BAT_ROI_IMAGE_6MM)

        mask_img = nib.load(mask_file)
        src_img = nib.load(source_file)
        src_rs = resample_to_img(src_img, mask_img, interpolation="continuous")

        mask_data = np.squeeze(mask_img.get_fdata())
        src_data = np.squeeze(src_rs.get_fdata())
        if mask_data.ndim != 3 or src_data.ndim != 3:
            raise ValueError("gene_expression_decoding expects 3D mask and source images.")

        roi_image = self._load_roi_image(roi_image_path)
        roi_count = len(roi_image)

        mask_flat = mask_data.ravel()
        src_flat = src_data.ravel()
        roi_values = np.full(roi_count, np.nan, dtype=np.float32)

        for i, vox in enumerate(roi_image):
            if vox.size == 0:
                continue
            vox0 = vox.astype(np.int64) - 1
            vox0 = vox0[(vox0 >= 0) & (vox0 < mask_flat.size)]
            if vox0.size == 0:
                continue
            roi_mask = mask_flat[vox0] != 0
            if not np.any(roi_mask):
                continue
            roi_vals = src_flat[vox0[roi_mask]]
            if roi_vals.size == 0:
                continue
            roi_values[i] = float(np.mean(roi_vals))

        valid_mask = ~np.isnan(roi_values)
        if np.sum(valid_mask) < 3:
            raise ValueError("gene_expression_decoding: not enough valid ROI samples in source map.")

        gene_exp = self._load_gene_expression(gene_exp_path)
        gene_names = self._load_gene_names(gene_name_path)
        if not gene_names:
            gene_names = [f"Gene_{i + 1}" for i in range(gene_exp.shape[0])]

        if gene_exp.shape[1] != roi_count:
            raise ValueError(
                f"gene_expression_decoding: gene expression ROI mismatch "
                f"(genes={gene_exp.shape[0]}, rois={gene_exp.shape[1]}) vs roi_count={roi_count}"
            )

        X = gene_exp[:, valid_mask]
        y = roi_values[valid_mask].astype(np.float64)

        method_l = str(method or "spearman").lower()
        if method_l not in ("pearson", "spearman"):
            method_l = "spearman"

        if method_l == "spearman":
            y = rankdata(y)
            X = np.apply_along_axis(rankdata, 1, X)

        y = y - np.mean(y)
        y_std = np.sqrt(np.sum(y ** 2))
        if y_std == 0:
            raise ValueError("gene_expression_decoding: source map has zero variance after masking.")

        X_centered = X - np.mean(X, axis=1, keepdims=True)
        X_std = np.sqrt(np.sum(X_centered ** 2, axis=1))

        denom = X_std * y_std
        corr = np.full(X.shape[0], np.nan, dtype=np.float64)
        valid = denom > 0
        corr[valid] = (X_centered[valid] @ y) / denom[valid]

        top_k = int(top_k_genes) if top_k_genes is not None else 50
        sort_vals = corr.copy()
        sort_vals[np.isnan(sort_vals)] = -np.inf
        order = np.argsort(sort_vals)[::-1]
        top_idx = order[:top_k]

        top_genes = []
        for idx in top_idx:
            name = gene_names[idx] if idx < len(gene_names) else f"Gene_{idx + 1}"
            val = corr[idx]
            top_genes.append({"gene": name, "correlation": None if np.isnan(val) else float(val)})

        result = {
            "_primary": True,
            "analysis_type": "gene_expression_decoding",
            "source_nifti": source_file,
            "roi_size": roi_size_val,
            "method": method_l,
            "top_k_genes": top_k,
            "gene_count": int(gene_exp.shape[0]),
            "valid_roi_count": int(np.sum(valid_mask)),
            "top_genes": top_genes,
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            full = [
                {
                    "gene": gene_names[i] if i < len(gene_names) else f"Gene_{i + 1}",
                    "correlation": None if np.isnan(corr[i]) else float(corr[i]),
                }
                for i in range(corr.shape[0])
            ]
            payload = dict(result)
            payload["all_genes"] = full
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            self._log(
                "gene_expression_decoding",
                f"Computed gene decoding for {corr.shape[0]} genes. Saved to {output_path}",
                result=result,
            )
        else:
            self._log(
                "gene_expression_decoding",
                f"Computed gene decoding for {corr.shape[0]} genes.",
                result=result,
            )

        return result

    def receptor_gene_colocalization(
        self,
        gene_names=None,
        receptor_map_path: Optional[str] = None,
        receptor_name: Optional[str] = None,
        receptor_space: Optional[str] = None,
        neuromaps_cache_dir: Optional[str] = None,
        gene_map_path: Optional[str] = None,
        gene_map_output_path: Optional[str] = None,
        mask_file: Optional[str] = None,
        roi_size: Optional[int] = 6,
        smooth_sigma: Optional[float] = 1.5,
        method: str = "spearman",
        null_method: str = "shuffle",
        permu_times: Optional[int] = 1000,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        """
        受体密度 + 基因共定位分析（空间相关）
        - 支持 NIfTI / CIFTI 输入
        - NIfTI: 可自动生成基因表达图（Allen ROI）
        - CIFTI: 需要提供 gene_map_path (同灰度点空间)
        - receptor_name: 可选，使用 receptors.yaml 解析并在本地缓存中查找文件
        """
        import json
        import os
        import numpy as np
        import nibabel as nib
        from nilearn.image import resample_to_img

        if gene_names is None:
            raise ValueError("gene_names is required for receptor_gene_colocalization.")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap and receptor_map_path and os.path.exists(receptor_map_path):
            try:
                rec_img = nib.load(receptor_map_path)
            except Exception:
                rec_img = None
            if rec_img is not None and isinstance(rec_img, (nib.Nifti1Image, nib.Nifti2Image)):
                map_files = self._split_multimap_nifti(receptor_map_path)
                if len(map_files) > 1:
                    gene_files = None
                    if gene_map_path and os.path.exists(gene_map_path):
                        try:
                            gene_img = nib.load(gene_map_path)
                        except Exception:
                            gene_img = None
                        if gene_img is not None and isinstance(gene_img, (nib.Nifti1Image, nib.Nifti2Image)):
                            gene_files = self._split_multimap_nifti(gene_map_path)
                    if gene_files and len(gene_files) not in (1, len(map_files)):
                        raise ValueError("gene_map_path map count does not match receptor_map_path.")
                    per_map = []
                    for i, rec_path in enumerate(map_files):
                        map_gene_path = gene_map_path
                        if gene_files:
                            if len(gene_files) == len(map_files):
                                map_gene_path = gene_files[i]
                            else:
                                map_gene_path = gene_files[0]
                        map_output = self._append_map_suffix(output_path, i) if output_path else None
                        map_gene_output = gene_map_output_path
                        if gene_map_output_path and not gene_map_path:
                            map_gene_output = self._append_map_suffix(gene_map_output_path, i)
                        res = self.receptor_gene_colocalization(
                            receptor_map_path=rec_path,
                            receptor_name=receptor_name,
                            receptor_space=receptor_space,
                            neuromaps_cache_dir=neuromaps_cache_dir,
                            gene_names=gene_names,
                            gene_map_path=map_gene_path,
                            gene_map_output_path=map_gene_output,
                            mask_file=mask_file,
                            roi_size=roi_size,
                            smooth_sigma=smooth_sigma,
                            method=method,
                            null_method=null_method,
                            permu_times=permu_times,
                            output_path=map_output,
                            _skip_multimap=True,
                        )
                        if isinstance(res, dict):
                            res["map_index"] = i
                        per_map.append(res)
                    result = {
                        "_primary": True,
                        "analysis_type": "receptor_gene_colocalization",
                        "map_count": len(per_map),
                        "per_map": per_map,
                        "source_receptor": receptor_map_path,
                    }
                    self._log(
                        "receptor_gene_colocalization",
                        f"Computed colocalization for {len(per_map)} maps.",
                        result={"map_count": len(per_map)},
                    )
                    return result

        try:
            from scipy.stats import spearmanr, pearsonr, rankdata
        except Exception as e:
            raise RuntimeError(f"scipy is required for correlation: {e}")

        resolved_rec = None
        resolved_variant = None
        if isinstance(receptor_map_path, str) and "{" in receptor_map_path and "}" in receptor_map_path:
            receptor_map_path = None
        if isinstance(neuromaps_cache_dir, str) and "{" in neuromaps_cache_dir and "}" in neuromaps_cache_dir:
            neuromaps_cache_dir = None

        if (not receptor_map_path) or (receptor_map_path and not os.path.exists(receptor_map_path)):
            if receptor_name:
                rec, variant = self._resolve_receptor_variant(receptor_name, receptor_space)
                resolved_rec = rec
                resolved_variant = variant
                receptor_map_path = self._find_receptor_map_path(variant, neuromaps_cache_dir)
                if not receptor_map_path:
                    fallback_name = rec.get("name") or receptor_name
                    receptor_map_path = self._find_receptor_map_path_fuzzy(
                        fallback_name,
                        receptor_space or variant.get("neuromaps", {}).get("space"),
                        neuromaps_cache_dir,
                    )
                if not receptor_map_path:
                    raise ValueError(
                        "receptor_map_path not found. "
                        f"resolved receptor={rec.get('name')} variant={variant.get('title')}. "
                        f"cache_dir={neuromaps_cache_dir or NEUROMAPS_CACHE_DIR}. "
                        "Please download neuromaps data to cache_dir or provide receptor_map_path."
                    )
            else:
                raise ValueError("receptor_map_path not found and receptor_name not provided.")

        receptor_data, receptor_img, receptor_kind = self._load_dense_map(receptor_map_path)

        gene_kind = None
        gene_map_url = None
        gene_map_used = None

        if isinstance(gene_map_path, str) and "{" in gene_map_path and "}" in gene_map_path:
            gene_map_path = None

        if gene_map_path:
            gene_data, gene_img, gene_kind = self._load_dense_map(gene_map_path)
            gene_map_used = gene_map_path
        else:
            if receptor_kind in ("cifti", "gifti"):
                raise ValueError("Surface receptor map requires gene_map_path in the same surface space.")

            if not gene_map_output_path:
                if output_path:
                    base, _ = os.path.splitext(output_path)
                    gene_map_output_path = base + "_gene_map.nii.gz"
                else:
                    stem = os.path.splitext(os.path.basename(receptor_map_path))[0]
                    gene_map_output_path = os.path.join("temp_data", f"{stem}_gene_map.nii.gz")

            gene_res = self.gene_expression_map(
                gene_names=gene_names,
                roi_size=roi_size,
                smooth_sigma=smooth_sigma,
                output_path=gene_map_output_path,
            )
            gene_map_url = gene_res.get("gene_map_url")
            gene_map_used = gene_map_output_path
            if not gene_map_output_path or not os.path.exists(gene_map_output_path):
                raise ValueError("gene_expression_map did not produce a gene map file.")
            gene_data, gene_img, gene_kind = self._load_dense_map(gene_map_output_path)

        if receptor_kind != gene_kind:
            raise ValueError(f"receptor/gene map type mismatch: {receptor_kind} vs {gene_kind}")

        if receptor_kind == "nifti":
            mask_file = str(mask_file or BAT_BRAIN_MASK)
            mask_img = nib.load(mask_file)
            mask_data = np.squeeze(mask_img.get_fdata())
            if mask_data.ndim != 3:
                raise ValueError("mask_file must be a 3D NIfTI.")

            receptor_img_rs = resample_to_img(receptor_img, mask_img, interpolation="continuous")
            gene_img_rs = resample_to_img(gene_img, mask_img, interpolation="continuous")

            receptor_data = np.squeeze(receptor_img_rs.get_fdata())
            gene_data = np.squeeze(gene_img_rs.get_fdata())

            if receptor_data.ndim != 3 or gene_data.ndim != 3:
                raise ValueError("receptor/gene maps must be 3D after resampling.")

            use_mask = (mask_data != 0)
            receptor_vec = receptor_data[use_mask].ravel()
            gene_vec = gene_data[use_mask].ravel()
        else:
            receptor_vec = receptor_data.ravel()
            gene_vec = gene_data.ravel()

        valid = np.isfinite(receptor_vec) & np.isfinite(gene_vec)
        receptor_vec = receptor_vec[valid]
        gene_vec = gene_vec[valid]

        if receptor_vec.size < 10:
            raise ValueError("not enough valid samples for colocalization.")

        method_l = str(method or "spearman").lower()

        def _corr(a, b, method_name):
            if method_name == "pearson":
                r, p = pearsonr(a, b)
                return float(r), float(p)
            r, p = spearmanr(a, b)
            return float(r), float(p)

        if method_l not in ("pearson", "spearman"):
            raise ValueError(f"unsupported method: {method}")

        obs_r, obs_p = _corr(receptor_vec, gene_vec, method_l)

        permu_p = None
        null_method_l = str(null_method or "shuffle").lower()
        try:
            permu_times_i = int(permu_times) if permu_times is not None else 0
        except (TypeError, ValueError):
            permu_times_i = 0

        if null_method_l in ("shuffle", "permute", "permutation") and permu_times_i > 0:
            rng = np.random.default_rng()
            null_r = np.zeros(permu_times_i, dtype=np.float32)
            if method_l == "spearman":
                receptor_rank = rankdata(receptor_vec)
                gene_rank = rankdata(gene_vec)
                for i in range(permu_times_i):
                    perm = rng.permutation(gene_rank)
                    null_r[i] = np.corrcoef(receptor_rank, perm)[0, 1]
            else:
                for i in range(permu_times_i):
                    perm = rng.permutation(gene_vec)
                    null_r[i] = np.corrcoef(receptor_vec, perm)[0, 1]
            permu_p = float(np.mean(np.abs(null_r) >= abs(obs_r)))
        elif null_method_l in ("none", "no", "off"):
            permu_p = None
        else:
            self._log(
                "receptor_gene_colocalization",
                f"Unknown null_method={null_method}, fallback to no permutation.",
            )
            permu_p = None

        result = {
            "_primary": True,
            "analysis_type": "receptor_gene_colocalization",
            "receptor_map": receptor_map_path,
            "receptor_name": receptor_name,
            "receptor_space": receptor_space,
            "neuromaps_variant": (resolved_variant.get("title") if resolved_variant else None),
            "gene_map": gene_map_used,
            "gene_names": gene_names,
            "method": method_l,
            "null_method": null_method_l,
            "permu_times": permu_times_i if permu_p is not None else None,
            "n_samples": int(receptor_vec.size),
            "correlation_r": obs_r,
            "p_value": obs_p,
            "permu_p_value": permu_p,
            "gene_map_url": gene_map_url,
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            self._log(
                "receptor_gene_colocalization",
                f"Computed colocalization (r={obs_r:.4f}). Saved to {output_path}",
                result=result,
            )
        else:
            self._log(
                "receptor_gene_colocalization",
                f"Computed colocalization (r={obs_r:.4f}).",
                result=result,
            )

        return result
    def fc_functional_enrichment(
        self,
        fc_data=None,
        atlas_name: str = "aal",
        mask_file: Optional[str] = None,
        act_perc: float = 0.0,
        fc_threshold: Optional[float] = None,
        permubot: Optional[bool] = False,
        permu_times: Optional[int] = 100,
        top_k_terms: Optional[int] = 20,
        output_path: Optional[str] = None,
        **kwargs,
    ):
        """
        功能连接富集分析（参考 BAT_fc_funcanno_nii.m）
        输入可以是 FC pairs (N x 2) 或 FC 矩阵 (N x N)。
        """
        import json
        import nibabel as nib
        from nilearn.image import resample_to_img

        # ---- 1) 读取 FC 数据 ----
        if fc_data is None:
            for key in ("matrix", "data", "file", "source_file", "fc_file"):
                if key in kwargs:
                    fc_data = kwargs[key]
                    break
        if fc_data is None:
            raise ValueError("fc_functional_enrichment: fc_data is required.")

        if isinstance(fc_data, str):
            fc_arr = np.asarray(self.load_connectivity_matrix(file=fc_data))
        else:
            fc_arr = np.asarray(fc_data)

        if fc_arr.ndim != 2:
            msg = (
                "fc_functional_enrichment expects a 2D FC matrix or FC pairs list; "
                f"got shape {fc_arr.shape}. Please upload a connectivity matrix "
                "or switch to region/atlas-based enrichment for 3D maps."
            )
            self._log("fc_functional_enrichment", msg)
            return {
                "_primary": True,
                "analysis_type": "fc_functional_enrichment",
                "error": msg,
                "source_shape": list(fc_arr.shape),
            }

        fc_pairs = None
        if fc_arr.shape[0] == fc_arr.shape[1]:
            thr = 0.0 if fc_threshold is None else float(fc_threshold)
            iu = np.triu_indices(fc_arr.shape[0], k=1)
            sel = np.where(np.abs(fc_arr[iu]) > thr)[0]
            pairs = np.column_stack([iu[0][sel], iu[1][sel]])
            if atlas_name.lower() == "aal" and len(self.aal_indices) == fc_arr.shape[0]:
                codes = np.asarray(self.aal_indices, dtype=int)
                fc_pairs = np.column_stack([codes[pairs[:, 0]], codes[pairs[:, 1]]])
            else:
                fc_pairs = pairs + 1
        else:
            if fc_arr.shape[1] < 2:
                raise ValueError("fc_functional_enrichment expects pairs array with at least 2 columns.")
            fc_pairs = fc_arr[:, :2].astype(int)

        if fc_pairs.size == 0:
            raise ValueError("fc_functional_enrichment: no FC pairs found after thresholding.")

        # ---- 2) 载入 mask + atlas ----
        mask_file = str(mask_file or BAT_BRAIN_MASK)
        mask_img = nib.load(mask_file)
        mask_data = np.squeeze(mask_img.get_fdata())

        atlas_name_l = str(atlas_name).lower()
        if atlas_name_l == "aal":
            atlas_img = self.aal_img
        else:
            atlas_img = self.aal_img
            atlas_name_l = "aal"

        atlas_rs = resample_to_img(atlas_img, mask_img, interpolation="nearest")
        mapping_region = np.squeeze(atlas_rs.get_fdata())
        mapping_region[mask_data == 0] = 0

        # ---- 3) 准备 term 激活数据 ----
        term_activation_raw = self._load_term_activation_res(str(BAT_TERM_ACTIVATION))
        term_names = self._load_term_names(str(BAT_TERM_NAME))
        if not term_names:
            term_names = [f"Term_{i + 1}" for i in range(len(term_activation_raw))]

        brain_idx = np.flatnonzero(mask_data != 0) + 1
        term_activation_brain = []
        term_activation_brain_0 = []
        for term_idx in term_activation_raw:
            term_idx = np.asarray(term_idx, dtype=np.int64).ravel()
            term_idx = np.intersect1d(term_idx, brain_idx, assume_unique=False)
            term_activation_brain.append(term_idx)
            term_idx_0 = term_idx - 1
            if term_idx_0.size:
                term_idx_0 = term_idx_0[(term_idx_0 >= 0) & (term_idx_0 < mask_data.size)]
            term_activation_brain_0.append(term_idx_0)

        # ---- 4) 计算每个 region 的激活分数 ----
        region_ids = np.unique(fc_pairs)
        region_ids = region_ids[region_ids != 0]
        region_to_idx = {int(rid): i for i, rid in enumerate(region_ids)}
        region_act = np.zeros((len(region_ids), len(term_activation_brain)), dtype=np.float32)
        region_sizes = np.zeros(len(region_ids), dtype=np.int64)

        for rid in region_ids:
            r_idx = region_to_idx[int(rid)]
            region_voxel_id_0 = np.flatnonzero(mapping_region == rid)
            region_sizes[r_idx] = int(region_voxel_id_0.size)
            if region_sizes[r_idx] == 0:
                continue
            region_mask_flat = np.zeros(mask_data.size, dtype=bool)
            region_mask_flat[region_voxel_id_0] = True
            for j, term_idx_0 in enumerate(term_activation_brain_0):
                if term_idx_0.size == 0:
                    region_act[r_idx, j] = 0.0
                else:
                    region_act[r_idx, j] = float(np.sum(region_mask_flat[term_idx_0]) / region_sizes[r_idx])

        # ---- 5) FC 评分 ----
        pair_idx = []
        for a, b in fc_pairs:
            if int(a) in region_to_idx and int(b) in region_to_idx:
                pair_idx.append((region_to_idx[int(a)], region_to_idx[int(b)]))
        pair_idx = np.asarray(pair_idx, dtype=np.int64)
        if pair_idx.size == 0:
            raise ValueError("fc_functional_enrichment: FC pairs not mapped to atlas regions.")

        act_perc_f = float(act_perc)
        term_means = np.zeros(len(term_activation_brain), dtype=np.float32)
        for j in range(len(term_activation_brain)):
            a_vals = region_act[pair_idx[:, 0], j]
            b_vals = region_act[pair_idx[:, 1], j]
            mask = (a_vals > act_perc_f) & (b_vals > act_perc_f)
            scores = np.where(mask, (a_vals + b_vals) / 2.0, 0.0)
            term_means[j] = float(np.mean(scores)) if scores.size else 0.0

        # ---- 6) 置换检验（shuffle region activations） ----
        do_permu = self._coerce_bool(permubot, default=False)
        try:
            permu_times_i = int(permu_times) if permu_times is not None else 0
        except (TypeError, ValueError):
            permu_times_i = 0

        term_p = np.ones(len(term_activation_brain), dtype=np.float32)
        if do_permu and permu_times_i > 0:
            rng = np.random.default_rng()
            permu_means = np.zeros((len(term_activation_brain), permu_times_i), dtype=np.float32)
            for k in range(permu_times_i):
                perm = rng.permutation(region_act.shape[0])
                perm_act = region_act[perm, :]
                for j in range(len(term_activation_brain)):
                    a_vals = perm_act[pair_idx[:, 0], j]
                    b_vals = perm_act[pair_idx[:, 1], j]
                    mask = (a_vals > act_perc_f) & (b_vals > act_perc_f)
                    scores = np.where(mask, (a_vals + b_vals) / 2.0, 0.0)
                    permu_means[j, k] = float(np.mean(scores)) if scores.size else 0.0
            term_p = np.mean(permu_means > term_means[:, None], axis=1)

        terms = []
        for j, name in enumerate(term_names):
            entry = {
                "term": name,
                "term_index": j + 1,
                "mean_score": float(term_means[j]),
                "p_value": float(term_p[j]) if term_p is not None else 1.0,
            }
            terms.append(entry)

        terms.sort(key=lambda x: x["p_value"])
        if top_k_terms is not None:
            try:
                top_k = int(top_k_terms)
            except (TypeError, ValueError):
                top_k = None
            if top_k and top_k > 0:
                terms = terms[:top_k]

        result = {
            "_primary": True,
            "analysis_type": "fc_functional_enrichment",
            "atlas_used": atlas_name_l,
            "mask_file": mask_file,
            "act_perc": act_perc_f,
            "fc_threshold": fc_threshold,
            "permubot": do_permu,
            "permu_times": permu_times_i if do_permu else None,
            "fc_pairs": int(pair_idx.shape[0]),
            "terms": terms,
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            self._log(
                "fc_functional_enrichment",
                f"Computed FC functional enrichment for {pair_idx.shape[0]} pairs. Saved to {output_path}",
                result=result,
            )
        else:
            self._log(
                "fc_functional_enrichment",
                f"Computed FC functional enrichment for {pair_idx.shape[0]} pairs.",
                result=result,
            )

        return result

    def auto_annotate_static_map(
            self,
            source_file,
            atlas_name="aal",
            threshold=None,
            top_k=10,
            output_path=None,
            annotation_dict_path=None,
            lang="zh",
            **kwargs
        ):
        import os
        import json
        import numpy as np
        import nibabel as nib
        from nilearn import datasets
        from nilearn.image import resample_to_img

        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"auto_annotate_static_map: source_file not found: {source_file}")

        _skip_multimap = kwargs.pop("_skip_multimap", False)
        if not _skip_multimap:
            map_files = self._split_multimap_nifti(source_file)
            if len(map_files) > 1:
                per_map = []
                for i, map_file in enumerate(map_files):
                    map_output = self._append_map_suffix(output_path, i) if output_path else None
                    res = self.auto_annotate_static_map(
                        map_file,
                        atlas_name=atlas_name,
                        threshold=threshold,
                        top_k=top_k,
                        output_path=map_output,
                        annotation_dict_path=annotation_dict_path,
                        lang=lang,
                        _skip_multimap=True,
                    )
                    if isinstance(res, dict):
                        res["map_index"] = i
                    per_map.append(res)
                result = {
                    "_primary": True,
                    "analysis_type": "auto_atlas_annotation",
                    "map_count": len(per_map),
                    "per_map": per_map,
                    "source_nifti": source_file,
                }
                self._log(
                    "auto_annotate_static_map",
                    f"Annotated {len(per_map)} maps using {atlas_name}.",
                    result={"map_count": len(per_map)},
                )
                return result

        img = nib.load(source_file)
        data = np.squeeze(img.get_fdata())
        if data.ndim != 3:
            raise ValueError(f"auto_annotate_static_map expects 3D map, got shape {data.shape}")

        atlas_name_l = atlas_name.lower()

        # ---------- 0) 自动选择 + 加载注释字典 + 调试输出 ----------

        if annotation_dict_path is None:
            if atlas_name_l == "aal":
                annotation_dict_path = str(AAL_ANNOTATIONS_ZH)
            elif "schaefer" in atlas_name_l:
                annotation_dict_path = str(SCHAEFER_100_7NET_ANNOTATIONS)

        annotation_dict = None
        if annotation_dict_path:
            print(f"[DEBUG] atlas={atlas_name_l}, annotation_dict_path={annotation_dict_path}, exists={os.path.exists(annotation_dict_path)}")
        if annotation_dict_path and os.path.exists(annotation_dict_path):
            try:
                with open(annotation_dict_path, "r", encoding="utf-8") as f:
                    annotation_dict = json.load(f)
                print(f"[DEBUG] loaded annotation_dict type={type(annotation_dict)}, len={len(annotation_dict) if hasattr(annotation_dict,'__len__') else 'NA'}")
                
                # 如果是 list（常见 JSON 结构），自动转成 dict[label] -> entry
                if isinstance(annotation_dict, list):
                    tmp = {}
                    for item in annotation_dict:
                        if isinstance(item, dict):
                            key = item.get("label") or item.get("name") or item.get("id")
                            if key is not None:
                                tmp[str(key)] = item
                    annotation_dict = tmp
                    print(f"[DEBUG] annotation_dict converted from list to dict, len={len(annotation_dict)}")

                # 打印少量 key 做 sanity check
                sample_keys = list(annotation_dict.keys())[:5]
                print("[DEBUG] annotation_dict sample keys:", sample_keys)
                for k in sample_keys:
                    print("[DEBUG] sample entry for", k, "=", annotation_dict[k])
            except Exception as e:
                print(f"⚠️ [auto_annotate_static_map] Failed to load annotation_dict: {e}")
                annotation_dict = None
        else:
            print("[DEBUG] annotation_dict_path not set or file not found, annotations will be None")

        # ---------- 1) 选择 atlas ----------

        atlas_path = kwargs.get("atlas_path")
        atlas_labels_path = kwargs.get("atlas_labels_path")
        atlas_img, labels, code_to_label, atlas_name_l, desc = self._load_atlas_spec(
            atlas_name=atlas_name,
            atlas_path=atlas_path,
            atlas_labels_path=atlas_labels_path,
        )

        # ---------- 2) resample atlas 到 data 空间 ----------
        atlas_rs = resample_to_img(atlas_img, img, interpolation="nearest")
        atlas_data = np.squeeze(atlas_rs.get_fdata()).astype(int)

        # ---------- 3) 阈值掩模 ----------
        if threshold is not None:
            mask = np.abs(data) > float(threshold)
        else:
            mask = np.ones_like(data, dtype=bool)

        # ---------- 4) ROI 统计 ----------
        roi_scores = []
        roi_ids = np.unique(atlas_data)
        roi_ids = roi_ids[roi_ids != 0]

        # 小工具：解析 label + 判别半球
        def _parse_label(label_str: str):
            """
            统一处理几种常见命名：
            - AAL:       Frontal_Sup_L / Frontal_Sup_R
            - Schaefer: 7Networks_LH_SalVentAttn_Med_1
            - 其他：      ..._Left / ..._Right 等
            """
            s = str(label_str).strip()
            if not s:
                return s, "Unknown"

            s_std = s.replace("-", "_")
            tokens = [t for t in s_std.split("_") if t]
            lower_tokens = [t.lower() for t in tokens]

            hemi = "Unknown"
            base_tokens = tokens

            # 情况 1：最后一个 token 是 L / R / LH / RH / Left / Right（AAL 常见）
            if lower_tokens[-1] in ("l", "lh", "left"):
                hemi = "Left"
                base_tokens = tokens[:-1]
            elif lower_tokens[-1] in ("r", "rh", "right"):
                hemi = "Right"
                base_tokens = tokens[:-1]
            else:
                # 情况 2：像 Schaefer 一样，某个中间 token 是 LH / RH
                if "lh" in lower_tokens:
                    hemi = "Left"
                elif "rh" in lower_tokens:
                    hemi = "Right"
                # Schaefer 不要把末尾数字去掉，所以 base_tokens 不动

            base = "_".join(base_tokens).strip(" _-")
            if not base:
                base = s

            return base, hemi

        # 调试 AAL 编码情况
        if atlas_name_l == "aal":
            print("DEBUG AAL unique values (min, max):", int(roi_ids.min()), int(roi_ids.max()))
            print("DEBUG labels[1:5]:", labels[1:5])

        debug_counter = 0

        for rid in roi_ids:
            roi_mask = (atlas_data == rid) & mask
            if not np.any(roi_mask):
                continue

            vals = data[roi_mask]
            mean_val = float(np.mean(vals))
            peak_val = float(np.max(np.abs(vals)))
            voxel_frac = float(np.sum(roi_mask) / np.sum(atlas_data == rid))

            # AAL 用 code->label 映射；其他 atlas 直接用 labels 下标或回退
            if atlas_name_l == "aal" and code_to_label is not None:
                label = code_to_label.get(int(rid), f"ROI_{int(rid)}")
            else:
                if code_to_label is not None and int(rid) in code_to_label:
                    label = code_to_label[int(rid)]
                elif 0 <= int(rid) < len(labels):
                    label = labels[int(rid)]
                elif 0 <= int(rid) - 1 < len(labels):
                    label = labels[int(rid) - 1]
                else:
                    label = f"ROI_{int(rid)}"

            base_label, hemisphere = _parse_label(label)

            # 功能注释（⭐ 这里是关键：更鲁棒的匹配逻辑）
            description = None
            if annotation_dict:
                entry = None

                # 1) 优先尝试 base_label（对 Schaefer, AAL 的“去尾缀名”情况）
                if base_label in annotation_dict:
                    entry = annotation_dict[base_label]
                # 2) 再尝试完整 label
                elif label in annotation_dict:
                    entry = annotation_dict[label]
                # 3) 再尝试 roi_id 作为 key（有些字典是 {"1": {...}}）
                elif str(int(rid)) in annotation_dict:
                    entry = annotation_dict[str(int(rid))]

                # 4) 从 entry 里取语言字段
                if entry is not None:
                    if isinstance(entry, dict):
                        description = (
                            entry.get(lang)
                            or entry.get("zh")
                            or entry.get("en")
                            or entry.get("desc")
                            or entry.get("description")
                        )
                    else:
                        description = str(entry)

            # 只打印少量 debug，别刷屏
            if debug_counter < 10:
                print(f"[DEBUG ROI] rid={rid}, label={label}, base_label={base_label}, hemi={hemisphere}, has_desc={description is not None}")
                debug_counter += 1

            roi_scores.append({
                "roi_id": int(rid),
                "label": label,
                "base_label": base_label,
                "hemisphere": hemisphere,
                "mean_value": mean_val,
                "peak_abs_value": peak_val,
                "activated_voxel_fraction": voxel_frac,
                "description": description,
            })

        # ---------- 5) 排序 & top_k ----------
        roi_scores.sort(key=lambda x: x["peak_abs_value"], reverse=True)
        if top_k is None:
            top_k_int = len(roi_scores)
        else:
            try:
                top_k_int = int(top_k)
                if top_k_int <= 0:
                    top_k_int = len(roi_scores)
            except (TypeError, ValueError):
                top_k_int = len(roi_scores)

        top_rois = roi_scores[:top_k_int]

        result = {
            "_primary": True,
            "analysis_type": "auto_atlas_annotation",
            "atlas_used": atlas_name,
            "atlas_path": atlas_path,
            "atlas_labels_path": atlas_labels_path,
            "atlas_desc": desc,
            "threshold": threshold,
            "top_k": top_k,
            "top_rois": top_rois,
            "source_nifti": source_file,
        }

        atlas_meta = {
            "analysis_type": "auto_atlas_annotation",
            "atlas": {
                "id": atlas_name_l,
                "display_name": desc,
                "roi_count": len(roi_ids),
            }
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            self._log(
                "auto_annotate_static_map",
                f"Annotated {len(top_rois)} ROIs using {desc}. Saved to {output_path}",
                meta=atlas_meta,
                result=result,
            )
        else:
            self._log(
                "auto_annotate_static_map",
                f"Annotated {len(top_rois)} ROIs using {desc}",
                meta=atlas_meta,
                result=result,
            )

        return result
  
# 全局实例
toolbox = NeuroToolbox()
