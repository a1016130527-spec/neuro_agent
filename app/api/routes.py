import os
import json
import asyncio  # <--- 关键修改：必须导入这个标准库
import io       # <--- 关键修改：用于处理字节流
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, Query, HTTPException
from fastapi.responses import StreamingResponse, HTMLResponse, FileResponse, JSONResponse


from app.config import UPLOAD_DIR, MODEL_NAME, BAT_GENE_NAMES
from app.core.utils import NumpyEncoder
import shutil
from app.core.toolbox import toolbox
from app.agents.planner import planner_agent
from app.agents.executer import executer_agent
import numpy as np
import nibabel as nib
from nilearn import datasets

router = APIRouter()

# 预览缓存目录
PREVIEW_DIR = Path("temp_data") / "_preview"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DATA_DIR = Path("temp_data").resolve()


def _safe_under_temp(path_value: str) -> Path:
    candidate = (TEMP_DATA_DIR / path_value).resolve()
    try:
        candidate.relative_to(TEMP_DATA_DIR)
    except ValueError:
        raise HTTPException(status_code=400, detail="path escapes temp_data")
    return candidate


def _resolve_demo_file(demo_source: str | None) -> str | None:
    """
    将前端 demo_source 映射为后端可执行的本地文件路径。
    统一落在 temp_data/_demo 下，避免后续步骤写入只读目录。
    """
    source = (demo_source or "").strip().lower()
    if not source:
        return None
    if source != "mni152":
        raise HTTPException(status_code=400, detail=f"unsupported demo_source: {demo_source}")

    demo_dir = TEMP_DATA_DIR / "_demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    demo_path = demo_dir / "mni152_2mm.nii.gz"

    ref_path = Path(toolbox._ensure_ref_mni_path()).resolve()
    if not ref_path.exists():
        raise HTTPException(status_code=500, detail="demo template not found")

    if (not demo_path.exists()) or demo_path.stat().st_mtime < ref_path.stat().st_mtime:
        shutil.copyfile(str(ref_path), str(demo_path))

    return str(demo_path)

@router.get("/preview/{filename}")
async def preview_nifti(filename: str):
    """
    给前端 Niivue 用的“稳定预览文件”：
    - 从 temp_data/{filename} 读取
    - 用 nibabel 生成 float32 3D（4D 单帧 squeeze）
    - 缓存到 temp_data/_preview/{filename}.nii.gz
    """
    src = _safe_under_temp(filename)
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"file not found: {filename}")

    # 缓存名：原名 + .nii.gz
    cache_name = filename.replace("/", "_").replace("\\", "_")
    if not cache_name.endswith(".nii.gz"):
        cache_name = cache_name + ".nii.gz"
    dst = PREVIEW_DIR / cache_name

    # 有缓存且比源文件新就直接返回
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return FileResponse(dst, media_type="application/gzip")

    try:
        img = nib.load(str(src))
        data = img.get_fdata(dtype=np.float32)
        data = np.squeeze(data)
        if data.ndim != 3:
            raise ValueError(f"preview expects 3D after squeeze, got shape={data.shape}")

        out = nib.Nifti1Image(data.astype(np.float32), img.affine)
        out.set_data_dtype(np.float32)
        nib.save(out, str(dst))

        return FileResponse(dst, media_type="application/gzip")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"preview build failed: {e}")


@router.get("/atlas/aal/labelmap.nii.gz")
async def atlas_aal_labelmap():
    """
    返回 AAL labelmap（voxel 值就是 ROI id）
    你 toolbox.__init__ 已经 fetch_atlas_aal 过了，这里直接取同一份也行。
    """
    map_path = getattr(toolbox, "aal_maps_path", None)
    if map_path and Path(map_path).exists():
        return FileResponse(str(map_path), media_type="application/gzip")

    # 兼容旧测试桩或未初始化完整 toolbox 的场景
    aal = datasets.fetch_atlas_aal()
    return FileResponse(str(aal.maps), media_type="application/gzip")


@router.get("/atlas/aal/labels.json")
async def atlas_aal_labels():
    """
    返回 AAL 的 {id: label} 映射
    """
    # toolbox 里已经构建好了 aal_code_to_label
    return JSONResponse(content=toolbox.aal_code_to_label)


@router.get("/roi_mask")
async def roi_mask(
    atlas: str = Query("aal"),
    ids: str = Query(..., description="逗号分隔，例如 4101,4102"),
    weights: str = Query(None, description="可选，逗号分隔，与 ids 一一对应，例如 1,0.5"),
):
    """
    根据 atlas 的 labelmap 生成 ROI mask（float32 nii.gz），给 Niivue 当红色 overlay
    """
    atlas_l = (atlas or "").lower()
    if atlas_l != "aal":
        raise HTTPException(status_code=400, detail="currently only atlas=aal is supported")

    try:
        id_list = [int(x) for x in ids.split(",") if x.strip()]
        if not id_list:
            raise ValueError("ids empty")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"bad ids: {e}")

    w_list = None
    if weights:
        try:
            w_list = [float(x) for x in weights.split(",") if x.strip()]
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"bad weights: {e}")

    try:
        mask_img = toolbox.build_aal_roi_mask_img(id_list, w_list)

        # 缓存文件（避免每次都算）
        out_name = f"roi_{atlas_l}_{'_'.join(map(str, id_list))}.nii.gz"
        out_path = PREVIEW_DIR / out_name
        nib.save(mask_img, str(out_path))

        return FileResponse(out_path, media_type="application/gzip")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"roi_mask build failed: {e}")

@router.post("/analyze")
async def analyze_endpoint(
    query: str = Form(...),
    file: UploadFile = File(None),
    demo_source: str = Form(None),
):
    # 1. 保存文件 (代码保持不变)
    file_path = None
    if file:
        upload_dir = "temp_data"
        os.makedirs(upload_dir, exist_ok=True)
        safe_name = os.path.basename(file.filename)
        file_path = os.path.join(upload_dir, safe_name)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif demo_source:
        file_path = _resolve_demo_file(demo_source)
    
    # 2. 强制 Inspect (代码保持不变)
    print(f"🕵️ [System] Inspecting file: {file_path}")
    inspection_report = toolbox.inspect_data(file_path)
    print(f"📊 [System] Inspection Report: {inspection_report}")

    # 3. 定义流式生成器 (🔥 重点修改这里)
    async def event_generator():
        plan_json = None

        # --- A. 运行 Planner ---
        print("🧠 [Planner] Starting...")
        # 先发送一个轻量的 planner_chunk，让前端脱离“Waiting for planner...”
        warmup_chunk = {"type": "planner_chunk", "content": " "}
        yield f"data: {json.dumps(warmup_chunk, cls=NeuroJSONEncoder)}\n\n"
        yield ":\n\n"
        await asyncio.sleep(0)
        async for chunk in planner_agent(query, inspection_report):
            if chunk["type"] == "planner_finish":
                plan_json = chunk["plan"]

            # 🔥 修正 1: 添加 data: 前缀
            yield f"data: {json.dumps(chunk, cls=NeuroJSONEncoder)}\n\n"
            # 发送心跳，尽量减少中间层缓冲
            yield ":\n\n"
            await asyncio.sleep(0)

        # --- B. 决策执行 ---
        if plan_json:
            pipeline = plan_json.get("pipeline", [])
            direct_response = plan_json.get("direct_response")

            # 情况 1: 纯问答
            if not pipeline and direct_response:
                final_res = {"type": "executer_finish", "final_results": {"answer": direct_response}}
                # 🔥 修正 2: 添加 data: 前缀
                yield f"data: {json.dumps(final_res, cls=NeuroJSONEncoder)}\n\n"
                yield ":\n\n"
                await asyncio.sleep(0)

            # 情况 2: 有 Pipeline，启动 Executer
            elif pipeline:
                target_file = inspection_report.get("path")
                print("⚙️ [Executer] Starting...")
                async for exec_chunk in executer_agent(plan_json, target_file):
                    # 🔥 修正 3: 添加 data: 前缀
                    yield f"data: {json.dumps(exec_chunk, cls=NeuroJSONEncoder)}\n\n"
                    yield ":\n\n"
                    await asyncio.sleep(0)
            else:
                err_msg = {"type": "error", "message": "No pipeline generated."}
                # 🔥 修正 4: 添加 data: 前缀
                yield f"data: {json.dumps(err_msg, cls=NeuroJSONEncoder)}\n\n"
                yield ":\n\n"
                await asyncio.sleep(0)

        # 可选：发送结束信号 (虽然前端目前的逻辑不需要，但符合 SSE 规范)
        yield "data: [DONE]\n\n"

    response = StreamingResponse(event_generator(), media_type="text/event-stream")
    response.headers["Cache-Control"] = "no-cache"
    response.headers["Connection"] = "keep-alive"
    response.headers["X-Accel-Buffering"] = "no"
    return response

@router.get("/info")
async def get_sys_info():
    return {"model_name": MODEL_NAME}

@router.get("/mni_template")
async def get_mni_template():
    """
    返回后端使用的 MNI 模板（与配准目标一致）
    """
    path = toolbox._ensure_ref_mni_path()
    return FileResponse(path, media_type="application/gzip")

@router.get("/report/{filename}")
async def get_report(filename: str):
    report_path = _safe_under_temp(str(Path("reports") / filename))
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="report not found")
    return FileResponse(report_path, media_type="text/html")

@router.get("/genes")
async def get_gene_names():
    try:
        names = toolbox._load_gene_names(str(BAT_GENE_NAMES))
    except Exception:
        names = []
    return {"genes": names}

@router.get("/")
async def read_index():
    # 优先找 static 下的
    idx = Path("static/index.html")
    if idx.exists(): return HTMLResponse(content=idx.read_text(encoding="utf-8"))
    
    # 兼容根目录
    idx_root = Path("index.html")
    if idx_root.exists(): return HTMLResponse(content=idx_root.read_text(encoding="utf-8"))
    
    return HTMLResponse(content="<html><body><h3>Index not found in /static</h3></body></html>")

class NeuroJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        # 1. 处理 Numpy 数组/数值
        if isinstance(obj, (np.ndarray, np.generic)):
            # 如果数组太长，就只摘要一下，防止前端卡死
            if isinstance(obj, np.ndarray) and obj.size > 1000:
                return f"<Large Numpy Array shape={obj.shape}>"
            return obj.tolist()
        
        # 2. 处理 Nibabel 图像对象 (即报错的 Nifti1Image)
        # 使用鸭子类型判断，防止没 import nibabel 报错
        if hasattr(obj, 'header') and hasattr(obj, 'get_fdata'):
            return f"<Nifti1Image Object shape={obj.shape} affine={obj.affine.shape}>"
            
        # 3. 处理其他不认识的对象，统统转字符串
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)
