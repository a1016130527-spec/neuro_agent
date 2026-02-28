#!/usr/bin/env python
import asyncio
import shutil
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.toolbox import toolbox
from app.agents.planner import get_plan_json
from app.agents.executer import executer_agent
from app.config import (
    WB_COMMAND,
    FSLR32_L_MIDTHICKNESS,
    FSLR32_R_MIDTHICKNESS,
    FSLR32_L_WHITE,
    FSLR32_R_WHITE,
    FSLR32_L_PIAL,
    FSLR32_R_PIAL,
)


TEMP_DIR = ROOT / "temp_data" / "_cifti_planner_validate"


def log(msg: str) -> None:
    print(msg, flush=True)


def find_cifti_sample(root: Path) -> Path:
    preferred = root / "nibabel-nitest-cifti2-master" / "nibabel-nitest-cifti2-master" / "Conte69.MyelinAndCorrThickness.32k_fs_LR.dscalar.nii"
    if preferred.exists():
        return preferred
    for pat in ("*.dscalar.nii", "*.dtseries.nii"):
        hits = list(root.rglob(pat))
        if hits:
            return hits[0]
    return None


def ensure_workbench() -> None:
    if shutil.which(WB_COMMAND) is None:
        raise RuntimeError(
            f"wb_command not found (WB_COMMAND={WB_COMMAND}). Please install Connectome Workbench or set WB_COMMAND."
        )


def ensure_fslr_surfaces() -> None:
    required = [
        FSLR32_L_MIDTHICKNESS,
        FSLR32_R_MIDTHICKNESS,
        FSLR32_L_WHITE,
        FSLR32_R_WHITE,
        FSLR32_L_PIAL,
        FSLR32_R_PIAL,
    ]
    missing = [str(p) for p in required if not Path(p).exists()]
    if missing:
        raise RuntimeError(
            "Missing fsLR32k surfaces for CIFTI projection: " + ", ".join(missing)
        )


def prepare_input(sample: Path) -> Path:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    dest = TEMP_DIR / sample.name
    if not dest.exists():
        shutil.copy2(sample, dest)
    return dest


async def run_validation(sample: Path) -> None:
    info = toolbox.inspect_data(str(sample))
    if not info.get("is_cifti"):
        raise RuntimeError("inspect_data did not detect CIFTI input.")

    surface_space = info.get("surface_space")
    has_cortex = bool(info.get("has_cortex"))
    if has_cortex and surface_space and surface_space.lower() != "fslr":
        raise RuntimeError(
            f"unsupported surface space '{surface_space}', please convert to fsLR32k first."
        )

    ensure_workbench()
    if has_cortex:
        ensure_fslr_surfaces()

    query = "Please auto-annotate this CIFTI map and return top 5 regions."
    plan = await get_plan_json(query, info)

    pipeline = plan.get("pipeline") or []
    actions = [step.get("action") for step in pipeline]
    if "preprocess_standardize_space" not in actions:
        raise RuntimeError("planner pipeline missing preprocess_standardize_space step.")
    if "auto_annotate_static_map" not in actions:
        raise RuntimeError("planner pipeline missing auto_annotate_static_map step.")

    final_results = None
    async for event in executer_agent(plan, str(sample)):
        if not isinstance(event, dict):
            continue
        if event.get("type") == "executer_log":
            log(event.get("content", ""))
        elif event.get("type") == "error":
            raise RuntimeError(event.get("message"))
        elif event.get("type") == "executer_finish":
            final_results = event.get("final_results")

    if not isinstance(final_results, dict):
        raise RuntimeError("executer finished without final_results.")

    mni_path = final_results.get("mni_data")
    if not mni_path or not Path(mni_path).exists():
        raise RuntimeError(f"missing MNI output: {mni_path}")

    annotation = final_results.get("annotation_result")
    if not isinstance(annotation, dict):
        raise RuntimeError("annotation_result missing or not a dict.")

    log("[PASS] CIFTI planner flow validated successfully.")


def main() -> int:
    try:
        sample = find_cifti_sample(ROOT)
        if not sample or not Path(sample).exists():
            raise RuntimeError("no CIFTI sample found in repository.")
        sample = prepare_input(Path(sample))
        asyncio.run(run_validation(sample))
        return 0
    except Exception as e:
        log(f"[FAIL] {e}")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
