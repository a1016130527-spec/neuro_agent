#!/usr/bin/env python3
import asyncio
import csv
import json
import os
import sys
from datetime import datetime

import yaml

from app.core.toolbox import toolbox
from app.config import RECEPTORS_YAML, NEUROMAPS_CACHE_DIR
from app.agents.planner import planner_agent
from app.agents.executer import executer_agent


def _dump_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


async def run_one(query: str, file_path: str, out_dir: str, name: str):
    inspection_report = toolbox.inspect_data(file_path)
    plan_json = None
    last_planner_chunk = None
    try:
        async for chunk in planner_agent(query, inspection_report):
            last_planner_chunk = chunk
            if chunk.get("type") == "planner_finish":
                plan_json = chunk.get("plan")
    except Exception as e:
        _dump_json(
            os.path.join(out_dir, f"{name}_planner_error.json"),
            {"error": str(e), "last_chunk": last_planner_chunk},
        )
        return {"status": "planner_error", "message": str(e)}

    if not plan_json:
        return {"status": "planner_failed", "message": "no plan returned"}
    _dump_json(os.path.join(out_dir, f"{name}_plan.json"), plan_json)

    final = None
    last_exec_chunk = None
    try:
        async for exec_chunk in executer_agent(plan_json, file_path):
            last_exec_chunk = exec_chunk
            if exec_chunk.get("type") == "error":
                _dump_json(
                    os.path.join(out_dir, f"{name}_executer_error.json"),
                    {"error": exec_chunk.get("message"), "chunk": last_exec_chunk},
                )
                return {"status": "executer_error", "message": exec_chunk.get("message")}
            if exec_chunk.get("type") == "executer_finish":
                final = exec_chunk.get("final_results")
    except Exception as e:
        _dump_json(
            os.path.join(out_dir, f"{name}_executer_error.json"),
            {"error": str(e), "last_chunk": last_exec_chunk},
        )
        return {"status": "executer_error", "message": str(e)}

    if not final:
        return {"status": "executer_failed", "message": "no final results"}

    result = final.get("primary_result")
    if not result:
        return {"status": "no_primary_result", "message": "missing primary_result"}

    return {"status": "ok", "result": result}


async def main():
    out_dir = os.path.join("/tmp", "receptor_tests")
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "results.json")
    csv_path = os.path.join(out_dir, "results.csv")

    with open(RECEPTORS_YAML, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    receptors = data.get("receptors") or []
    results = []

    # Use any existing NIfTI file just to satisfy inspect_data (planner requires a file)
    dummy_file = None
    for fname in os.listdir(str(NEUROMAPS_CACHE_DIR)):
        if fname.endswith(".nii") or fname.endswith(".nii.gz"):
            dummy_file = os.path.join(str(NEUROMAPS_CACHE_DIR), fname)
            break
    if not dummy_file:
        print("No NIfTI found in cache; cannot run planner-based tests.")
        return 1

    tmp_dummy = os.path.join("/tmp", "neuromaps_dummy.nii.gz")
    if not os.path.exists(tmp_dummy):
        import shutil
        shutil.copyfile(dummy_file, tmp_dummy)
    dummy_file = tmp_dummy

    for rec in receptors:
        name = rec.get("name")
        genes = rec.get("genes") or []
        space = "MNI152"

        entry = {
            "name": name,
            "space": space,
            "genes": " ".join(genes) if genes else "",
            "status": "unknown",
            "message": "",
            "receptor_map": "",
            "correlation_r": "",
            "p_value": "",
            "permu_p_value": "",
        }

        if not genes:
            entry["status"] = "skipped_no_genes"
            entry["message"] = "no genes listed in receptors.yaml"
            results.append(entry)
            continue

        query = (
            f"用受体 {name} 做受体密度+基因共定位分析，"
            f"基因 {' '.join(genes)}，方法 spearman，置换 5 次"
        )

        try:
            out = await run_one(query, dummy_file, out_dir, name)
            if out.get("status") != "ok":
                entry["status"] = out.get("status")
                entry["message"] = out.get("message", "")
                results.append(entry)
                continue

            result = out["result"]
            entry["status"] = "ok"
            entry["receptor_map"] = result.get("receptor_map", "")
            entry["correlation_r"] = result.get("correlation_r", "")
            entry["p_value"] = result.get("p_value", "")
            entry["permu_p_value"] = result.get("permu_p_value", "")
            results.append(entry)
        except Exception as e:
            entry["status"] = "error"
            entry["message"] = str(e)
            results.append(entry)

    summary = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "total": len(results),
        "ok": sum(1 for r in results if r["status"] == "ok"),
        "skipped_no_genes": sum(1 for r in results if r["status"] == "skipped_no_genes"),
        "missing_map": sum(1 for r in results if r["status"] == "missing_map"),
        "planner_failed": sum(1 for r in results if r["status"] == "planner_failed"),
        "executer_failed": sum(1 for r in results if r["status"] == "executer_failed"),
        "no_primary_result": sum(1 for r in results if r["status"] == "no_primary_result"),
        "planner_error": sum(1 for r in results if r["status"] == "planner_error"),
        "executer_error": sum(1 for r in results if r["status"] == "executer_error"),
        "error": sum(1 for r in results if r["status"] == "error"),
        "cache_dir": str(NEUROMAPS_CACHE_DIR),
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name",
                "space",
                "genes",
                "status",
                "message",
                "receptor_map",
                "correlation_r",
                "p_value",
                "permu_p_value",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(row)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
