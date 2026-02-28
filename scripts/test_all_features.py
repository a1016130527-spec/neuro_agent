#!/usr/bin/env python
import os
import sys
import json
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.toolbox import toolbox
from app.config import NEUROMAPS_CACHE_DIR


TEMP_DIR = ROOT / "temp_data" / "_feature_tests"
TEMP_DIR.mkdir(parents=True, exist_ok=True)


def find_first(patterns):
    for pat in patterns:
        hits = list(ROOT.rglob(pat))
        if hits:
            return hits[0]
    return None


def log(msg):
    print(msg, flush=True)


def run_test(name, func):
    try:
        func()
        log(f"[PASS] {name}")
        return True
    except Exception as e:
        log(f"[FAIL] {name}: {e}")
        traceback.print_exc()
        return False


def main():
    failures = 0
    skips = 0

    nifti_sample = ROOT / "BAT_V1.1/test_image/Reslice_AAL2.nii"
    if not nifti_sample.exists():
        nifti_sample = find_first(["*.nii", "*.nii.gz"])

    cifti_sample = ROOT / "nibabel-nitest-cifti2-master/nibabel-nitest-cifti2-master/Conte69.MyelinAndCorrThickness.32k_fs_LR.dscalar.nii"
    if not cifti_sample.exists():
        cifti_sample = find_first(["*.dscalar.nii", "*.dtseries.nii"])

    gifti_sample = None
    for cand in ROOT.rglob("*.func.gii"):
        if "fslr" in cand.name.lower() or "fs_lr" in cand.name.lower():
            gifti_sample = cand
            break

    if not nifti_sample or not Path(nifti_sample).exists():
        log("[SKIP] no nifti sample found")
        skips += 1
    else:
        nifti_sample = Path(nifti_sample)

        def t_inspect_nifti():
            info = toolbox.inspect_data(str(nifti_sample))
            assert info["is_nifti"]
        failures += 0 if run_test("inspect_data(nifti)", t_inspect_nifti) else 1

        def t_preprocess_nifti():
            out = TEMP_DIR / "nifti_mni.nii.gz"
            path = toolbox.preprocess_standardize_space(str(nifti_sample), str(out))
            assert Path(path).exists()
        failures += 0 if run_test("preprocess_standardize_space(nifti)", t_preprocess_nifti) else 1

        def t_parcellate_lateralization():
            out = TEMP_DIR / "nifti_mni.nii.gz"
            mni_path = toolbox.preprocess_standardize_space(str(nifti_sample), str(out))
            roi_json = TEMP_DIR / "roi_data.json"
            roi_path = toolbox.parcellate_and_extract(mni_path, "aal", str(roi_json))
            lat_path = TEMP_DIR / "lateralization.json"
            lat = toolbox.calculate_lateralization(roi_path, "Hippocampus", str(lat_path))
            assert isinstance(lat, dict)
        failures += 0 if run_test("parcellate+calculate_lateralization", t_parcellate_lateralization) else 1

        def t_auto_annotate():
            out = TEMP_DIR / "nifti_mni.nii.gz"
            mni_path = toolbox.preprocess_standardize_space(str(nifti_sample), str(out))
            res = toolbox.auto_annotate_static_map(mni_path, atlas_name="aal", top_k=5, output_path=str(TEMP_DIR / "annot.json"))
            assert isinstance(res, dict)
        failures += 0 if run_test("auto_annotate_static_map", t_auto_annotate) else 1

        def t_build_static_connectivity():
            out = TEMP_DIR / "nifti_mni.nii.gz"
            mni_path = toolbox.preprocess_standardize_space(str(nifti_sample), str(out))
            roi_json = TEMP_DIR / "roi_data.json"
            roi_path = toolbox.parcellate_and_extract(mni_path, "aal", str(roi_json))
            mat = toolbox.build_static_connectivity_matrix(roi_path)
            assert isinstance(mat, np.ndarray)
        failures += 0 if run_test("build_static_connectivity_matrix", t_build_static_connectivity) else 1

        def t_matrix_tools():
            mat = np.random.rand(20, 20)
            mat = (mat + mat.T) / 2.0
            txt_path = TEMP_DIR / "matrix.txt"
            np.savetxt(txt_path, mat)
            loaded = toolbox.load_connectivity_matrix(file=str(txt_path))
            thr = toolbox.threshold_matrix(loaded, 0.2)
            res = toolbox.compute_graph_metrics(thr)
            assert isinstance(res, dict)
        failures += 0 if run_test("load/threshold/compute_graph_metrics", t_matrix_tools) else 1

        def t_region_enrichment():
            out = TEMP_DIR / "nifti_mni.nii.gz"
            mni_path = toolbox.preprocess_standardize_space(str(nifti_sample), str(out))
            res = toolbox.region_functional_enrichment(mni_path, top_k_terms=5)
            assert isinstance(res, dict)
        failures += 0 if run_test("region_functional_enrichment", t_region_enrichment) else 1

        def t_region_gene_enrichment():
            out = TEMP_DIR / "nifti_mni.nii.gz"
            mni_path = toolbox.preprocess_standardize_space(str(nifti_sample), str(out))
            res = toolbox.region_gene_enrichment(mni_path, top_k_genes=10)
            assert isinstance(res, dict)
        failures += 0 if run_test("region_gene_enrichment", t_region_gene_enrichment) else 1

        def t_gene_expression_map_and_decoding():
            gene_names = toolbox._load_gene_names(str(ROOT / "BAT_V1.1/genenames.mat"))
            if not gene_names:
                raise ValueError("no gene names loaded")
            genes = gene_names[:3]
            out_map = TEMP_DIR / "gene_map.nii.gz"
            res_map = toolbox.gene_expression_map(gene_names=genes, output_path=str(out_map))
            assert isinstance(res_map, dict)
            out_dec = TEMP_DIR / "gene_decoding.json"
            res_dec = toolbox.gene_expression_decoding(str(nifti_sample), top_k_genes=10, output_path=str(out_dec))
            assert isinstance(res_dec, dict)
        failures += 0 if run_test("gene_expression_map+decoding", t_gene_expression_map_and_decoding) else 1

        def t_fc_enrichment():
            mat = np.random.rand(50, 50)
            mat = (mat + mat.T) / 2.0
            res = toolbox.fc_functional_enrichment(mat, atlas_name="aal", top_k_terms=5)
            assert isinstance(res, dict)
        failures += 0 if run_test("fc_functional_enrichment", t_fc_enrichment) else 1

        def t_receptor_gene_colocalization():
            cache_dir = Path(NEUROMAPS_CACHE_DIR)
            nifti_receptors = list(cache_dir.rglob("*.nii.gz")) if cache_dir.exists() else []
            if not nifti_receptors:
                raise ValueError("no receptor nifti in neuromaps cache")
            rec_path = nifti_receptors[0]
            gene_names = toolbox._load_gene_names(str(ROOT / "BAT_V1.1/genenames.mat"))
            genes = gene_names[:3]
            out_path = TEMP_DIR / "receptor_gene_coloc.json"
            res = toolbox.receptor_gene_colocalization(
                receptor_map_path=str(rec_path),
                gene_names=genes,
                output_path=str(out_path),
                permu_times=100,
            )
            assert isinstance(res, dict)
        failures += 0 if run_test("receptor_gene_colocalization", t_receptor_gene_colocalization) else 1

    if cifti_sample and Path(cifti_sample).exists():
        cifti_sample = Path(cifti_sample)

        def t_inspect_cifti():
            info = toolbox.inspect_data(str(cifti_sample))
            assert info["is_cifti"]
        failures += 0 if run_test("inspect_data(cifti)", t_inspect_cifti) else 1

        def t_preprocess_cifti():
            out = TEMP_DIR / "cifti_mni.nii.gz"
            path = toolbox.preprocess_standardize_space(str(cifti_sample), str(out))
            assert Path(path).exists()
        failures += 0 if run_test("preprocess_standardize_space(cifti)", t_preprocess_cifti) else 1
    else:
        log("[SKIP] no cifti sample found")
        skips += 1

    if gifti_sample and Path(gifti_sample).exists():
        gifti_sample = Path(gifti_sample)

        def t_inspect_gifti():
            info = toolbox.inspect_data(str(gifti_sample))
            assert info["is_gifti"]
        failures += 0 if run_test("inspect_data(gifti)", t_inspect_gifti) else 1

        def t_preprocess_gifti():
            out = TEMP_DIR / "gifti_mni.nii.gz"
            path = toolbox.preprocess_standardize_space(str(gifti_sample), str(out))
            assert Path(path).exists()
        failures += 0 if run_test("preprocess_standardize_space(gifti)", t_preprocess_gifti) else 1
    else:
        log("[SKIP] no fsLR gifti sample found")
        skips += 1

    log(f"Done. failures={failures}, skips={skips}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
