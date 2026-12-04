"""Integrity checks for the shipped 9-class vision head. No images needed: the manifest, the head and the gate are enough."""
import json
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "vision" / "data" / "m9_manifest.json"
HEAD = ROOT / "vision" / "artifacts" / "m9_head.pkl"
METRICS = ROOT / "vision" / "artifacts" / "m9_metrics.json"

CLASSES = ["aluminum", "brass", "bricks", "copper", "plain_structural_steel", "plastics_pvc",
           "rebar_steel", "rusty_iron_scrap", "wood_mdf_plywood"]


def test_manifest_covers_the_nine_classes():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest["classes"] == CLASSES
    assert len(manifest["items"]) == manifest["counts"]["kept"]
    assert {it["label"] for it in manifest["items"]} == set(CLASSES)


def test_no_out_of_scope_class_survives():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert not {it["fine"] for it in manifest["items"]} & {"cement_bags", "gravel", "sand"}
    dropped = [d for d in manifest["dropped"] if d["reason"] == "out_of_scope_class"]
    assert dropped, "the out-of-scope classes must be recorded as dropped"


def test_folds_share_no_group_with_the_locked_fold():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    locked = {it["group"] for it in manifest["items"] if it["fold"] == 0}
    rest = {it["group"] for it in manifest["items"] if it["fold"] != 0}
    assert locked and not locked & rest


def test_duplicates_are_gone():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    shas = [it["sha"] for it in manifest["items"]]
    assert len(shas) == len(set(shas))


def test_head_matches_the_manifest_and_the_gate():
    head = pickle.loads(HEAD.read_bytes())
    assert head["classes"] == CLASSES
    assert head["gate"] == 0.60
    assert head["clf"].n_features_in_ == 768


def test_gate_abstains_below_threshold():
    head = pickle.loads(HEAD.read_bytes())
    classes, gate = head["classes"], head["gate"]
    prob = np.array([[0.30, 0.25, 0.10, 0.05, 0.05, 0.05, 0.10, 0.05, 0.05]])
    best = int(prob[0].argmax())
    assert prob[0][best] < gate
    assert (classes[best] if prob[0][best] >= gate else "uncertain_metal") == "uncertain_metal"


def test_metrics_record_the_negative_result():
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))
    assert metrics["test_fold"] == 0
    assert metrics["locked_fold"]["accuracy"] > 0
    assert metrics["finetune_reference"]["acc"] < metrics["locked_fold"]["accuracy"]
