"""Run from the repository root: python -m streamlit run demo/app.py."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from PIL import ImageDraw
from demo.adapter import (
    Assets, DemoError, InferenceEngine, ROOT, CARE_CLASSES, LABELS, METHODS, MATERIALS,
    REASONS, MAX_GARMENTS, decode_photo, digest, generate_plan, describe_load,
    evidence_notes, export_recording, import_recording, official_classes, runtime_versions,
)

st.set_page_config(page_title="AI Laundry Load Planner", page_icon="🧺", layout="wide")
st.markdown("""<style>
.stApp { background: #f7f8f5; color: #203c3c; }
.block-container { max-width: 1440px; padding-top: 2.3rem; padding-bottom: 1.5rem; }
h1 { font-size: 2.65rem !important; letter-spacing: -.055em; color: #173c3c; }
h2, h3 { color: #234a49; letter-spacing: -.02em; }
div[data-testid="stVerticalBlockBorderWrapper"] { background: #fff; border-radius: 16px; }
div[data-testid="stImage"] img { border-radius: 10px; object-fit: contain; }
div[data-testid="stMetricValue"] { color: #20766e; }
.eyebrow { color: #52766d; letter-spacing: .16em; font-size: .73rem; font-weight: 700; }
.subtitle { font-size: 1.05rem; color: #59716b; margin-bottom: 1rem; }
.status-pill { display: inline-block; padding: .28rem .65rem; border-radius: 99px;
 background: #e7efea; color: #315c50; font-size: .78rem; font-weight: 600; }
.program { font-size: 2.1rem; color: #20766e; font-weight: 700; letter-spacing: -.04em; }
.quiet { color: #67786f; font-size: .88rem; }
button[kind="primary"] { background: #24756c; border-color: #24756c; }
</style>""", unsafe_allow_html=True)


def clear_results(clear_analysis=False):
    st.session_state.pop("plan_result", None)
    if clear_analysis:
        st.session_state.pop("observations", None)
        st.session_state.pop("recording", None)


def analyze_action():
    clear_results(clear_analysis=True)
    st.session_state.pop("action_error", None)
    try:
        photos = [(i["metadata"]["garment_id"], i["data"]) for i in st.session_state["items"]]
        with st.spinner("Running official YOLOv8n and frozen calibration…"):
            st.session_state.observations = st.session_state.engine.analyze(photos)
        st.session_state.step = "2 · Evidence"
    except Exception as exc:
        st.session_state.action_error = f"Analysis failed; no plan generated. {exc}"


def plan_action():
    clear_results()
    st.session_state.pop("action_error", None)
    try:
        plan, garments = generate_plan([i["metadata"] for i in st.session_state["items"]],
                                      st.session_state.observations)
        st.session_state.plan_result = (plan, garments, "calibrated")
        st.session_state.step = "3 · Plan"
    except DemoError as exc:
        st.session_state.action_error = str(exc)


def metadata_default(gid):
    # Conservative UI defaults are user inputs, never visual predictions.
    return {"garment_id": gid, "material": "cotton", "color": "dark",
            "preferred_temp": 30, "prefer_bleach": False}


def init_state():
    for key, default in {"items": [], "mode_previous": "Live photos", "step": "1 · Garments",
                         "generation": 0, "upload_signature": None}.items():
        if key not in st.session_state:
            st.session_state[key] = default
    if "next_step" in st.session_state:
        st.session_state.step = st.session_state.pop("next_step")


def caption_photo(item, annotated=False):
    photo = decode_photo(item["data"])
    photo.thumbnail((600, 240))
    if annotated and st.session_state.get("observations"):
        observation = next(o for o in st.session_state.observations if o["garment_id"] == item["metadata"]["garment_id"])
        names = official_classes()
        draw = ImageDraw.Draw(photo)
        # Presentation boxes are deliberately filtered; planner scores use all retained boxes.
        for detection in observation["detections"]:
            name = names[detection["class_id"]]
            if name not in CARE_CLASSES or detection["confidence"] < .25:
                continue
            x, y, w, h = detection["xywhn"]
            bounds = ((x-w/2)*photo.width, (y-h/2)*photo.height,
                      (x+w/2)*photo.width, (y+h/2)*photo.height)
            draw.rectangle(bounds, outline="#24756c", width=2)
            draw.text((max(0, bounds[0]), max(0, bounds[1]-12)), name, fill="#24756c")
    st.image(photo, width="stretch")


def render_garments():
    items = st.session_state["items"]
    if not items:
        with st.container(border=True):
            st.subheader("One label photo. One garment.")
            st.write("Add 2–6 care-label photos for a quick classroom demonstration.")
            st.caption("You supply the material and color. The model recognizes care symbols only.")
        return
    st.caption("Check these manual inputs. Defaults are cotton, dark and 30°C; they are not inferred from the photo.")
    before = json.dumps([i["metadata"] for i in items], sort_keys=True)
    for start in range(0, len(items), 4):
        columns = st.columns(min(len(items)-start, 4))
        for col, item in zip(columns, items[start:start+4]):
            with col, st.container(border=True):
                m = item["metadata"]
                gid = m["garment_id"]
                st.markdown(f"**{gid}**")
                caption_photo(item)
                st.caption(item["filename"])
                prefix = f"{st.session_state.generation}-{gid}"
                m["material"] = st.selectbox("Material", MATERIALS, index=MATERIALS.index(m["material"]),
                    format_func=lambda s: s.replace("_", " / ").title(), key=f"material-{prefix}")
                m["color"] = st.selectbox("Color", ["white", "light", "dark"],
                    index=["white", "light", "dark"].index(m["color"]), key=f"color-{prefix}")
                m["preferred_temp"] = st.selectbox("Preferred temperature", [30, 40, 50],
                    index=[30, 40, 50].index(m["preferred_temp"]), format_func=lambda t: f"{t}°C",
                    help="A soft preference, not a care-label instruction. 50°C is a study program option.",
                    key=f"temp-{prefix}")
                if m["color"] == "white":
                    m["prefer_bleach"] = st.checkbox("Prefer oxygen bleach", value=m["prefer_bleach"],
                        key=f"bleach-{prefix}", help="The planner may decline this preference.")
                else:
                    m["prefer_bleach"] = False
                    st.caption("Bleach options apply only to whites.")
    if before != json.dumps([i["metadata"] for i in items], sort_keys=True):
        clear_results()


def render_evidence():
    observations = st.session_state.get("observations")
    if not observations:
        st.info("Analyze the uploaded labels to see real detector evidence here. No placeholder predictions are shown.")
        return
    st.caption("Visible symbol suggestions use raw confidence ≥ 0.25. All retained detections down to 0.001 feed the planner.")
    boxes = st.checkbox("Show prominent planning-symbol boxes", value=False)
    lookup = {o["garment_id"]: o for o in observations}
    for start in range(0, len(st.session_state["items"]), 4):
        columns = st.columns(min(len(st.session_state["items"])-start, 4))
        for col, item in zip(columns, st.session_state["items"][start:start+4]):
            with col, st.container(border=True):
                gid = item["metadata"]["garment_id"]
                observation = lookup[gid]
                st.markdown(f"**{gid}**")
                caption_photo(item, annotated=boxes)
                prominent = [name for name in CARE_CLASSES if observation["raw"][name] >= .25]
                if prominent:
                    st.write(" · ".join(LABELS[name] for name in prominent))
                else:
                    st.write("No prominent washing symbol")
                for note in evidence_notes(observation, item["metadata"]["material"]):
                    st.caption(note)
                with st.expander("Five scores & calibration"):
                    st.dataframe([
                        {"Restriction": name, "Raw": observation["raw"][name],
                         "Selected": observation["calibrated"][name],
                         "Retained": observation["raw"][name] > 0, "Method": METHODS[name]}
                        for name in CARE_CLASSES], hide_index=True, width="stretch")
                    st.caption("Raw is maximum post-NMS confidence. Selected is the frozen planner input. "
                               "Do-not-bleach is a constant prevalence estimate, not an image-specific detection. "
                               "Hand-wash and do-not-wash remain raw. Missing detections do not mean permission.")
                with st.expander("All retained detector boxes"):
                    names = official_classes()
                    st.json([dict(symbol=names[d["class_id"]], **d) for d in observation["detections"]], expanded=False)
    st.caption("Photo quality and missed symbols can change decisions. Only five restrictions are modeled; other care instructions still need checking.")


def render_plan():
    result = st.session_state.get("plan_result")
    if result is None:
        st.info("Generate a plan after analyzing the current basket. Every garment will be assigned once or deferred once.")
        return
    plan, garments, method = result
    metrics = st.columns(4)
    for col, label, value in zip(metrics, ["Garments", "Machine loads", "Manual review", "Policy"],
                                 [len(garments), len(plan.loads), len(plan.deferred), method.title()]):
        col.metric(label, value)
    left, right = st.columns([2, 1])
    with left:
        if not plan.loads:
            st.info("No machine loads proposed. All garments need manual review under the current evidence.")
        for number, load in enumerate(plan.loads, 1):
            explanation = describe_load(load, garments, method)
            with st.container(border=True):
                st.markdown(f"**Load {number} · {', '.join(load.garment_ids)}**")
                st.markdown(f'<div class="program">{load.program.temp}°C <span class="quiet">/ '
                            f'{"Oxygen bleach" if load.program.bleach else "No bleach"}</span></div>', unsafe_allow_html=True)
                st.write(explanation["text"])
                with st.expander("Why this program?"):
                    st.write("The existing exact solver minimizes simulated operating cost plus unmet temperature/bleach preferences. "
                             "Ties favor fewer loads, then lower temperatures and no bleach.")
                    st.json(explanation, expanded=False)
                    st.caption("The restriction-score sum is a decision index, not a probability of physical damage. "
                               "Costs and material rules are study assumptions, not measured washing performance.")
    with right:
        with st.container(border=True):
            st.subheader("Manual review")
            if not plan.deferred:
                st.write("No garments deferred by this policy.")
                st.caption("This is not a guarantee that the real garments can be safely machine washed.")
            for gid, reason in plan.deferred.items():
                st.markdown(f"**{gid}**")
                st.write(REASONS.get(reason, reason))
        with st.expander("Compare raw vs. calibrated"):
            metadata = [i["metadata"] for i in st.session_state["items"]]
            comparison = []
            for name in ["raw", "calibrated"]:
                other, _ = generate_plan(metadata, st.session_state.observations, name)
                comparison.append({"Policy": name.title(), "Loads": len(other.loads), "Reviews": len(other.deferred),
                    "Assignments": "; ".join(", ".join(x.garment_ids) for x in other.loads) or "None",
                    "Programs": "; ".join(f"{x.program.temp}°C / {'bleach' if x.program.bleach else 'no bleach'}" for x in other.loads) or "None"})
            st.dataframe(comparison, hide_index=True)
            st.caption("Different groupings do not establish better safety. In the published experiment, a fixed "
                       "30°C/no-bleach control with matched deferrals reproduced the calibrated policy's main result.")
    if st.session_state.get("engine") and st.session_state.mode_previous == "Live photos":
        try:
            recording = export_recording(st.session_state["items"], st.session_state.observations, st.session_state.engine)
            st.download_button("Save inference replay", recording, "laundry-inference-replay.json", "application/json",
                               help="Contains your original photos and real inference. Store locally; do not commit personal images.")
        except DemoError as exc:
            st.error(str(exc))
    st.download_button("Download plan", json.dumps({"mode": st.session_state.mode_previous, "policy": method,
        "plan": asdict(plan), "research_demo": True}, indent=2), "laundry-plan.json", "application/json")


init_state()
st.markdown('<div class="eyebrow">STAT UN3108 · APPLIED DEEP LEARNING & AI</div>', unsafe_allow_html=True)
st.title("AI Laundry Load Planner")
st.markdown('<div class="subtitle">A few label photos. Clear care evidence. An explainable load plan.</div>', unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Demo setup")
    mode = st.radio("Evidence source", ["Live photos", "Recorded inference"], key="source_mode")
    st.caption("Live uses the official YOLOv8n checkpoint. Replay reuses saved inference and recomputes the plan.")
    checkpoint = st.text_input("Official checkpoint path", value=os.getenv("LAUNDRY_CHECKPOINT", ""),
        placeholder="/path/to/weights/best.pt")
    release = st.text_input("Extracted verified_release path", value=os.getenv("LAUNDRY_RELEASE_DIR", ""),
        placeholder="/path/to/verified_release")
    assets = Assets(Path(checkpoint).expanduser(), Path(release).expanduser())
    asset_key = (checkpoint, release)
    if st.session_state.get("asset_key") != asset_key:
        st.session_state.asset_key = asset_key
        st.session_state.pop("engine", None)
        if mode == "Live photos":
            clear_results(clear_analysis=True)
    if st.button("Verify artifacts & load model", disabled=not checkpoint or not release):
        try:
            with st.spinner("Verifying released hashes and loading YOLOv8n…"):
                st.session_state.engine = InferenceEngine(assets)
            st.success("Official checkpoint loaded. No image inference has run yet.")
        except Exception as exc:
            st.session_state.pop("engine", None)
            clear_results(clear_analysis=True)
            st.error(f"Model setup failed: {exc}")
    with st.expander("Required files and provenance"):
        st.write("The repository includes planner settings, but not the official weights or fitted calibration parameters.")
        st.markdown("[Team checkpoint folder](https://drive.google.com/drive/folders/1tCrgmRkfuqu_Imz1VpS-z1uClRqSiVLJ)")
        st.markdown("[Phase 3C calibration ZIP](https://drive.google.com/file/d/1GpDCtLBnMCdyTIdqWqJEPVKnLeRDHoZ5/view)")
        st.caption("Keep the extracted verified_release directory intact, including frozen_calibration and parity.")
        st.json(runtime_versions(), expanded=False)
    st.divider()
    st.caption("Research demonstration. Material, color and preferences are entered manually. "
               "Only the study's washing restrictions are modeled. No training, no oracle, no ground-truth lookup.")

if mode != st.session_state.mode_previous:
    clear_results(clear_analysis=True)
    st.session_state["items"] = []
    st.session_state.upload_signature = None
    st.session_state.generation += 1
    st.session_state.step = "1 · Garments"
    st.session_state.mode_previous = mode

if mode == "Live photos":
    if not st.session_state.get("engine"):
        st.warning("Live recognition is not ready: configure the official checkpoint and calibration release in Demo setup. "
                   "You can upload photos and enter garment details now; no predictions will be substituted.")
    else:
        st.markdown('<span class="status-pill">Official model loaded · CPU inference</span>', unsafe_allow_html=True)
    with st.expander("Add, remove or replace label photos", expanded=not st.session_state["items"]):
        uploads = st.file_uploader("Care-label photos", type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True, key=f"photos-{st.session_state.generation}",
            help="1–6 images, each up to 12 MB / 24 MP. One garment per photo. Use × to remove a photo, then add its replacement.")
        st.caption("Phone photos are welcome. Export HEIC as JPEG. Removing or replacing a photo requires a new analysis.")
        signature = [(u.name, digest(u.getvalue())) for u in uploads]
        if signature != st.session_state.upload_signature:
            clear_results(clear_analysis=True)
            st.session_state.upload_signature = signature
            st.session_state["items"] = []
            if len(uploads) > MAX_GARMENTS:
                st.session_state.upload_error = "Please keep at most six photos. Remove extra files using ×."
            else:
                try:
                    for n, upload in enumerate(uploads, 1):
                        data = upload.getvalue()
                        decode_photo(data)
                        st.session_state["items"].append({"filename": upload.name, "data": data,
                                                      "metadata": metadata_default(f"Garment {n}")})
                    st.session_state.pop("upload_error", None)
                    # A revision in widget keys prevents metadata leaking to a different photo.
                    st.session_state.metadata_revision = digest(json.dumps(signature).encode())[:16]
                    for key in list(st.session_state):
                        if key.startswith(("material-", "color-", "temp-", "bleach-")):
                            del st.session_state[key]
                except DemoError as exc:
                    st.session_state["items"] = []
                    st.session_state.upload_error = str(exc)
        if st.session_state.get("upload_error"):
            st.error(st.session_state.upload_error)
else:
    st.info("RECORDED INFERENCE · No detector runs in this mode. Saved evidence is replayed; plans are recomputed with current manual inputs.")
    with st.expander("Open a previously saved inference replay", expanded=not st.session_state["items"]):
        replay = st.file_uploader("Inference replay JSON", type=["json"], key=f"replay-{st.session_state.generation}")
        replay_hash = digest(replay.getvalue()) if replay else None
        if replay_hash != st.session_state.upload_signature:
            clear_results(clear_analysis=True)
            st.session_state["items"] = []
            st.session_state.upload_signature = replay_hash
            st.session_state.pop("replay_error", None)
            for key in list(st.session_state):
                if key.startswith(("material-", "color-", "temp-", "bleach-")):
                    del st.session_state[key]
            if replay:
                try:
                    items, observations, record = import_recording(replay.getvalue())
                    st.session_state["items"] = items
                    st.session_state.observations = observations
                    st.session_state.recording = record
                    st.session_state.pop("replay_error", None)
                except DemoError as exc:
                    st.session_state.replay_error = str(exc)
        if st.session_state.get("replay_error"):
            st.error(st.session_state.replay_error)
    if st.session_state.get("recording"):
        st.caption(f"Recorded at {st.session_state.recording['recorded_at_utc']} · "
                   "Photo hashes, recorded boxes and released calibration are checked. Local recordings are not signed certificates.")

st.radio("Workflow", ["1 · Garments", "2 · Evidence", "3 · Plan"], key="step", horizontal=True, label_visibility="collapsed")
if st.session_state.step == "2 · Evidence":
    render_evidence()
elif st.session_state.step == "3 · Plan":
    render_plan()
else:
    render_garments()

st.divider()
actions = st.columns([1, 1, 1.2])
with actions[0]:
    st.button("Analyze Care Labels", type="primary", width="stretch", on_click=analyze_action,
              disabled=mode != "Live photos" or not st.session_state["items"] or not st.session_state.get("engine"))
with actions[1]:
    st.button("Generate Laundry Plan", type="primary", width="stretch", on_click=plan_action,
              disabled=not st.session_state.get("observations"))
with actions[2]:
    st.caption("Upload → recognize → plan. The selected policy uses frozen calibration and a 0.10 restriction-score tolerance.")
if st.session_state.get("action_error"):
    st.error(st.session_state.action_error)
st.caption("Research demo, not a garment-care safety system. Study outcomes measure annotation-rule violations, "
           "not observed fabric damage. A missing symbol is not permission to wash.")
