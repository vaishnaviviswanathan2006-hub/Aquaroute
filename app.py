"""AquaRoute: flood risk and drainage dashboard.

Run:  streamlit run app.py
Frames can come from Replay (6 stored tiles), Upload photos, or Camera.
Every new frame is segmented and the risk map and priority zones are recomputed.
"""
import base64
import hashlib
import io
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

import core
import inbox as tg

st.set_page_config(page_title="AquaRoute", page_icon="🌊", layout="wide")


@st.cache_resource(show_spinner="Loading model and map data...")
def load_all():
    import onnxruntime as ort

    proj = core.Project.load(".")
    sess = ort.InferenceSession(proj.paths["model"], providers=["CPUExecutionProvider"])
    return proj, sess, core.replay_frames(proj)


try:
    proj, sess, replay = load_all()
except Exception as e:  # show a readable message instead of a traceback
    st.error(f"Could not start: {e}")
    st.stop()


def fresh(done=None):
    st.session_state.eng = core.Engine(proj)
    st.session_state.idx = 0
    st.session_state.done = set(done or [])


if "eng" not in st.session_state:
    fresh()
eng = st.session_state.eng


# ---------------------------------------------------------------- Telegram inbox (live photo feed)
def tg_secrets():
    """(bot token, approved chat ids) from the app's Secrets, or None if not set up."""
    try:
        return str(st.secrets["TELEGRAM_BOT_TOKEN"]), str(st.secrets.get("TELEGRAM_ALLOWED_CHATS", ""))
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _make_inbox(token, allowed):
    return tg.TelegramInbox(token, allowed)


def get_inbox():
    cfg = tg_secrets()
    return _make_inbox(*cfg) if cfg else None


@st.fragment(run_every=4)
def tg_watcher(box):
    """Checks Telegram every 4 seconds; when new photos arrive, re-runs the whole dashboard."""
    box.poll()
    if box.total > st.session_state.get("tg_cursor", 0):
        st.rerun(scope="app")
    when = time.strftime("%H:%M:%S", time.localtime(box.last_time)) if box.last_time else "none yet"
    st.caption(f"Listening to Telegram. {box.total} photo(s) received so far, last at {when}.")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Frames come from")
    mode = st.radio("Source", ["Replay (stored frames)", "Upload photos", "Camera", "Telegram inbox (live)"], label_visibility="collapsed")
    st.header("Settings")
    share = st.slider("High-risk share of area (%)", 2.0, 20.0, float(round(proj.high_share_default, 1)), 0.1)
    use_obs = st.toggle("Let drone-seen water raise risk (experimental)", value=False)
    w_obs = st.slider("Weight of seen water", 0.0, 0.5, 0.25, 0.05, disabled=not use_obs)
    clat, clon = proj.center_latlon()
    if mode != "Replay (stored frames)":
        st.header("Photo location")
        st.caption("Used when a photo has no GPS. Phone browsers usually remove GPS, drone photos keep it.")
        in_lat = st.number_input("Latitude", value=float(round(clat, 5)), format="%.5f")
        in_lon = st.number_input("Longitude", value=float(round(clon, 5)), format="%.5f")
        in_alt = st.number_input("Flight height above ground (m)", value=80.0, min_value=5.0, max_value=500.0)
        in_fov = st.number_input("Camera horizontal field of view (degrees)", value=70.0, min_value=30.0, max_value=120.0)

# ---------------------------------------------------------------- header
st.title("🌊 AquaRoute: flood risk and drainage dashboard")
wkm, hkm = proj.size_km()
st.caption(f"Study area: {wkm:.1f} x {hkm:.1f} km around {clat:.4f} N, {clon:.4f} E. "
           "Risk is relative to this area (0 = lowest, 1 = highest in the box).")

# ---------------------------------------------------------------- frame sources and buttons
status = st.empty()
files = []
if mode == "Upload photos":
    files = st.file_uploader("Drone photos (JPG or PNG)", type=["jpg", "jpeg", "png"],
                             accept_multiple_files=True) or []
elif mode == "Camera":
    cam = st.camera_input("Take a photo")
    files = [cam] if cam else []

tg_box = None
if mode == "Telegram inbox (live)":
    tg_box = get_inbox()
    if tg_box is None:
        st.info("Telegram is not set up yet. In Telegram, message @BotFather and send /newbot to get a token. "
                "Then open this app's Settings > Secrets and add two lines:\n\n"
                "TELEGRAM_BOT_TOKEN = \"your token\"\n\nTELEGRAM_ALLOWED_CHATS = \"\"\n\n"
                "Send any message to your bot: it replies with your chat id. Put that number in "
                "TELEGRAM_ALLOWED_CHATS and save. See the README for the full steps.")
    else:
        if "tg_cursor" not in st.session_state:
            st.session_state.tg_cursor = tg_box.total          # only new photos, not old ones
        st.caption(f"Bot: @{tg_box.bot_name or 'unknown'}. Send photos to it as a File (paperclip, then File) "
                   "to keep GPS, or add a caption like: 13.0625, 80.2762, 90 (latitude, longitude, height in m).")
        if tg_box.last_error:
            st.warning(f"Telegram problem: {tg_box.last_error}")
        if tg_box.unknown_chat and not tg_box.allowed:
            st.warning(f"A message came from chat id {tg_box.unknown_chat}. If that is you, put this number in "
                       "TELEGRAM_ALLOWED_CHATS in the app Secrets.")
        tg_watcher(tg_box)
        if st.button("Load the last 20 photos"):
            st.session_state.tg_cursor = max(0, tg_box.total - 20)


def file_key(f):
    return hashlib.md5(f.getvalue()).hexdigest()


run = step = False
if mode == "Replay (stored frames)":
    c1, c2, c3 = st.columns(3)
    run = c1.button("▶ Run", type="primary")
    step = c2.button("⏭ Step")
    if c3.button("↺ Reset"):
        fresh()
        eng = st.session_state.eng
else:
    if st.button("↺ Clear all frames"):
        fresh(done=[file_key(f) for f in files])  # do not re-add the photos that are still in the box
        eng = st.session_state.eng
        if tg_box is not None:
            st.session_state.tg_cursor = tg_box.total

tabs = st.tabs(["Overview", "Priority zones", "Land cover", "Web map", "Method and data quality"])
overview_slot = tabs[0].empty()


# ---------------------------------------------------------------- computing and drawing
def compute():
    risk = eng.risk(use_obs, w_obs)
    thr = proj.threshold(share)
    zdf, zlab, cen = core.compute_zones(proj, risk, thr, eng.seen())
    return risk, thr, zdf, zlab, cen, core.summary(proj, risk, thr, zdf, eng)


def draw_overview(risk, thr, zdf, zlab, cen, s):
    a, b, c = st.columns(3)
    a.metric("Study area", f"{s['study_ha']:.0f} ha")
    a.caption(f"{s['study_ha'] / 100:.2f} km² (risk grid)")
    b.metric("High-risk area", f"{s['high_ha']:.1f} ha")
    b.caption(f"{s['high_pct']:.1f}% of the area")
    if s["nodrain_ha"] is not None:
        c.metric("No drain within 50 m", f"{s['nodrain_ha']:.1f} ha")
        c.caption(f"{s['nodrain_pct']:.0f}% of high-risk ({s['osm_note']})")
    else:
        c.metric("No drain within 50 m", "n/a")
    d, e, f = st.columns(3)
    d.metric("Priority zones", s["n_zones"])
    d.caption(f"largest {s['largest']:.1f} ha")
    e.metric("Impervious surface", f"{s['imperv']:.1f}%" if s["imperv"] is not None else "n/a")
    e.caption("buildings + roads (OSM)")
    f.metric("Drone coverage", f"{s['coverage']:.0f}%")
    f.caption(f"{s['frames']} frame(s) processed")

    msg = f"**{s['high_pct']:.1f}% of the study area ({s['high_ha']:.1f} ha) is high flood risk.**"
    if s["nodrain_pct"] is not None:
        msg += f" {s['nodrain_pct']:.0f}% of that has no mapped drain within 50 m."
    if len(zdf):
        la, lo = proj.cell_to_latlon(*cen[0])
        msg += (f" Highest-priority zone: **Zone 1**, {zdf.iloc[0]['Area (ha)']:.1f} ha, "
                f"near {la:.5f} N, {lo:.5f} E.")
    nd = proj.n_drains()
    if nd is not None and nd <= 3:
        msg += (f"\n\n⚠ OpenStreetMap maps only {nd} drain feature(s) here, so the drainage deficit is an "
                "upper bound until a field drain survey is added.")
    st.info(msg)

    left, right = st.columns(2)
    with left:
        if eng.last_overlay is not None:
            st.image(eng.last_overlay)
            st.caption(f"Latest frame: {eng.last_label} ({eng.frames[-1]['seconds']:.1f} s)")
        else:
            st.info("No frame yet. Press Run or Step, or add a photo.")
    with right:
        st.image(core.render_map(proj, risk, zlab, cen, eng))
        st.caption("Flood risk map, updated as frames arrive")
    st.caption("Frame colours: red = building, yellow = road, blue = water, green = vegetation, grey = other. "
               "Map: orange/red = flood risk, purple = high risk with no mapped drain nearby, numbered circles = "
               "priority zones (1 = highest), blue = water seen by the camera (experimental), white boxes = frames "
               "processed, yellow box = latest frame.")


def add(rgb, rect, label):
    try:
        eng.add_frame(sess, rgb, rect, label)
        return True
    except ValueError as err:
        st.warning(f"{label}: {err}")
        return False


# ---------------------------------------------------------------- process new frames
if mode == "Replay (stored frames)":
    if (run or step) and st.session_state.idx >= len(replay):
        status.info("All stored frames are already processed. Press Reset to start again.")
    elif run:
        while st.session_state.idx < len(replay):
            i = st.session_state.idx
            status.info(f"Processing frame {i + 1} of {len(replay)}...")
            fr = replay[i]
            add(fr["rgb"], fr["rect"], fr["label"])
            st.session_state.idx += 1
            with overview_slot.container():
                draw_overview(*compute())
            time.sleep(0.2)
        status.success(f"All {len(replay)} frames processed.")
    elif step:
        i = st.session_state.idx
        status.info(f"Processing frame {i + 1} of {len(replay)}...")
        fr = replay[i]
        add(fr["rgb"], fr["rect"], fr["label"])
        st.session_state.idx += 1
        status.empty()
    elif st.session_state.idx:
        status.info(f"{st.session_state.idx} of {len(replay)} frames processed.")
else:
    def place_photo(rgb, meta, name):
        """Put one photo on the map. meta = {lat, lon, alt, how} or None (then the sidebar location is used)."""
        if meta:
            lat, lon = meta["lat"], meta["lon"]
            alt = meta.get("alt") or in_alt
            how = meta.get("how", "GPS from the photo")
        else:
            lat, lon, alt, how = in_lat, in_lon, in_alt, "sidebar location (no GPS)"
        rect = core.footprint_rect(proj, lat, lon, alt, rgb.shape[1], rgb.shape[0], in_fov)
        with st.spinner("Segmenting..."):
            ok = add(rgb, rect, name)
        return f"{name}: placed using {how}, height {alt:.0f} m." if ok else None

    notes = []
    for f in files:
        key = file_key(f)
        if key in st.session_state.done:
            continue
        st.session_state.done.add(key)
        data = f.getvalue()
        img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        if max(img.size) > 1600:
            img.thumbnail((1600, 1600))
        meta = core.read_photo_meta(data)
        if meta:
            meta["how"] = "GPS from the photo"
        note = place_photo(np.array(img), meta, getattr(f, "name", None) or "camera photo")
        if note:
            notes.append(note)
    if tg_box is not None:
        new_items, st.session_state.tg_cursor = tg_box.since(st.session_state.tg_cursor)
        for it in new_items:
            img = Image.open(io.BytesIO(it["data"])).convert("RGB")
            note = place_photo(np.array(img), it["meta"], "telegram " + it["name"])
            if note:
                notes.append(note)
    if notes:
        status.info("  \n".join(notes))

risk, thr, zdf, zlab, cen, s = compute()
with overview_slot.container():
    draw_overview(risk, thr, zdf, zlab, cen, s)

# ---------------------------------------------------------------- tab: priority zones
with tabs[1]:
    st.subheader("Where to act first")
    if zdf.empty:
        st.info("No zones at this setting. Raise the high-risk share in the sidebar.")
    else:
        st.dataframe(
            zdf, hide_index=True,
            column_config={
                "Priority score": st.column_config.ProgressColumn("Priority score", min_value=0, max_value=100, format="%d"),
                "Location": st.column_config.LinkColumn("Location", display_text="Open in Google Maps"),
            },
        )
        d1, d2 = st.columns(2)
        d1.download_button("⬇ CSV", zdf.to_csv(index=False).encode(), "priority_zones.csv", "text/csv")
        d2.download_button("⬇ GeoJSON", core.zones_geojson(proj, zdf, zlab).encode(),
                           "priority_zones.geojson", "application/geo+json")
        st.bar_chart(zdf.set_index("Zone")["Priority score"])
    with st.expander("How the priority score works"):
        st.write("Score = zone area × mean risk, scaled so the top zone is 100. Zones are groups of connected "
                 "high-risk cells larger than 0.25 ha; the ten largest by this score are kept. "
                 "Mean and peak risk are on the 0 to 1 scale of this study area.")

# ---------------------------------------------------------------- tab: land cover
with tabs[2]:
    lc1, lc2 = st.columns(2)
    with lc1:
        st.subheader("Mapped (OpenStreetMap)")
        mc = core.mapped_land_cover(proj)
        if mc is None:
            st.info("OpenStreetMap layers are not prepared. Run prepare_osm.py once (see README).")
        else:
            st.bar_chart(mc.set_index("Class")["Share (%)"])
            st.dataframe(mc, hide_index=True)
    with lc2:
        st.subheader("Seen by the drone (AI segmentation)")
        lcs = eng.land_cover_seen()
        if lcs is None:
            st.info("No frames processed yet.")
        else:
            st.bar_chart(lcs.set_index("Class")["Share of seen area (%)"])
            st.dataframe(lcs, hide_index=True)
    st.warning("Experimental. The model was trained on low-altitude drone photos, so on a satellite-scale image it "
               "over-calls water and vegetation. Compare with the OpenStreetMap column; do not quote these numbers "
               "as measurements.")

# ---------------------------------------------------------------- tab: web map
with tabs[3]:
    try:
        import folium
        from streamlit_folium import st_folium

        south, west, north, east = proj.bounds_latlon()
        m = folium.Map(location=[clat, clon], zoom_start=16, tiles=None, control_scale=True)
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri World Imagery", name="Satellite").add_to(m)
        folium.TileLayer("OpenStreetMap", name="Street map", show=False).add_to(m)
        png = base64.b64encode(core.risk_overlay_png(proj, risk, zlab, eng)).decode()
        folium.raster_layers.ImageOverlay(
            image="data:image/png;base64," + png, bounds=[[south, west], [north, east]],
            opacity=0.85, name="Flood risk and drone water").add_to(m)
        folium.Rectangle([[south, west], [north, east]], color="#4a6cf7", weight=1, fill=False,
                         tooltip="Study area").add_to(m)
        for rank, (r, c) in enumerate(cen, start=1):
            la, lo = proj.cell_to_latlon(r, c)
            html = ('<div style="background:#141414;color:#fff;border:2px solid #fff;border-radius:50%;'
                    'width:24px;height:24px;line-height:20px;text-align:center;font-weight:bold;font-size:12px;'
                    f'margin-left:-12px;margin-top:-12px">{rank}</div>')
            folium.Marker([la, lo], tooltip=f"Zone {rank}", icon=folium.DivIcon(html=html)).add_to(m)
        folium.LayerControl().add_to(m)
        st_folium(m, height=540, width=1100, returned_objects=[])
    except ImportError:
        st.error("The web map needs two packages: pip install folium streamlit-folium")

# ---------------------------------------------------------------- tab: method and data quality
with tabs[4]:
    st.subheader("Data quality")
    m5 = proj.metrics.get("mIoU_5class")
    dem_txt = (f"About {proj.dem_shape[1]} x {proj.dem_shape[0]} cells. " if proj.dem_shape else "")
    nd = proj.n_drains()
    dq = pd.DataFrame([
        ["Terrain (DEM)", "30 m Copernicus surface model", "⚠ coarse",
         dem_txt + "Buildings, trees and bowl-shaped structures (stadium) distort flow; street-level flow is not resolved."],
        ["Drain data", f"{nd if nd is not None else '?'} drain feature(s) in OpenStreetMap", "⚠ sparse",
         "Deficit is an upper bound until drains are surveyed or detected from drone images."],
        ["Segmentation", "ONNX model, CPU" + (f" (test mIoU {m5:.2f}, 5 classes)" if m5 else ""), "⚠ experimental",
         "Trained on low-altitude drone photos. Weak on satellite-scale images, especially water."],
        ["Risk layer", "Saved flood_risk.tif (weighted sum of layers, built earlier)", "assumption",
         "Weights are assumptions, not calibrated against observed flooding."],
        ["Equity score", "not computed", "missing", "Needs population / income data."],
    ], columns=["Item", "Source", "Status", "What it means"])
    st.dataframe(dq, hide_index=True)

    st.subheader("Settings in use")
    st.dataframe(pd.DataFrame([
        ["High-risk share of area", f"{share:.1f}% (risk ≥ {thr:.3f})"],
        ["Priority score", "zone area × mean risk, top zone = 100"],
        ["Zone size / count", f"at least {core.MIN_ZONE_HA} ha, top {core.TOP_ZONES}"],
        ["No-drain distance", f"{core.NO_DRAIN_M:.0f} m"],
        ["Drone water raises risk", f"yes, weight {w_obs:.2f}" if use_obs else "no (risk map comes from the saved layer only)"],
        ["Model input", f"{core.MODEL_W} x {core.MODEL_H}, normalised: {core.NORMALIZE}"],
        ["Classes (in order)", ", ".join(core.CLASSES)],
        ["Risk grid", f"{proj.shape[1]} x {proj.shape[0]} cells of {proj.cell:.0f} m"],
    ], columns=["Setting", "Value"]), hide_index=True)

    if proj.metrics:
        st.subheader("Segmentation test results")
        per = proj.metrics.get("per_class_IoU", {})
        st.write(f"mIoU, 5 classes: **{proj.metrics.get('mIoU_5class', float('nan')):.3f}**  |  "
                 f"mIoU, 4 classes (without 'other'): **{proj.metrics.get('mIoU_4class', float('nan')):.3f}**")
        if per:
            st.dataframe(pd.DataFrame({"Class": list(per), "IoU": [round(v, 3) for v in per.values()]}),
                         hide_index=True)

    with st.expander("Check the model on sample.jpg"):
        st.write("If the colours look wrong (water painted as building, everything one colour), change CLASSES "
                 "or NORMALIZE at the top of core.py.")
        sp = proj.paths.get("sample")
        if not sp:
            st.info("Put sample.jpg in the project folder to use this check.")
        elif st.button("Run the model on sample.jpg"):
            rgb = np.array(Image.open(sp).convert("RGB"))
            mask, small = core.segment(sess, rgb)
            k1, k2 = st.columns(2)
            k1.image(small, caption="Input")
            k2.image(core.overlay_mask(small, mask), caption="Segmentation")
