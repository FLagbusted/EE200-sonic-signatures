"""
app.py -- Q3B: 'Zapptain America'

A small interactive Streamlit app wrapping the Q3A audio fingerprint identifier
(fingerprint.py). Two modes, exactly as required by the project spec:

  1. Single-clip mode -- upload one query clip, see the spectrogram, the
     constellation of peaks, the offset histogram, and the recognised song.
  2. Batch mode -- upload a set of query clips, get back `results.csv` with
     exactly two columns: filename, prediction.

Run locally:
    streamlit run app.py
"""

import os
import tempfile
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import fingerprint as fp

st.set_page_config(page_title="EE200 Q3 -- Sonic Signatures", layout="wide")

st.title("🎵 Sonic Signatures -- Audio Fingerprint Identifier")
st.caption("EE200: Signals, Systems and Networks -- Course Project, Q3B")

# ----------------------------------------------------------------------
# Sidebar: point at the song database folder
# ----------------------------------------------------------------------
st.sidebar.header("1. Song database")
DEFAULT_FOLDER = "EE200 Project Song Database"
song_folder = st.sidebar.text_input(
    "Song database folder (relative to this app, must be deployed alongside it)",
    value=DEFAULT_FOLDER,
)

if not os.path.isdir(song_folder):
    st.sidebar.error(f"Folder not found: '{song_folder}'")
    st.error(
        f"Song database folder **'{song_folder}'** was not found next to `app.py`. "
        f"Make sure the folder is included when you deploy this app, or correct the "
        f"path in the sidebar."
    )
    st.stop()

audio_files = fp.list_audio_files(song_folder)
if len(audio_files) == 0:
    st.sidebar.error("No audio files found in that folder.")
    st.stop()


@st.cache_resource(show_spinner="Indexing song database (one-time)...")
def get_database(folder):
    db, song_list = fp.build_database(folder, mode="pairs", verbose=False)
    return db, song_list


db, song_list = get_database(song_folder)
st.sidebar.success(f"Indexed **{len(song_list)}** songs → **{len(db)}** unique hashes.")
with st.sidebar.expander("Songs currently in the database"):
    for s in sorted(song_list):
        st.write("-", s)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Pipeline: spectrogram → peak picking → paired-peak hashes → "
    "offset-histogram matching (see `fingerprint.py`)."
)

# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def save_upload_to_tmp(uploaded_file):
    """Write an uploaded file's bytes to a NamedTemporaryFile and return its path."""
    suffix = os.path.splitext(uploaded_file.name)[1].lower() or ".wav"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getvalue())
    tmp.close()
    return tmp.name


def identify_clip(tmp_path):
    """
    Load audio from `tmp_path` and run the full fingerprint + match pipeline.
    Uses fp.load_audio (which pre-converts via ffmpeg) so any format works.
    """
    y = fp.load_audio(tmp_path, sr=fp.TARGET_SR)
    return fp.identify(db, y, mode="pairs", is_path=False)


def plot_spectrogram_only(fp_result):
    """Plot ONLY the STFT spectrogram (no peak overlay)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    times = fp_result.get("times", np.array([]))
    freqs = fp_result.get("freqs", np.array([]))
    S_db  = fp_result.get("S_db",  np.array([]))

    if S_db.ndim == 2 and S_db.size > 0:
        ax.pcolormesh(times, freqs, S_db, shading="gouraud",
                      cmap="magma", vmin=-80, vmax=0)
    ax.set_ylim(0, 3000)
    ax.set_title("Spectrogram")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    fig.tight_layout()
    return fig


def plot_constellation_only(fp_result):
    """Plot ONLY the constellation of fingerprint peaks."""
    fig, ax = plt.subplots(figsize=(6, 4))
    constellation = fp_result.get("constellation", [])

    if constellation:
        peaks_freq = [p[0] for p in constellation]
        peaks_time = [p[1] for p in constellation]
        ax.scatter(peaks_time, peaks_freq,
                   color="cyan", edgecolors="black", s=20, linewidths=0.4)

    times = fp_result.get("times", np.array([]))
    if len(times) > 0 and times[-1] > 0:
        ax.set_xlim(0, float(times[-1]))
    ax.set_ylim(0, 3000)
    ax.set_facecolor("black")
    ax.set_title("Constellation of peaks")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("frequency (Hz)")
    fig.tight_layout()
    return fig


def plot_offset_histogram(offset_histograms, top_k=5):
    ranked = sorted(
        offset_histograms.items(),
        key=lambda kv: max(kv[1].values()) if kv[1] else 0,
        reverse=True,
    )[:top_k]

    if not ranked:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.text(0.5, 0.5, "No hash matches found", ha="center", va="center")
        ax.axis("off")
        return fig

    fig, axs = plt.subplots(
        1, len(ranked), figsize=(3.5 * len(ranked), 3.2), sharey=True
    )
    if len(ranked) == 1:
        axs = [axs]
    for ax, (sid, hist) in zip(axs, ranked):
        offs   = sorted(hist.keys())
        counts = [hist[o] for o in offs]
        ax.bar(offs, counts, width=0.15, color="#4C72B0")
        ax.set_title(sid, fontsize=8)
        ax.set_xlabel("offset (s)")
        ax.tick_params(axis="x", labelsize=7)
    axs[0].set_ylabel("matching-hash count")
    fig.suptitle(
        "Offset histograms (top candidates) — "
        "the true match shows one tall, narrow spike"
    )
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# Mode selector
# ----------------------------------------------------------------------
mode = st.radio("Mode", ["Single-clip", "Batch"], horizontal=True)
st.markdown("---")

# ----------------------------------------------------------------------
# Single-clip mode
# ----------------------------------------------------------------------
if mode == "Single-clip":
    st.subheader("Single-clip identification")
    up = st.file_uploader(
        "Upload a query clip (a few seconds is enough)",
        type=["wav", "mp3", "flac", "m4a", "ogg"],
        key="single",
    )

    if up is not None:
        tmp_path = save_upload_to_tmp(up)
        result = None
        try:
            with st.spinner("Fingerprinting query and matching against the database…"):
                result = identify_clip(tmp_path)
        except Exception as exc:
            st.error(
                f"**Could not process the uploaded file.**\n\n"
                f"Error: `{type(exc).__name__}: {exc}`\n\n"
                f"Make sure the file is a valid audio clip (WAV, MP3, FLAC, M4A, OGG)."
            )
            with st.expander("Full traceback"):
                st.code(traceback.format_exc())
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

        if result is not None:
            st.audio(up)

            col1, col2 = st.columns(2)
            with col1:
                st.pyplot(plot_spectrogram_only(result["fingerprint"]))
            with col2:
                st.pyplot(plot_constellation_only(result["fingerprint"]))

            st.pyplot(plot_offset_histogram(result["offset_histograms"]))

            if result["song_id"] is not None and result["score"] >= 5:
                st.success(
                    f"🎯 **Identified as: {result['song_id']}**   "
                    f"(top spike score = {result['score']})"
                )
            elif result["song_id"] is not None and result["score"] > 0:
                st.warning(
                    f"⚠️ Best guess: **{result['song_id']}** "
                    f"(score = {result['score']}), but this score is "
                    f"very low — likely **no real match** in the database "
                    f"(e.g. pure noise, too short a clip, or a song that isn't indexed)."
                )
            else:
                st.error("No confident match found for this clip.")

            with st.expander("Full scoreboard (all candidate songs)"):
                st.json(result["scoreboard"])

# ----------------------------------------------------------------------
# Batch mode
# ----------------------------------------------------------------------
else:
    st.subheader("Batch identification")
    st.caption(
        "Upload a set of query clips. The app fingerprints each one, matches it "
        "against the database, and produces `results.csv` with columns "
        "`filename, prediction` (prediction = matched song's filename without extension)."
    )
    ups = st.file_uploader(
        "Upload multiple query clips",
        type=["wav", "mp3", "flac", "m4a", "ogg"],
        accept_multiple_files=True,
        key="batch",
    )

    if ups:
        rows = []
        progress = st.progress(0.0, text="Identifying clips…")
        errors   = []

        for i, up in enumerate(ups):
            tmp_path = save_upload_to_tmp(up)
            try:
                result = identify_clip(tmp_path)
                prediction = result["song_id"] if result["song_id"] is not None else ""
            except Exception as exc:
                prediction = ""
                errors.append(f"{up.name}: {type(exc).__name__}: {exc}")
            finally:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

            rows.append({"filename": up.name, "prediction": prediction})
            progress.progress(
                (i + 1) / len(ups),
                text=f"Identifying clips… ({i + 1}/{len(ups)})",
            )

        if errors:
            with st.expander(f"⚠️ {len(errors)} file(s) could not be processed"):
                for e in errors:
                    st.write(e)

        df = pd.DataFrame(rows, columns=["filename", "prediction"])
        st.dataframe(df)

        csv_bytes = df.to_csv(index=False).encode()
        # Write locally (useful when running locally)
        with open("results.csv", "wb") as f:
            f.write(csv_bytes)

        st.download_button(
            "Download results.csv",
            csv_bytes,
            file_name="results.csv",
            mime="text/csv",
        )
        st.success(f"results.csv written ({len(df)} rows).")
