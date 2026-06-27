# Q3B — Deploying the "Sonic Signatures" identifier app

This folder contains everything needed to run and deploy the Q3B app:

```
app.py                  <- the Streamlit app (single-clip mode + batch mode)
fingerprint.py           <- shared fingerprinting engine (same logic as Q3A.ipynb)
requirements.txt         <- Python deps for Streamlit Cloud
packages.txt             <- system (apt) deps for Streamlit Cloud (ffmpeg, for mp3 decoding)
EE200 Project Song Database/   <- put the 56 real provided songs here, UNRENAMED
```

**Before doing anything else:** download the real song library from the Google
Drive link in `Q3_demo/song_database.txt`, and put all the mp3 files (with their
original names, unmodified) into a folder literally named
`EE200 Project Song Database` next to `app.py`. The app's filename‑without‑extension
of each song becomes the label your identifier outputs, so do not rename anything.

---

## 1. Run it locally first (always do this before deploying)

```bash
pip install -r requirements.txt
# you also need ffmpeg installed locally for mp3 decoding, e.g.:
#   Ubuntu/Debian: sudo apt-get install ffmpeg
#   macOS (brew):  brew install ffmpeg
#   Windows:       choco install ffmpeg   (or download a static build and add to PATH)

streamlit run app.py
```

This opens the app in your browser (usually `http://localhost:8501`). The sidebar
will index the song database once (cached after that), then:
- **Single-clip mode**: upload one query clip → see the spectrogram + constellation,
  the offset histograms for the top candidate songs, and the identified song name.
- **Batch mode**: upload several query clips → get a results table + a
  `results.csv` download with exactly the columns `filename, prediction`
  (the app also writes `results.csv` to the working directory when run locally).

I already tested this exact app (logic-for-logic identical to the file in this
folder) end-to-end in a sandboxed environment using a small synthetic song set
standing in for your real songs (no internet access there to fetch the real mp3s):
indexing worked, single-clip identification correctly named the right song with a
clear score margin, a pure-noise clip was correctly flagged as a low-confidence
non-match instead of a false positive, and batch mode correctly identified all 8/8
synthetic test clips and produced a properly-formatted `results.csv`. Once you drop
in the real `EE200 Project Song Database` folder, the exact same code path runs --
only the input audio changes.

---

## 2. Push the project to GitHub

Streamlit Community Cloud deploys directly from a GitHub repo.

```bash
cd /path/to/this/folder
git init
git add app.py fingerprint.py requirements.txt packages.txt "EE200 Project Song Database"
git commit -m "Q3B: audio fingerprint identifier app"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```

**If `git push` is slow or rejected for being too large:** mp3 folders can be
sizeable. Two options if you hit this:
- Use **Git LFS** for the audio files: `git lfs install && git lfs track "*.mp3"`,
  then re-add/commit/push. Streamlit Cloud supports Git-LFS-backed repos.
- Or re-encode the songs to a lower bitrate (e.g. 96 kbps mono) with `ffmpeg` before
  committing -- this barely affects fingerprinting accuracy (the algorithm only
  cares about peak locations, not audio fidelity) and shrinks the repo a lot:
  ```bash
  for f in "EE200 Project Song Database"/*.mp3; do
    ffmpeg -i "$f" -ar 22050 -ac 1 -b:a 96k "compressed/$(basename "$f")"
  done
  ```

Make the repo **public** (or, if private, you'll need to grant Streamlit Cloud
access during setup) so the grader's "submit a link to its source code" requirement
is satisfiable.

---

## 3. Deploy on Streamlit Community Cloud

1. Go to **https://share.streamlit.io** and sign in with your GitHub account.
2. Click **"New app"**.
3. Pick your repository, the branch (`main`), and set **Main file path** to `app.py`.
4. Click **Deploy**. Streamlit Cloud will automatically read `requirements.txt`
   (Python packages) and `packages.txt` (the `ffmpeg`/`libsndfile1` apt packages —
   required for mp3 decoding to work on the server) and build the environment.
5. First boot takes a minute or two while it installs `librosa`'s dependencies and
   indexes your song database the first time anyone opens the app (cached after
   that thanks to `@st.cache_resource`).
6. Once it's live, you'll get a URL like
   `https://<your-app-name>.streamlit.app` — **open it and manually test both
   modes** (upload one query clip in Single-clip mode; upload several in Batch
   mode and download `results.csv`) before submitting, exactly as the grader will.

---

## 4. What to put in your PDF submission for Q3 (B)

Per the appendix's submission requirements, include in the PDF:
- The **live app URL** (`https://<your-app-name>.streamlit.app`).
- A **link to the source code** (your GitHub repo URL).
- Make sure the **app still works when you open the link fresh** right before
  submitting — a broken link scores 0 on this part, so re-check it.

---

## 5. Common pitfalls checklist

- [ ] Folder is literally named `EE200 Project Song Database` (with that exact
      spacing/capitalization) and sits in the **same repo**, next to `app.py`.
- [ ] No songs were renamed — the filename-without-extension is the label your
      app must output.
- [ ] `packages.txt` is present in the repo root (NOT inside a subfolder) —
      Streamlit Cloud only reads it from the repo root.
- [ ] Repo is public, or Streamlit Cloud has been granted access if private.
- [ ] You tested the **live** (deployed) URL yourself in both modes, not just
      `localhost`, right before submitting.
