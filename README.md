# Sonic Signatures 🎵 — Audio Fingerprint Identifier

A small Shazam-style song identifier built for the **EE200: Signals, Systems and
Networks** course project at IIT Kanpur. Upload a few seconds of a song, and it
tells you what it is — without ever comparing raw audio waveforms.

**Live app:** `https://ee200-sonic-signatures-7sj9gv7rhzkcel4cec7pmu.streamlit.app`

---

## How it works

The whole identifier is one pipeline, in plain signals-and-systems terms:

1. **Spectrogram.** Slide a short window along the audio and take the DFT of
   each slice — frequency content as a function of time, instead of a single
   FFT that tells you *what* frequencies exist but not *when*.
2. **Constellation map.** Keep only the local maxima ("peaks") of the
   spectrogram that stand out from their surroundings — a sparse set of
   (time, frequency) points that is robust to a lot of background noise/chatter.
3. **Hashing.** Pair each peak with a few nearby peaks shortly after it,
   and hash the triple `(f1, f2, Δt)`. Two unrelated songs are very unlikely to
   produce the same `(f1, f2, Δt)` by coincidence — this is what makes the
   fingerprint specific rather than just "songs with similar pitches."
4. **Matching.** Fingerprint a query the same way, look up every one of its
   hashes in the database, and accumulate a histogram of time offsets per
   candidate song. A true match lines every hash up at one consistent offset;
   a wrong song only gets scattered, random matches.

See `Q3A_Sonic_Signatures.ipynb` for the full derivation, experiments (window-length
trade-offs, single-peak vs. paired-hash matching, noise and pitch-shift robustness),
and discussion.

## Repo structure

```
app.py                          Streamlit app -- single-clip mode + batch mode
fingerprint.py                  Core fingerprinting engine (spectrogram, peak
                                 picking, hashing, database, matching) -- shared
                                 by the app and the analysis notebook
Q3A_Sonic_Signatures.ipynb       Write-up: theory, experiments, robustness tests
make_synthetic_songs.py         Generates a small synthetic song set for local
                                 testing without needing the real song library
compress_song_db.py             Shrinks a song folder before committing it to
                                 git (see "Song database size" below)
requirements.txt                Python dependencies
packages.txt                    System (apt) dependencies for Streamlit Cloud
                                 -- ffmpeg, needed to decode mp3
EE200 Project Song Database/    The indexed song library (mp3s)
```

## Running it locally

```bash
pip install -r requirements.txt
# ffmpeg must also be installed and on PATH (mp3 decoding):
#   Windows:        choco install ffmpeg     (or winget install ffmpeg)
#   macOS:           brew install ffmpeg
#   Ubuntu/Debian:   sudo apt-get install ffmpeg

streamlit run app.py
```

Open the URL Streamlit prints (typically `http://localhost:8501`).

- **Single-clip mode** — upload one query clip and see the spectrogram, the
  constellation of peaks, the offset histogram, and the identified song.
- **Batch mode** — upload several query clips at once and download
  `results.csv` (`filename, prediction` columns).

## Song database size

A library of full-length songs adds up fast (a 56-song mp3 library at typical
streaming bitrates is commonly 500MB-1GB+), which is unpleasant to push to git
and can slow down a free-tier cloud deployment. Since the identifier resamples
every input to a fixed, fairly low rate on load (`fingerprint.py`'s
`TARGET_SR`), the *original* audio quality of the database is irrelevant to
accuracy — only the locations of spectral peaks matter. `compress_song_db.py`
re-encodes the whole folder to a small mono mp3 at a fixed low bitrate
(typically an 80-90%+ size reduction) with **zero loss in identification
accuracy** and **unchanged filenames** (the label the identifier outputs is
always the filename without its extension). See that script's docstring for
usage.

## Tech stack

`librosa` / `scipy` for audio + signal processing, `numpy` for the
constellation/hashing logic, `matplotlib` for the plots, `streamlit` for the
UI.

## Course context

Built for Dr. Tushar Sandhan's EE200 course project (Q3: "Sonic Signatures" /
"Zapptain America"), Department of Electrical Engineering, IIT Kanpur.
