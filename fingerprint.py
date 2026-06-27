"""
fingerprint.py
----------------
Core audio-fingerprinting ("Shazam-style") engine shared by:
  - Q3A_Sonic_Signatures.ipynb   (experiments / report)
  - app.py                       (Q3B Streamlit app)

Pipeline
========
1. load + resample audio to a common, low sample rate (most identifying
   information for this task lives well below the Nyquist rate of a full
   44.1 kHz signal, and a lower rate makes everything faster).
2. STFT -> spectrogram (magnitude, in dB).
3. Local-maxima peak-picking on the spectrogram -> a sparse "constellation"
   of (time, frequency) points.
4. Combinatorial hashing: pair each anchor peak with a handful of nearby
   peaks in a "target zone" -> hash = (f1, f2, delta_t), value = (song_id, t1).
5. Database = dict: hash -> list[(song_id, t1)].
6. Matching a query: fingerprint it the same way, look up every hash in the
   DB, and for each song accumulate a histogram of (t1_db - t1_query)
   offsets. A true match produces one tall spike in its offset histogram;
   wrong songs produce a flat, scattered histogram.
"""

import os
import glob
import hashlib
from collections import defaultdict

import numpy as np
import librosa
from scipy.ndimage import maximum_filter, generate_binary_structure, binary_erosion


# ----------------------------------------------------------------------
# 1. Audio loading
# ----------------------------------------------------------------------
TARGET_SR = 11025          # Hz -- common, deliberately-reduced rate for all audio


def load_audio(path, sr=TARGET_SR, offset=0.0, duration=None):
    """Load an audio file (any format librosa/ffmpeg can read), mono, resampled to sr."""
    y, _ = librosa.load(path, sr=sr, mono=True, offset=offset, duration=duration)
    return y


# ----------------------------------------------------------------------
# 2. Spectrogram (STFT magnitude, dB)
# ----------------------------------------------------------------------
def spectrogram_db(y, sr=TARGET_SR, n_fft=2048, hop_length=512):
    """Return (freqs, times, S_db) -- the STFT magnitude spectrogram in dB."""
    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window='hann')
    S_mag = np.abs(S)
    S_db = librosa.amplitude_to_db(S_mag, ref=np.max)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(S_db.shape[1]), sr=sr, hop_length=hop_length)
    return freqs, times, S_db


# ----------------------------------------------------------------------
# 3. Peak picking -> constellation map
# ----------------------------------------------------------------------
def find_peaks(S_db, amp_min_db=-45, neighborhood_freq=10, neighborhood_time=10):
    """
    Local-maxima peak picking on a dB spectrogram.

    A bin is kept if it is the maximum value within a (neighborhood_freq x
    neighborhood_time) rectangular window centred on it, AND its level is
    above amp_min_db (rejects peaks that are just quiet noise-floor wobble).

    Returns: list of (freq_bin_idx, time_frame_idx) peak locations.
    """
    struct = np.ones((neighborhood_freq, neighborhood_time), dtype=bool)
    local_max = maximum_filter(S_db, footprint=struct) == S_db
    above_floor = S_db > amp_min_db
    peak_mask = local_max & above_floor

    freq_idx, time_idx = np.nonzero(peak_mask)
    peaks = list(zip(freq_idx, time_idx))
    return peaks


def peaks_to_constellation(peaks, freqs, times):
    """Convert (freq_bin, time_frame) index pairs to (freq_Hz, time_s)."""
    return [(freqs[f], times[t]) for f, t in peaks]


# ----------------------------------------------------------------------
# 4. Combinatorial hashing of peak pairs
# ----------------------------------------------------------------------
# "Target zone" parameters: for an anchor peak at time t1, pair it with peaks
# that occur shortly afterwards (causal -> consistent ordering) within a
# bounded time gap and bounded fan-out (limits hash explosion / false hits).
FAN_OUT = 5            # max peaks paired with each anchor
MIN_DT = 0.0           # s
MAX_DT = 2.0           # s


def _hash_pair(f1, f2, dt, t_bin=0.01):
    """Quantize and hash a (f1, f2, dt) peak-pair into a compact integer hash."""
    f1q = int(round(f1))
    f2q = int(round(f2))
    dtq = int(round(dt / t_bin))
    key = f"{f1q}|{f2q}|{dtq}"
    return hashlib.md5(key.encode()).hexdigest()[:16]


def generate_hashes(constellation, fan_out=FAN_OUT, min_dt=MIN_DT, max_dt=MAX_DT):
    """
    constellation: list of (freq_Hz, time_s) peaks, NOT necessarily sorted.
    Returns: list of (hash, t1) -- t1 is the anchor peak's time (s).
    """
    pts = sorted(constellation, key=lambda p: p[1])   # sort by time
    n = len(pts)
    hashes = []
    for i in range(n):
        f1, t1 = pts[i]
        count = 0
        for j in range(i + 1, n):
            f2, t2 = pts[j]
            dt = t2 - t1
            if dt < min_dt:
                continue
            if dt > max_dt:
                break
            hashes.append((_hash_pair(f1, f2, dt), t1))
            count += 1
            if count >= fan_out:
                break
    return hashes


def generate_single_peak_hashes(constellation, f_bin=1.0):
    """
    Baseline / ablation: hash EACH peak on its own (frequency only, no pairing).
    Returns: list of (hash, t1) just like generate_hashes(), for direct comparison.
    """
    hashes = []
    for f, t in constellation:
        fq = int(round(f / f_bin) * f_bin)
        h = hashlib.md5(f"single|{fq}".encode()).hexdigest()[:16]
        hashes.append((h, t))
    return hashes


# ----------------------------------------------------------------------
# 5. Fingerprinting a clip end-to-end
# ----------------------------------------------------------------------
def fingerprint_audio(y, sr=TARGET_SR, n_fft=2048, hop_length=512,
                       amp_min_db=-45, neighborhood_freq=10, neighborhood_time=10,
                       mode='pairs'):
    """Run the full pipeline on a loaded waveform `y`. mode: 'pairs' or 'single'."""
    freqs, times, S_db = spectrogram_db(y, sr=sr, n_fft=n_fft, hop_length=hop_length)
    peaks = find_peaks(S_db, amp_min_db=amp_min_db,
                        neighborhood_freq=neighborhood_freq, neighborhood_time=neighborhood_time)
    constellation = peaks_to_constellation(peaks, freqs, times)
    if mode == 'pairs':
        hashes = generate_hashes(constellation)
    elif mode == 'single':
        hashes = generate_single_peak_hashes(constellation)
    else:
        raise ValueError("mode must be 'pairs' or 'single'")
    return {
        'freqs': freqs, 'times': times, 'S_db': S_db,
        'constellation': constellation, 'hashes': hashes,
    }


def fingerprint_file(path, sr=TARGET_SR, **kwargs):
    y = load_audio(path, sr=sr)
    return fingerprint_audio(y, sr=sr, **kwargs)


# ----------------------------------------------------------------------
# 6. Database build + matching
# ----------------------------------------------------------------------
AUDIO_EXTENSIONS = ('*.mp3', '*.wav', '*.flac', '*.m4a', '*.ogg')


def list_audio_files(folder):
    files = []
    for ext in AUDIO_EXTENSIONS:
        files.extend(glob.glob(os.path.join(folder, ext)))
    return sorted(files)


def song_id_from_path(path):
    """The label the identifier must output: filename WITHOUT extension."""
    return os.path.splitext(os.path.basename(path))[0]


def build_database(folder, mode='pairs', verbose=True, **fp_kwargs):
    """
    Index every audio file in `folder`.
    Returns: db (dict: hash -> list[(song_id, t1)]), song_list (list of song_ids)
    """
    db = defaultdict(list)
    song_list = []
    files = list_audio_files(folder)
    if verbose:
        print(f"Indexing {len(files)} songs from '{folder}' ...")

    for path in files:
        sid = song_id_from_path(path)
        song_list.append(sid)
        fp = fingerprint_file(path, mode=mode, **fp_kwargs)
        for h, t1 in fp['hashes']:
            db[h].append((sid, t1))
        if verbose:
            print(f"  + {sid:40s} {len(fp['hashes']):6d} hashes, "
                  f"{len(fp['constellation']):5d} peaks")

    if verbose:
        print(f"Database built: {len(db)} unique hashes across {len(song_list)} songs.")
    return dict(db), song_list


def match_query(db, query_hashes):
    """
    For each (hash, t1_query) in query_hashes, look up matching DB entries and
    accumulate, per song, a histogram of offsets (t1_db - t1_query) rounded to
    a coarse time bin. A true match produces one dominant offset bin.

    Returns: offset_histograms : dict[song_id] -> dict[offset_bin] -> count
    """
    offset_histograms = defaultdict(lambda: defaultdict(int))
    OFFSET_BIN = 0.2  # seconds -- coarse binning absorbs small timing jitter

    for h, t1_query in query_hashes:
        if h not in db:
            continue
        for sid, t1_db in db[h]:
            offset = round((t1_db - t1_query) / OFFSET_BIN) * OFFSET_BIN
            offset_histograms[sid][offset] += 1

    return {sid: dict(hist) for sid, hist in offset_histograms.items()}


def best_match(offset_histograms):
    """
    Pick the song whose offset histogram has the single tallest spike.
    Returns: (best_song_id_or_None, best_score, scoreboard)
        scoreboard: dict[song_id] -> top spike count, sorted descending.
    """
    if not offset_histograms:
        return None, 0, {}

    scoreboard = {sid: max(hist.values()) for sid, hist in offset_histograms.items()}
    ranked = dict(sorted(scoreboard.items(), key=lambda kv: kv[1], reverse=True))
    best_sid = next(iter(ranked))
    best_score = ranked[best_sid]
    return best_sid, best_score, ranked


def identify(db, query_path_or_audio, sr=TARGET_SR, mode='pairs', is_path=True, **fp_kwargs):
    """Convenience wrapper: fingerprint a query (file path or waveform) and match it."""
    if is_path:
        fp = fingerprint_file(query_path_or_audio, sr=sr, mode=mode, **fp_kwargs)
    else:
        fp = fingerprint_audio(query_path_or_audio, sr=sr, mode=mode, **fp_kwargs)
    hists = match_query(db, fp['hashes'])
    sid, score, scoreboard = best_match(hists)
    return {
        'song_id': sid, 'score': score, 'scoreboard': scoreboard,
        'offset_histograms': hists, 'fingerprint': fp,
    }
