"""
compress_song_db.py
--------------------
Shrinks the song database folder before you commit it to git.

WHY THIS IS SAFE: fingerprint.py resamples every input file to a fixed
11025 Hz mono rate the moment it's loaded (see fp.TARGET_SR in
fingerprint.py). The identifier never looks at the original bitrate,
sample rate, or channel count -- only at peak locations in the spectrogram
after that resampling. So re-encoding the songs to a smaller, lower-bitrate,
mono file changes NOTHING about identification accuracy; it only changes
how many megabytes you have to push to GitHub.

Typical effect: a 56-song library of full-length stereo mp3s at ~192-320 kbps
(commonly 500MB-1GB+ total) shrinks to roughly 60-120MB at 64kbps mono --
small enough to commit directly with plain git, no Git LFS needed.

USAGE (run this once, locally, before your first git commit):
    python compress_song_db.py "EE200 Project Song Database" "EE200 Project Song Database (compressed)"

Then point app.py / fingerprint.py / the notebook at the COMPRESSED folder
(simplest: after checking the output sounds/identifies fine, delete the
original folder and rename the compressed one back to
"EE200 Project Song Database" -- filenames are preserved exactly, so the
identifier's output labels don't change).

Requires: ffmpeg on PATH (same dependency the app already needs).
"""

import os
import sys
import subprocess
import shutil

AUDIO_EXTENSIONS = (".mp3", ".wav", ".flac", ".m4a", ".ogg")

# Encoding target -- tuned for "small file, fingerprinting-grade quality":
OUT_SR = 22050        # Hz (still well above what fingerprint.py needs -- it
                       # downsamples further to 11025 Hz internally anyway)
OUT_CHANNELS = 1       # mono -- fingerprinting is done on a mono mixdown anyway
OUT_BITRATE = "64k"    # mp3 CBR bitrate


def folder_size_mb(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / (1024 * 1024)


def compress_folder(in_folder, out_folder):
    if not os.path.isdir(in_folder):
        print(f"ERROR: input folder not found: {in_folder}")
        sys.exit(1)

    os.makedirs(out_folder, exist_ok=True)

    files = [f for f in sorted(os.listdir(in_folder))
              if f.lower().endswith(AUDIO_EXTENSIONS)]
    if not files:
        print(f"No audio files found in {in_folder}")
        sys.exit(1)

    print(f"Compressing {len(files)} files from '{in_folder}' -> '{out_folder}' ...")
    print(f"Settings: {OUT_SR} Hz, {OUT_CHANNELS} channel(s), {OUT_BITRATE} mp3\n")

    for i, fname in enumerate(files, 1):
        in_path = os.path.join(in_folder, fname)
        # IMPORTANT: keep the exact same base filename (without extension) --
        # that base name is the label the identifier must output, so it must
        # never change. We always write .mp3 as the (smallest) output container.
        base = os.path.splitext(fname)[0]
        out_path = os.path.join(out_folder, base + ".mp3")

        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", in_path,
            "-ar", str(OUT_SR),
            "-ac", str(OUT_CHANNELS),
            "-b:a", OUT_BITRATE,
            out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"  [{i}/{len(files)}] FAILED: {fname}\n{result.stderr}")
            continue

        in_size = os.path.getsize(in_path) / (1024 * 1024)
        out_size = os.path.getsize(out_path) / (1024 * 1024)
        print(f"  [{i}/{len(files)}] {fname:50s} {in_size:6.1f} MB -> {out_size:5.1f} MB")

    print()
    in_total = folder_size_mb(in_folder)
    out_total = folder_size_mb(out_folder)
    print(f"Original folder : {in_total:8.1f} MB")
    print(f"Compressed folder: {out_total:8.1f} MB")
    if in_total > 0:
        print(f"Reduction        : {100*(1 - out_total/in_total):5.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print('Usage: python compress_song_db.py "<input folder>" "<output folder>"')
        sys.exit(1)
    compress_folder(sys.argv[1], sys.argv[2])
