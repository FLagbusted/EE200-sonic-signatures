"""
Generates a small set of synthetic 'songs' (distinct melodic sequences of
sinusoids + harmonics + light percussion-like noise bursts) purely so the
fingerprinting pipeline can be executed and verified end-to-end in this
sandbox, where the real provided song database (mp3s) is not available.

These are NOT used for the actual submission -- when you run the notebook /
app on your machine, point SONG_FOLDER at your real
'EE200 Project Song Database' folder instead.
"""
import os
import numpy as np
import soundfile as sf

SR = 22050
OUT_DIR = "demo_synthetic_songs"
QUERY_DIR = "demo_synthetic_queries"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(QUERY_DIR, exist_ok=True)

# Simple note -> frequency (Hz) table (A4 = 440 Hz equal temperament)
NOTE_FREQS = {
    'C4': 261.63, 'D4': 293.66, 'E4': 329.63, 'F4': 349.23, 'G4': 392.00,
    'A4': 440.00, 'B4': 493.88, 'C5': 523.25, 'D5': 587.33, 'E5': 659.25,
    'F5': 698.46, 'G5': 783.99, 'A5': 880.00,
}

rng = np.random.default_rng(42)


def synth_note(freq, duration, sr=SR, n_harmonics=4, vibrato=0.0):
    n = int(duration * sr)
    t = np.arange(n) / sr
    if vibrato > 0:
        freq = freq * (1 + vibrato * np.sin(2 * np.pi * 5 * t))
    sig = np.zeros(n)
    for k in range(1, n_harmonics + 1):
        sig += (1.0 / k) * np.sin(2 * np.pi * freq * k * t)
    # simple ADSR-ish envelope
    env = np.ones(n)
    a = int(0.05 * sr)
    r = int(0.1 * sr)
    env[:a] = np.linspace(0, 1, a)
    env[-r:] = np.linspace(1, 0, r)
    return sig * env


def make_song(name, melody, note_dur=0.35, sr=SR):
    """melody: list of note names (strings) or None for a short silence/rest."""
    pieces = []
    for note in melody:
        if note is None:
            pieces.append(np.zeros(int(note_dur * sr)))
        else:
            pieces.append(synth_note(NOTE_FREQS[note], note_dur, sr=sr, vibrato=0.01))
    y = np.concatenate(pieces)
    y = y / (np.max(np.abs(y)) + 1e-9) * 0.9
    path = os.path.join(OUT_DIR, f"{name}.wav")
    sf.write(path, y, sr)
    return path, y


# 8 distinct synthetic "songs" (melodies), each looped a few times to get
# a reasonably long clip (~15-20 s) like a real song.
melodies = {
    "Sunrise_Sonata":      ['C4','E4','G4','C5','G4','E4', None, 'D4','F4','A4'],
    "Midnight_Drive":      ['A4','G4','F4','D4', None, 'A4','C5','B4','G4'],
    "Quantum_Lullaby":     ['E4','E4','G4','F4','D4', None, 'C4','D4','E4'],
    "Velvet_Skyline":      ['G4','B4','D5','B4','G4', None, 'A4','C5','E5'],
    "Electric_Meadow":     ['D4','F4','A4','D5','A4','F4', None, 'C4','E4'],
    "Paper_Boats":         ['F4','A4','C5','A4','F4', None, 'G4','B4','D5'],
    "Hollow_Avenue":       ['B4','D5','F5','D5','B4', None, 'A4','C5','E5'],
    "Glass_Horizon":       ['C5','A4','F4','D4','C4', None, 'E4','G4','B4'],
}

song_paths = {}
for name, mel in melodies.items():
    looped = mel * 6   # repeat melody several times -> longer "song"
    path, y = make_song(name, looped)
    song_paths[name] = path
    print(f"Wrote {path}  ({len(y)/SR:.1f} s)")

print("\nDone generating synthetic demo songs.")
