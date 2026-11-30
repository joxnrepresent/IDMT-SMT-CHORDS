# src/stage3.py : all of Stage 3 in one file
# run from the main project folder:  py src/stage3.py
import json
from pathlib import Path
import numpy as np, pandas as pd, librosa, soundfile as sf, matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay


# ---------- Features and constants ----------
# Settings: sample rate, and how much of the start of each clip to skip
SR, ATTACK_S = 16000, 0.10           # set ATTACK_S from Stage 1
N_FFT, HOP = 8192, 2048              # 8,192 points at 16 kHz = 1.95 Hz per bin
# Work out which note each FFT frequency bin is closest to
f = np.fft.rfftfreq(N_FFT, 1 / SR)
midi = 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0)
pc = np.round(midi).astype(int) % 12              # pitch class of every FFT bin, C = 0
# Frequency ranges used for chroma (MAIN) and bass chroma (BASS)
MAIN = (f >= 55) & (f <= 5000)                    # A1 to about D#8
BASS = (f >= 40) & (f <= 250)                     # about E1 to B3
# Window that fades the edges of each frame before the FFT
WIN = np.hanning(N_FFT)

# Find the energy at each frequency, averaged over short overlapping frames
def power_spectrum(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP] * WIN
    return (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(axis=0)   # average over frames

# Turn one clip into 24 numbers that describe its notes
def features(clip):
    """2 s of audio at 16 kHz -> 24 numbers: chroma (12), then bass chroma (12)."""
    # Skip the start of the clip
    x = clip[int(ATTACK_S * SR):].astype(np.float64)
    P = power_spectrum(x)
    # Add up the energy for each of the 12 notes, ignoring octave
    chroma = np.bincount(pc[MAIN], weights=P[MAIN], minlength=12)
    bass = np.bincount(pc[BASS], weights=P[BASS], minlength=12)
    # Divide by the total so loud and quiet clips can be compared
    total = chroma.sum() + 1e-12
    return np.concatenate([chroma / total, bass / total])   # same divisor keeps "how much bass"


# Note numbers (C = 0), chord types as semitones above the root, and note names
ROOTS = {"C":0,"C#":1,"Db":1,"D":2,"D#":3,"Eb":3,"E":4,"F":5,"F#":6,"Gb":6,
         "G":7,"G#":8,"Ab":8,"A":9,"A#":10,"Bb":10,"B":11}
QUALITIES = {"maj":[0,4,7], "min":[0,3,7], "maj7":[0,4,7,11], "min7":[0,3,7,10],
             "dom7":[0,4,7,10], "m7b5":[0,3,6,10], "power":[0,7]}      # keys must match labels.csv
PC = ["C","C#","D","Eb","E","F","F#","G","Ab","A","Bb","B"]


# ---------- 1. Make clips ----------
# Cut the 2-second chord clips out of the audio files
def make_clips():
    # Folder holding the dataset audio (change this on another computer)
    AUDIO = Path.home() / "Downloads" / "IDMT-SMT-CHORDS" / "IDMT-SMT-CHORDS"

    labels = pd.read_csv("src/data/processed/labels.csv").reset_index(drop=True)
    wavs = {p.name: p for p in AUDIO.rglob("*.wav")}

    # stop early if any file named in labels.csv cannot be found
    missing = [s for s in labels.source_file.unique() if Path(s).name not in wavs]
    if missing:
        raise SystemExit(f"Could not find these audio files: {missing}")

    # One row per label, in the same order as labels.csv
    clips = np.zeros((len(labels), 2 * SR), dtype=np.float16)

    # Load each file once at 16 kHz, then slice out its chords
    for src, rows in labels.groupby("source_file"):
        print("Loading", src, flush=True)
        y, _ = librosa.load(wavs[Path(src).name], sr=SR, mono=True)   # resample once per file
        for i, r in rows.iterrows():
            a = int(round(r.start_s * SR))
            seg = y[a : a + 2 * SR]
            clips[i, : len(seg)] = seg

    Path("data").mkdir(exist_ok=True)
    np.save("data/clips_16k.npy", clips)                # row i = labels.csv row i

    # Count completely silent clips as a sanity check
    silent = int((np.abs(clips).max(axis=1) == 0).sum())
    print("Done. Shape:", clips.shape, "| completely silent clips:", silent)


# ---------- 2. Make features ----------
# Calculate the 24 features for every clip and save them
def make_features():
    clips = np.load("data/clips_16k.npy").astype(np.float32)
    np.save("data/features.npy", np.array([features(c) for c in clips]))
    print("Saved data/features.npy")


# ---------- 3. Check features against librosa ----------
# Compare our chroma with librosa on 5 random clips (1 = perfect correlation)
def check_features():
    clips = np.load("data/clips_16k.npy").astype(np.float32)
    for i in np.random.default_rng(0).choice(len(clips), 5, replace=False):
        ref = librosa.feature.chroma_stft(y=clips[i][int(ATTACK_S*SR):], sr=SR, n_fft=8192,
                                          hop_length=2048, tuning=0).mean(axis=1)
        print(i, np.corrcoef(features(clips[i])[:12], ref)[0, 1])


# ---------- 4. Baseline ----------
# Guess chords by template matching (no machine learning)
def baseline():
    df = pd.read_csv("src/data/processed/labels.csv")
    C = np.load("data/features.npy")[:, :12]
    assert len(df) == len(C), "labels.csv and features.npy have different numbers of rows"

    # leave out the 3 test instruments until Stage 5
    found = list(Path(".").rglob("splits.json"))
    if len(found) != 1:
        raise SystemExit(f"Expected one splits.json, found: {found}")
    test = json.loads(found[0].read_text(encoding="utf-8-sig"))["test"]
    unknown = set(test) - set(df.instrument)
    if unknown:
        raise SystemExit(f"Not in labels.csv: {unknown}\nlabels.csv has: {sorted(df.instrument.unique())}")
    # Keep only the instruments that are not saved for testing
    dev = ~df.instrument.isin(test).to_numpy()
    df, C = df[dev].reset_index(drop=True), C[dev]
    print(f"Using {len(df)} clips from {df.instrument.nunique()} instruments")
    Path("results").mkdir(exist_ok=True)

    # Fig 3: average chroma of each type, with every clip moved to C
    root_idx = df.root.to_numpy(dtype=int)                  # labels.csv stores roots as 0-11, C = 0
    assert set(df.quality) == set(QUALITIES), f"type names differ: {sorted(set(df.quality))}"
    # Shift each chroma so its labelled root is C, then average by chord type
    rot = np.array([np.roll(c, -r) for c, r in zip(C, root_idx)])
    fig, axes = plt.subplots(1, 7, figsize=(21, 3), sharey=True)
    for ax, q in zip(axes, QUALITIES):
        ax.bar(PC, rot[(df.quality == q).to_numpy()].mean(axis=0)); ax.set_title(f"C:{q}")
    plt.tight_layout(); plt.savefig("results/fig3_avg_chroma.png", dpi=150); plt.close()

    # Build 84 templates: 1 for each note in the chord, 0 for the others
    names, T = [], []
    for r in range(12):
        for q, ivs in QUALITIES.items():
            t = np.zeros(12); t[[(r + i) % 12 for i in ivs]] = 1
            T.append(t / np.linalg.norm(t)); names.append((r, q))
    T = np.array(T)                                                   # 84 x 12
    # Pick the template with the highest cosine similarity to each clip
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
    best = np.argmax(Cn @ T.T, axis=1)                                # cosine similarity
    pred_root = np.array([names[b][0] for b in best])
    pred_q = np.array([names[b][1] for b in best])

    # Score the root, the chord type, and both together
    ok_root, ok_q = pred_root == root_idx, pred_q == df.quality.to_numpy()
    scores = pd.DataFrame([dict(root=ok_root.mean(), type=ok_q.mean(), both=(ok_root & ok_q).mean())])
    scores.to_csv("results/baseline_scores.csv", index=False)
    print(scores.round(3).to_string(index=False))

    # Fig 4: true type against guessed type
    # Each row shows how clips of one true type were guessed
    ConfusionMatrixDisplay.from_predictions(df.quality, pred_q, normalize="true", values_format=".2f")
    plt.tight_layout(); plt.savefig("results/fig4_baseline_confusion.png", dpi=150); plt.close()

    # Count the most common wrong guesses
    true_lab = [f"{PC[r]}:{q}" for r, q in zip(root_idx, df.quality)]
    pred_lab = [f"{PC[r]}:{q}" for r, q in zip(pred_root, pred_q)]
    top = pd.DataFrame({"true": true_lab, "pred": pred_lab}).query("true != pred").value_counts().head(5)
    top.to_csv("results/baseline_top_mistakes.csv")
    print("\nTop 5 mistakes:")
    print(top.to_string())


# ---------- 5. Check guitar power chords ----------
# Check which power chord each non-test guitar power clip looks most like
def check_power():
    d = pd.read_csv("src/data/processed/labels.csv")
    X = np.load("data/features.npy")[:, :12]
    test = json.loads(next(Path(".").rglob("splits.json")).read_text(encoding="utf-8-sig"))["test"]
    keep = ((d.quality == "power") & (d.family == "guitar") & ~d.instrument.isin(test)).to_numpy()
    p, X = d[keep].copy(), X[keep]

    # Pick the root with the most energy on that root plus its fifth
    looks = np.argmax([X[:, r] + X[:, (r + 7) % 12] for r in range(12)], axis=0)
    p["semitones_above_label"] = (looks - p.root.to_numpy()) % 12
    p["looks_like"] = [PC[r] for r in looks]

    print("Number of clips at each distance from the label (0 = matches):")
    print(pd.crosstab(p.instrument, p.semitones_above_label).to_string())
    first = p[p.instrument == p.instrument.iloc[0]]
    print("\nEvery power clip for", first.instrument.iloc[0])
    print(first[["start_s", "original_label", "looks_like", "semitones_above_label"]].to_string(index=False))


# ---------- 6. Export mistake examples ----------
# Save example clips of the top 5 baseline mistakes for listening
def export_mistakes():
    df = pd.read_csv("src/data/processed/labels.csv")
    C = np.load("data/features.npy")[:, :12]
    clips = np.load("data/clips_16k.npy", mmap_mode="r")
    test = json.loads(next(Path(".").rglob("splits.json")).read_text(encoding="utf-8-sig"))["test"]
    dev = ~df.instrument.isin(test).to_numpy()

    # Repeat the baseline guesses so mistakes can be matched to clips
    names, T = [], []
    for r in range(12):
        for q, ivs in QUALITIES.items():
            t = np.zeros(12); t[[(r + i) % 12 for i in ivs]] = 1
            T.append(t / np.linalg.norm(t)); names.append(f"{PC[r]}:{q}")
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
    df["pred"] = np.array(names)[np.argmax(Cn @ np.array(T).T, axis=1)]
    df["true"] = [f"{PC[int(r)]}:{q}" for r, q in zip(df.root, df.quality)]

    top = df[dev & (df.true != df.pred).to_numpy()][["true", "pred"]].value_counts().head(5)
    out = Path("results/listen"); out.mkdir(parents=True, exist_ok=True)
    # A fixed seed picks the same examples if the data has not changed
    rng, rows = np.random.default_rng(0), []

    for n, (true, pred) in enumerate(top.index, 1):
        wrong = df[dev & ((df.true == true) & (df.pred == pred)).to_numpy()]
        # Choose up to 2 clips for each mistake, from different instruments
        picks = wrong.iloc[rng.permutation(len(wrong))].drop_duplicates("instrument").head(2)
        for k, (i, row) in enumerate(picks.iterrows(), 1):
            name = f"mistake{n}_clip{k}.wav"
            sf.write(out / name, clips[i].astype(np.float32), SR)
            r = int(row.root)
            rows.append(dict(file=name, true=true, guessed=pred, instrument=row.instrument,
                             root=round(float(C[i, r]), 2), third=round(float(C[i, (r + 4) % 12]), 2),
                             fifth=round(float(C[i, (r + 7) % 12]), 2), what_i_heard=""))

    table = pd.DataFrame(rows)
    # Keep any listening notes that have already been saved
    if (out / "notes.csv").exists():                   # never wipe listening notes
        print("notes.csv already exists, so it was left unchanged")
    else:
        table.to_csv(out / "notes.csv", index=False)
    print(table.drop(columns="what_i_heard").to_string(index=False))


# Run all the steps in order
if __name__ == "__main__":
    for step in (make_clips, make_features, check_features, baseline, check_power, export_mistakes):
        print(f"\n=== {step.__name__} ===", flush=True)
        step()
