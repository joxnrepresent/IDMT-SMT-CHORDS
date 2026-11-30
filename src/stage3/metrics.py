# src/metrics.py : precision, recall and F1 for the template baseline (chord types)
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("src/data/processed/labels.csv")
C = np.load("data/features.npy")[:, :12]

# leave out the test instruments
test = json.loads(next(Path(".").rglob("splits.json")).read_text(encoding="utf-8-sig"))["test"]
dev = ~df.instrument.isin(test).to_numpy()
df, C = df[dev], C[dev]

# same template guesses as the baseline
QUALITIES = {"maj":[0,4,7], "min":[0,3,7], "maj7":[0,4,7,11], "min7":[0,3,7,10],
             "dom7":[0,4,7,10], "m7b5":[0,3,6,10], "power":[0,7]}
names, T = [], []
for r in range(12):
    for q, ivs in QUALITIES.items():
        t = np.zeros(12); t[[(r + i) % 12 for i in ivs]] = 1
        T.append(t / np.linalg.norm(t)); names.append((r, q))
Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
best = np.argmax(Cn @ np.array(T).T, axis=1)
pred_root = np.array([names[b][0] for b in best])
pred_q = np.array([names[b][1] for b in best])
ok_root, ok_q = pred_root == df.root.to_numpy(), pred_q == df.quality.to_numpy()

print(f"Clips: {len(df)}")
print(f"Accuracy  root: {ok_root.mean():.3f}  type: {accuracy_score(df.quality, pred_q):.3f}  both: {(ok_root & ok_q).mean():.3f}")
print("\nChord type scores:")
print(classification_report(df.quality, pred_q, digits=3, zero_division=0))
report = classification_report(df.quality, pred_q, output_dict=True, zero_division=0)
Path("results").mkdir(exist_ok=True)
pd.DataFrame(report).T.to_csv("results/baseline_metrics.csv")
