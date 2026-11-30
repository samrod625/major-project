"""CHAT transcript parsing + label loading for ADReSS 2020 (text branch)."""
import re, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "ADReSS-IS2020-data"


def _utterances(path):
    """Yield participant utterances (joined across continuation lines)."""
    cur, speaker = [], None
    for line in Path(path).read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("*"):
            if speaker == "PAR" and cur:
                yield " ".join(cur)
            speaker = line[1:4]
            cur = [line.split(":", 1)[1].strip()] if speaker == "PAR" else []
        elif line.startswith("%") or line.startswith("@"):
            if speaker == "PAR" and cur:
                yield " ".join(cur)
            cur, speaker = [], None if line.startswith("@") else speaker
            if line.startswith("%"):
                speaker = "DEP"
        elif speaker == "PAR":
            cur.append(line.strip())
    if speaker == "PAR" and cur:
        yield " ".join(cur)


def clean_utt(u):
    u = re.sub(r"\x15\d+_\d+\x15", " ", u)           # media bullets
    u = re.sub(r"\b\d+_\d+\b", " ", u)                # timestamps
    u = re.sub(r"\S+\s*\[:\s*([^\]]+)\]", r"\1", u)   # "word [: target]" -> target
    u = re.sub(r"\[[^\]]*\]", " ", u)                 # other annotations [/] [//] [* ..] [+ ..]
    u = re.sub(r"&[-=+]?(\w+)", r"\1", u)             # &uh -> uh (keep fillers)
    u = re.sub(r"\((\w*)\)", r"\1", u)                # fallin(g) -> falling
    u = u.replace("(.)", " ").replace("(..)", " ").replace("(...)", " ")
    u = re.sub(r"[<>+/„‡”“xxx]", " ", u) if False else re.sub(r"[<>+/„‡]", " ", u)
    u = u.replace("_", " ")
    u = re.sub(r"\bx{2,3}\b", " ", u)                 # untranscribed
    u = re.sub(r"\s+([.?!,])", r"\1", u)
    return re.sub(r"\s+", " ", u).strip()


def transcript(path):
    return " ".join(t for t in (clean_utt(u) for u in _utterances(path)) if t)


def load_all():
    """Return list of dicts: id, split, label (1=AD), text, age, gender, mmse."""
    rows = []
    for grp, lab in (("cc", 0), ("cd", 1)):
        meta = {}
        for ln in (DATA / "train" / f"{grp}_meta_data.txt").read_text().splitlines()[1:]:
            p = [x.strip() for x in ln.split(";")]
            meta[p[0]] = p
        for f in sorted((DATA / "train" / "transcription" / grp).glob("*.cha")):
            p = meta.get(f.stem, [f.stem, "", "", ""])
            rows.append(dict(id=f.stem, split="train", label=lab, text=transcript(f),
                             age=p[1], gender=p[2], mmse=p[3]))
    for ln in (DATA / "labels.txt").read_text().splitlines()[1:]:
        p = [x.strip() for x in ln.split(";")]
        f = DATA / "test" / "transcription" / f"{p[0]}.cha"
        rows.append(dict(id=p[0], split="test", label=int(p[3]), text=transcript(f),
                         age=p[1], gender=p[2], mmse=p[4]))
    return rows


if __name__ == "__main__":
    rows = load_all()
    import collections
    print(collections.Counter((r["split"], r["label"]) for r in rows))
    lens = [len(r["text"].split()) for r in rows]
    print("words min/mean/max", min(lens), sum(lens) / len(lens), max(lens))
    print(rows[0]["id"], rows[0]["text"][:400])
    print(rows[60]["id"], rows[60]["text"][:400])
