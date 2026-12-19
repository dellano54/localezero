"""Assemble, validate and deduplicate the LocaleZero V5 training dataset.

V5 = V4 (5,888 rows) + Adaption-invented IFMT-style rows downloaded to
data/adaption/*.jsonl.  Rows are normalised to {prompt, completion}, filtered
for structural validity, deduplicated, and screened for leakage against the
held-out benchmark sets.

Usage:
    python scripts/build_v5.py [--out data/LocaleZero-v5-ifmt.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import pathlib
import re
import sys
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
ADAPTION_DIR = DATA / "adaption"

DEVANAGARI = re.compile(r"[\u0900-\u097F]")
PLACEHOLDER = re.compile(r"(?<!\$)\{[A-Za-z_][A-Za-z0-9_]*\}")
HTML_TAG = re.compile(r"</?[A-Za-z][^<>]*>")
REFUSAL = re.compile(
    r"^(i'?m sorry|i cannot|i can't|as an ai|here is the translation|here's the translation|"
    r"sure[,!]|certainly[,!]|translation\s*:)",
    re.I,
)
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
LANG_WORDS = {
    "hindi", "spanish", "english", "german", "french", "japanese", "korean", "chinese", "arabic",
    "portuguese", "italian", "russian", "urdu", "turkish", "vietnamese", "thai", "indonesian",
    "dutch", "polish", "ukrainian", "persian", "farsi", "hebrew", "greek", "czech", "romanian",
    "swedish", "norwegian", "danish", "finnish", "bengali", "tamil", "telugu", "marathi", "punjabi",
    "gujarati", "malayalam", "kannada", "swahili", "tagalog", "malay", "catalan", "basque",
    "galician", "serbian", "croatian", "bulgarian", "hungarian", "slovak", "slovenian", "estonian",
    "latvian", "lithuanian", "icelandic", "irish", "welsh", "nepali", "sinhala", "burmese", "khmer",
    "lao", "mongolian", "kazakh", "uzbek", "azerbaijani", "georgian", "armenian", "amharic", "yoruba",
    "hausa", "zulu", "afrikaans",
}
_LANG_ALT = "|".join(sorted(LANG_WORDS, key=len, reverse=True))


def norm_space(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip()


def target_language(prompt: str) -> str | None:
    low = prompt.casefold()
    # Explicit target patterns first, so "from Spanish to Korean" is not read as Spanish target.
    patterns = [
        rf"\bfrom\s+(?:[a-z]+\s+)?(?:{_LANG_ALT})\s+(?:to|into)\s+({_LANG_ALT})\b",
        rf"\b(?:into|to)\s+(?:[a-z]+\s+){{0,2}}({_LANG_ALT})\b",
        rf"\b(?:translate|localize)\b[^.\n]{{0,160}}?\b({_LANG_ALT})\b",
    ]
    for pat in patterns:
        m = re.search(pat, low)
        if m:
            cand = m.group(1)
            if cand == "hindi":
                return "hindi"
            if cand == "spanish":
                return "spanish"
            return "other"
    hi = bool(re.search(r"\b(hindi|हिंदी|हिन्दी)\b", low))
    es = bool(re.search(r"\b(spanish|español|espanol)\b", low))
    if hi and not es:
        return "hindi"
    if es and not hi:
        return "spanish"
    return None


def load_rows(path: pathlib.Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        prompt = r.get("enhanced_prompt") or r.get("original_prompt") or r.get("prompt")
        completion = r.get("enhanced_completion") or r.get("original_completion") or r.get("completion")
        if prompt is None or completion is None:
            continue
        rows.append({"prompt": str(prompt), "completion": str(completion)})
    return rows


def validate(prompt: str, completion: str) -> str | None:
    p = prompt.strip()
    c = completion.strip()
    if len(p) < 20:
        return "prompt_too_short"
    if len(p) > 8000:
        return "prompt_too_long"
    if len(c) < 2:
        return "completion_too_short"
    if len(c) > 5000:
        return "completion_too_long"
    if REFUSAL.search(c):
        return "meta_or_refusal"
    if "```" in c and "```" not in p and not re.search(r"code block|markdown fence", p, re.I):
        return "meta_or_refusal"
    if "\ufffd" in c:
        return "encoding_corruption"
    # Placeholder / variable preservation when the prompt carries explicit placeholders.
    prompt_tokens = set(PLACEHOLDER.findall(p))
    if 0 < len(prompt_tokens) <= 4 and re.search(
        r"\b(preserve|keep|retain|maintain|unchanged|exact|do not translate|placeholder|variable)\b", p, re.I
    ):
        missing = [t for t in prompt_tokens if t not in c]
        if missing:
            return "placeholder_missing"
    # HTML tag balance when tags are required to be preserved.
    if re.search(r"\b(preserve|keep|retain|maintain|do not (?:change|alter|translate|modify))\b[^.\n]{0,60}\b(html\s+)?tags?\b", p, re.I) or re.search(r"\bhtml\s+tags?\b", p, re.I):
        ptags = HTML_TAG.findall(p)
        if ptags:
            if "<" in c or ">" in c:
                opens = [t.lower() for t in re.findall(r"<([A-Za-z][A-Za-z0-9-]*)\b[^>]*>", c)]
                closes = [t.lower() for t in re.findall(r"</([A-Za-z][A-Za-z0-9-]*)\s*>", c)]
                nonvoid = [t for t in opens if t not in VOID_TAGS]
                if len(nonvoid) != len(closes):
                    return "html_unbalanced"
            else:
                # Prompt required tag preservation but completion dropped every tag.
                return "html_dropped"
    # JSON validity when the instruction asks for valid JSON output.
    if re.search(r"\b(valid|well-formed)\s+json\b", p, re.I) or (
        re.search(r"\bjson\b", p, re.I) and re.search(r"\b(output|return|respond)\b[^.\n]{0,40}\bjson\b", p, re.I)
    ):
        stripped = c.strip()
        if stripped[:1] in "[{":
            try:
                json.loads(stripped)
            except Exception:
                return "invalid_json"
    # Script sanity for explicit Hindi / Spanish targets.
    lang = target_language(p)
    if lang == "hindi":
        if not DEVANAGARI.search(c):
            return "hindi_script_missing"
        # A completion that is almost entirely ASCII (minus tags/tokens) is wrong.
        plain = PLACEHOLDER.sub("", HTML_TAG.sub("", c))
        dev = len(DEVANAGARI.findall(plain))
        latin = len(re.findall(r"[A-Za-z]", plain))
        if dev == 0 or (latin > 0 and dev < 0.25 * latin):
            return "hindi_script_low"
    elif lang == "spanish":
        if DEVANAGARI.search(c):
            return "spanish_has_devanagari"
        plain = PLACEHOLDER.sub("", HTML_TAG.sub("", c))
        if not re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ¿¡]", plain):
            return "spanish_text_missing"
    return None


def leakage_keys(tests: list[dict]) -> list[str]:
    keys = []
    for r in tests:
        for field in ("source", "origin_text"):
            v = r.get(field)
            if isinstance(v, str):
                n = norm_space(v).casefold()
                if len(n) >= 30 and not n.startswith("http"):
                    keys.append(n)
    return sorted(set(keys), key=len, reverse=True)


def load_heldout() -> list[dict]:
    rows = []
    for name in ("test.jsonl", "v3-holdout.jsonl"):
        p = DATA / name
        if p.exists():
            rows += [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Offical pilot / Spanish subset sources (if the local evaluator checkout is present).
    for p in [
        ROOT / "IFMTBench-results.zip",
    ]:
        if p.exists():
            import zipfile
            try:
                z = zipfile.ZipFile(p)
                rows += [json.loads(l) for l in z.read("inputs.jsonl").decode("utf-8").splitlines() if l.strip()]
            except Exception:
                pass
    off = pathlib.Path(
        r"C:\Users\Dellano\Documents\Codex\2026-12-12\https-hackculture-io-hackathons-adaptive-intelligence"
        r"\work\lz\ifmt-official\IFMTBench\data\test_single_constraint.jsonl"
    )
    if off.exists():
        # Only load origin_text for leakage screening (sample all rows, text is ~8MB).
        for line in off.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"origin_text": r.get("origin_text", "")})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA / "LocaleZero-v5-ifmt.jsonl"))
    ap.add_argument("--v4", default=str(DATA / "LocaleZero-v4-ifmt.jsonl"))
    ap.add_argument("--adaption", nargs="*", default=None, help="Adaption JSONL files (default: data/adaption/*.jsonl except pilot)")
    args = ap.parse_args()

    accepted: list[dict] = []
    seen_prompts: set[str] = set()
    seen_completions: collections.Counter = collections.Counter()
    rejected: collections.Counter = collections.Counter()
    rejected_examples: dict[str, dict] = {}
    report: dict = {"sources": {}, "rejected_reasons": {}, "per_source_rows": {}}

    sources: list[tuple[str, pathlib.Path]] = []
    if args.v4:
        sources.append(("v4", pathlib.Path(args.v4)))
    if args.adaption is None:
        files = sorted(glob.glob(str(ADAPTION_DIR / "*.jsonl")))
        files = [f for f in files if "pilot" not in pathlib.Path(f).name]
    else:
        files = args.adaption
    for f in files:
        sources.append((pathlib.Path(f).stem, pathlib.Path(f)))

    leakage = leakage_keys(load_heldout())

    def check_leak(text: str) -> str | None:
        n = norm_space(text).casefold()
        for k in leakage:
            if k in n:
                return "leakage_heldout"
        return None

    for source_name, path in sources:
        if not path.exists():
            print(f"WARN missing {path}", file=sys.stderr)
            continue
        rows = load_rows(path)
        kept = 0
        for r in rows:
            prompt, completion = r["prompt"], r["completion"]
            reason = validate(prompt, completion)
            if reason is None:
                np = norm_space(prompt).casefold()
                if np in seen_prompts:
                    reason = "duplicate_prompt"
                else:
                    leak = check_leak(prompt)
                    if leak:
                        reason = leak
            if reason is None:
                nc = norm_space(completion).casefold()
                # Exact same prompt already deduped; allow same completion only sparingly.
                if nc and seen_completions[nc] >= 2:
                    reason = "duplicate_completion"
            if reason:
                rejected[reason] += 1
                rejected_examples.setdefault(reason, {"prompt": prompt[:500], "completion": completion[:300], "source": source_name})
                continue
            np = norm_space(prompt).casefold()
            seen_prompts.add(np)
            seen_completions[norm_space(completion).casefold()] += 1
            accepted.append({"prompt": prompt, "completion": completion, "source": source_name})
            kept += 1
        report["sources"][source_name] = len(rows)
        report["per_source_rows"][source_name] = kept

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in accepted), encoding="utf-8")
    report["rejected_reasons"] = dict(rejected)
    report["rejected_examples"] = rejected_examples
    report["total"] = len(accepted)
    report["sha256"] = hashlib.sha256(out.read_bytes()).hexdigest()
    report["language_targets"] = dict(collections.Counter(target_language(r["prompt"]) or "other" for r in accepted))
    out.with_name("v5-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("sources", "per_source_rows", "total", "language_targets", "rejected_reasons", "sha256")}, ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
