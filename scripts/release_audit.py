"""Strict offline checks for a distribution tree and optional complete Git history."""
import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SELF = "scripts/release_audit.py"
SIZE = 512 * 1024
MODULES = """
adapt baselines censor channel cover design example extensions extra fastcert frontend
independent interval match normalize panel prepare shift sparse_cert
""".split()
TESTS = """
baselines censor design extra fastcert independent interval panel prepare shift sparse_cert
pipeline distribution
""".split()
EXPECTED = set("""
README.md CITATION.cff SECURITY.md CONTRIBUTING.md .gitignore .gitattributes
requirements.txt configs/speech.txt configs/sources.json docs/PROTOCOL.md
docs/SOURCES.md docs/RUNNING.md scripts/release_audit.py scripts/check.py
experiments/build_features.py experiments/evaluate.py .github/workflows/checks.yml
""".split())
EXPECTED.update(f"src/{s}.py" for s in MODULES)
EXPECTED.update(f"tests/test_{s}.py" for s in TESTS)
# Only these pattern definitions are omitted from text matching in this file.
# BEGIN scan expressions
RULES = {
    "credential": (
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----|"
        r"\b(?:gh[pousr]_|github_pat_|hf_|glpat-|sk-(?:proj-)?|xox[baprs]-)[\w-]{12,}|"
        r"\b(?:ASIA|AKIA)[A-Z0-9]{16}\b|\bAIza[\w-]{30,}|"
        r"(?i:\b(?:password|passwd|access[_-]?token|refresh[_-]?token|api[_-]?key|"
        r"client[_-]?secret|autho[r]ization|secret[_-]?key|cookie|session[_-]?id|"
        r"token|password_hash|bearer)\s*[:=]\s*\S+|bearer\s+[\w./+-]{10,})|"
        r"\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}|"
        r"(?i:https?://[^/\s]+@|[?&](?:key|token|sig(?:nature)?|x-amz-\w+)=)"
    ),
    "location": (
        r"(?i:(?:(?<!\w)[a-z]:[\\/]|\\\\[^\\\s]+\\|/(?:home|users|data|mnt|srv|root|scratch|opt|media|"
        r"volumes|var|private|tmp)/|~/)|\b(?:proxyjump|tailscale|hostname|ssh-rsa|ssh-ed25519)\b|"
        r"\bssh\s+[\w@.-]+|\b(?:\w+\.)+(?:lan|local|internal|corp|intranet)\b|"
        r"[\w.+-]+@[\w.-]+\.[a-z]{2,}|\b(?:drive|docs)\.google\.com/|"
        r"\b(?:https?|ssh|ftp)://(?!www\.openslr\.org/|huggingface\.co/|doi\.org/|"
        r"pypi\.org/|arrow\.apache\.org/|onnxruntime\.ai/|pytorch\.org/|github\.com/wenet-e2e/|"
        r"www\.isca-archive\.org/|proceedings\.neurips\.cc/|arxiv\.org/|proceedings\.mlr\.press/))"
    ),
    "network": (
        r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
        r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?![\w.])|"
        r"(?i:\b(?:[0-9a-f]{1,4}:){3,}[0-9a-f:]+|\b(?:fe80|fd[0-9a-f]{2})::[0-9a-f:]+)"
    ),
    "editorial": (
        r"(?i:\b(?:TA[S]LP|TP[A]MI|TD[S]C|TI[F]S|T[S]C|revi[e]wer|manu[s]cript|su[b]mission|"
        r"submi[t]ted to|tar[g]et venue|under rev[i]ew|resubmitt\w*|cover let[t]er|rebuttal)\b|"
        r"transactions on audio|journal version|camera[- ]ready)"
    ),
    "work records": (
        r"(?i:\b(?:research[ _-]os|current[ _-]decision|next[ _-]action|latest[ _-]hand[o]ff|"
        r"project[ _-]state|idea[ _-]decision|experiment[ _-]execution|paper[ _-]writing|"
        r"hand[o]ff|gate[ _-]status|go/no[- ]go|chat[g]pt|co[d]ex|ai assistant|internal use only)\b|"
        r"\.research[-_](?:runs|os)|return[-_]to[-_]chat)"
    ),
}
UNSAFE_NAME = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:$|\.)|\.ssh|\.venv|__pycache__|cache|raw|logs?|"
    r"recordings?|weights?|private|artifacts?|outputs?|runs?)(?:/|$)|"
    r"\.(?:pem|key|pfx|p12|crt|der|env|log|onnx|pt|pth|ckpt|bin|safetensors|npy|npz|"
    r"wav|ogg|flac|mp3|tar|gz|zip|7z|parquet|csv|tsv|pdf|tex|docx|pyc|ipynb)$"
)
# END scan expressions
ERRORS = []


def error(label, place):
    # Avoid echoing matched material, paths or personal identifiers.
    ERRORS.append((label, place))


def scan(text, place):
    for label, expression in RULES.items():
        if re.search(expression, text):
            error(label, place)


def inspect(name, content, place):
    scan(name, place)
    if name not in EXPECTED or UNSAFE_NAME.search(name):
        error("unexpected path", place)
    if len(content) > SIZE or b"\0" in content:
        error("oversize or binary", place)
        return
    try:
        text = content.decode("utf-8")
    except UnicodeError:
        error("non-UTF8", place)
        return
    if name == SELF:
        text, matches = re.subn(
            r"(?ms)^# BEGIN scan expressions\n.*?^# END scan expressions$", "",
            text.replace("\r\n", "\n")
        )
        if matches != 1:
            error("invalid expression section", place)
    scan(text, place)
    if name.endswith(".py"):
        try:
            compile(content, name, "exec", dont_inherit=True)
        except (SyntaxError, ValueError):
            error("compile", place)


def tree():
    valid_dirs = {parent.as_posix() for path in EXPECTED for parent in Path(path).parents}
    files = {}
    for number, f in enumerate(sorted(ROOT.rglob("*"))):
        name = f.relative_to(ROOT).as_posix()
        if name == ".git" or name.startswith(".git/"):
            continue
        loc = f"item {number + 1}"
        if f.is_symlink() or (hasattr(f, "is_junction") and f.is_junction()):
            error("link", loc)
        elif f.is_dir():
            if name not in valid_dirs:
                error("unexpected folder", loc)
        elif not f.is_file() or f.stat().st_size > SIZE:
            error("unsupported file", loc)
        else:
            files[name] = f.read_bytes()
            inspect(name, files[name], loc)
    if set(files) != EXPECTED:
        error("file manifest mismatch", "tree")
    else:
        docs = {k: v.decode("utf-8", errors="replace") for k, v in files.items()}
        for key, needs in {
            "README.md": ["TrialWeave", "CITATION.cff", "SECURITY.md", "No project license",
                          "scripts/check.py", "requirements.txt", "docs/RUNNING.md"],
            "CITATION.cff": ["cff-version: 1.2.0", "TrialWeave", "type: software", "authors:"],
            "SECURITY.md": ["private", "synthetic"],
            ".github/workflows/checks.yml": ["scripts/check.py", "release_audit.py --history",
                                             "fetch-depth: 0", "contents: read"],
        }.items():
            if any(s not in docs[key] for s in needs):
                error("incomplete documentation or checks", key)
        if re.search(r"(?im)^\s*license\s*:", docs["CITATION.cff"]):
            error("unmatched license field", "citation")
        if docs["requirements.txt"].splitlines() != ["numpy==2.2.6", "scipy==1.15.1"]:
            error("unexpected dependencies", "requirements")
        sources = json.loads(docs["configs/sources.json"])
        values = list(sources["sha256"].values()) + sources["aishell_sha256"]
        if (len(sources["aishell_sha256"]) != 40 or len(set(values)) != 56
                or not all(re.fullmatch(r"[a-f0-9]{64}", v) for v in values)):
            error("incomplete data contract", "sources")
    digest = hashlib.sha256()
    for key in sorted(files):
        digest.update(key.encode() + b"\0" + hashlib.sha256(files[key]).digest())
    print("Files", len(files), "bytes", sum(map(len, files.values())), "tree", digest.hexdigest())


def git(*args):
    return subprocess.run(
        ["git", "--no-replace-objects", "-C", str(ROOT), *args],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "GIT_NO_LAZY_FETCH":"1"}
    ).stdout


def history():
    if (Path(os.fsdecode(git("rev-parse", "--show-toplevel").strip())).resolve() != ROOT
            or git("rev-parse", "--is-shallow-repository").strip() != b"false"):
        raise ValueError("Use a complete standalone checkout")
    refs = git("for-each-ref", "--format=%(refname)").decode("utf8")
    scan(refs, "reference names")
    head = git("rev-parse", "HEAD").strip()
    commits = git("rev-list", "--all", "HEAD").splitlines()
    if not commits:
        raise ValueError("No commits found")
    seen = set()
    for rev in commits:
        sha = rev.decode("ascii")
        meta = git("show", "-s", "--format=%an%n%ae%n%cn%n%ce%n%B", sha).decode("utf8")
        scan(re.sub(r"(?i)(?:[\w.+-]+@(?:users\.)?noreply\.github\.com|noreply@github\.com)\b", "", meta),
             "commit " + sha[:10])
        paths = set()
        for row in git("ls-tree", "-rz", sha).split(b"\0"):
            if not row:
                continue
            info, raw = row.split(b"\t", 1)
            mode, kind, oid = info.split()
            name = raw.decode("utf8")
            paths.add(name)
            key = (name, oid)
            if key in seen:
                continue
            seen.add(key)
            loc = sha[:10] + " object " + oid[:10].decode("ascii")
            if mode not in (b"100644", b"100755") or kind != b"blob":
                error("link or nested repository", loc)
                continue
            obj = oid.decode("ascii")
            if int(git("cat-file", "-s", obj)) > SIZE:
                error("large historical blob", loc)
            else:
                inspect(name, git("cat-file", "blob", obj), loc)
        if rev == head and paths != EXPECTED:
            error("committed path mismatch", "HEAD")
    tags = git("for-each-ref", "--format=%(contents)", "refs/tags").decode("utf8")
    scan(tags, "tag text")
    if git("status", "--porcelain=v1", "-uno").strip():
        error("modified tracked files", "checkout")
    print("History", len(commits), "commits", len(seen), "distinct path/blob pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="Check all local refs and commits")
    args = parser.parse_args()
    tree()
    if args.history:
        history()
    if ERRORS:
        for label, place in ERRORS:
            print("FAIL", place, label)
        raise SystemExit(1)
    print("PASS", "tree and local history" if args.history else "current tree only")


if __name__ == "__main__":
    main()
