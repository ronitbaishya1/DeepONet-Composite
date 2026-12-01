# PF_CZM_04C3R_SOURCE_DECK_RECOVERY.py
# Standard Python script (no Abaqus modules required).
# Searches the complete project folder for the actual input deck and matching
# solver files, then extracts the output-request blocks from candidate INP/DAT.
#
# Run from the project root:
#   python scripts\PF_CZM_04C3R_SOURCE_DECK_RECOVERY.py --root .
#
# If preferred, this also works with:
#   abaqus python scripts\PF_CZM_04C3R_SOURCE_DECK_RECOVERY.py --root .
#
# Read-only: no input, ODB, or solver files are modified.

from __future__ import print_function
import argparse
import io
import os
import re
import time

JOB = "PF04C_BASE_HR"
STEP = "D10P_R1_HEALTHY"
TEXT_EXTS = (".inp", ".dat", ".msg", ".sta", ".prt", ".log")
ODB_EXTS = (".odb",)
MAX_TEXT_MB = 250
MAX_CONTEXT = 8


def read_lines(path):
    try:
        with io.open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.readlines()
    except TypeError:
        with open(path, "rb") as f:
            raw = f.read()
        try:
            return raw.decode("utf-8", "replace").splitlines(True)
        except Exception:
            return raw.decode("latin-1", "replace").splitlines(True)


def safe_stat(path):
    try:
        st = os.stat(path)
        return st.st_size, time.strftime(
            "%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)
        )
    except Exception:
        return -1, "unknown"


def is_keyword(line):
    s = line.strip()
    return s.startswith("*") and not s.startswith("**")


def find_project_files(root):
    text_files = []
    odb_files = []
    for folder, dirs, files in os.walk(root):
        # Avoid common transient/cache folders.
        dirs[:] = [d for d in dirs if d.lower() not in (
            "__pycache__", ".git", ".svn", "temp", "tmp"
        )]
        for name in files:
            ext = os.path.splitext(name)[1].lower()
            path = os.path.join(folder, name)
            if ext in TEXT_EXTS:
                text_files.append(path)
            elif ext in ODB_EXTS:
                odb_files.append(path)
    return text_files, odb_files


def score_candidate(path, lines):
    base = os.path.basename(path).upper()
    content = "\n".join(lines).upper()
    score = 0
    reasons = []
    tests = [
        (JOB.upper(), 5, "job name"),
        (STEP.upper(), 8, "target step"),
        ("COH_ALL", 8, "COH_ALL set"),
        ("PLY_ALL", 5, "PLY_ALL set"),
        ("*OUTPUT", 2, "output keywords"),
        ("*ELEMENT OUTPUT", 3, "element output"),
    ]
    for token, points, label in tests:
        if token in base:
            score += points
            reasons.append("filename:" + label)
        if token in content:
            score += points
            reasons.append("content:" + label)
    return score, reasons


def extract_output_blocks(lines):
    blocks = []
    i = 0
    while i < len(lines):
        if is_keyword(lines[i]) and lines[i].strip().upper().startswith("*OUTPUT"):
            start = i
            block = []
            i += 1
            while i < len(lines):
                if is_keyword(lines[i]) and (
                    lines[i].strip().upper().startswith("*OUTPUT")
                    or lines[i].strip().upper().startswith("*END STEP")
                ):
                    break
                if lines[i].strip() and not lines[i].strip().startswith("**"):
                    block.append((i + 1, lines[i].rstrip()))
                i += 1
            blocks.append((start + 1, lines[start].rstrip(), block))
        else:
            i += 1
    return blocks


def matching_lines(lines):
    patterns = [
        r"\*OUTPUT", r"\*ELEMENT OUTPUT", r"\*NODE OUTPUT",
        r"\*CONTACT OUTPUT", r"\*STEP", r"\*END STEP",
        r"COH_ALL", r"PLY_ALL", r"D10P_R1_HEALTHY",
        r"VARIABLE\s*=", r"NUMBER\s*INTERVAL", r"TIME\s*INTERVAL"
    ]
    found = []
    for idx, line in enumerate(lines):
        if any(re.search(p, line, re.I) for p in patterns):
            found.append((idx + 1, line.rstrip()))
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--job", default=JOB)
    parser.add_argument("--step", default=STEP)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    text_files, odb_files = find_project_files(root)

    report = []
    report.append("PF-CZM-04C3R SOURCE-DECK RECOVERY")
    report.append("PROJECT ROOT: " + root)
    report.append("JOB TOKEN: " + args.job)
    report.append("STEP TOKEN: " + args.step)
    report.append("")

    report.append("=" * 90)
    report.append("ODB FILE INVENTORY")
    if not odb_files:
        report.append("No ODB files found.")
    for path in sorted(odb_files):
        size, modified = safe_stat(path)
        report.append("  %s | %.3f MB | modified %s" %
                      (path, size / (1024.0 * 1024.0), modified))

    candidates = []
    skipped = []
    for path in text_files:
        size, modified = safe_stat(path)
        if size > MAX_TEXT_MB * 1024 * 1024:
            skipped.append((path, size))
            continue
        try:
            lines = read_lines(path)
        except Exception as exc:
            report.append("READ ERROR: %s : %s" % (path, exc))
            continue
        score, reasons = score_candidate(path, lines)
        ext = os.path.splitext(path)[1].lower()
        if ext in (".inp", ".dat") and score > 0:
            candidates.append((score, path, lines, reasons, modified, size))

    candidates.sort(key=lambda x: (-x[0], x[1].lower()))

    report.append("")
    report.append("=" * 90)
    report.append("INPUT-DECK / DATA-FILE CANDIDATES")
    if not candidates:
        report.append("No matching INP or DAT candidates found.")
    for rank, item in enumerate(candidates, 1):
        score, path, lines, reasons, modified, size = item
        report.append("")
        report.append("[%d] SCORE=%d | %s" % (rank, score, path))
        report.append("    Size: %.3f MB | Modified: %s" %
                      (size / (1024.0 * 1024.0), modified))
        report.append("    Match reasons: " + ", ".join(sorted(set(reasons))))

        blocks = extract_output_blocks(lines)
        if blocks:
            report.append("    OUTPUT REQUEST BLOCKS:")
            for bnum, (line_no, header, body) in enumerate(blocks, 1):
                report.append("      --- Block %d begins at L%d ---" %
                              (bnum, line_no))
                report.append("      L%05d  %s" % (line_no, header))
                if not body:
                    report.append("      [No non-comment data lines before next OUTPUT/END STEP]")
                for ln, text in body:
                    report.append("      L%05d  %s" % (ln, text))
        else:
            report.append("    No *OUTPUT blocks found.")

        if os.path.splitext(path)[1].lower() == ".inp":
            report.append("    TARGET STEP / OUTPUT KEYWORD MATCHES:")
            for ln, text in matching_lines(lines):
                report.append("      L%05d  %s" % (ln, text))

    report.append("")
    report.append("=" * 90)
    report.append("OTHER SOLVER FILES")
    for path in sorted(text_files):
        ext = os.path.splitext(path)[1].lower()
        if ext not in (".msg", ".sta", ".prt", ".log"):
            continue
        base = os.path.basename(path).upper()
        if args.job.upper() in base or "PF04C" in base:
            size, modified = safe_stat(path)
            report.append("  %s | %.3f MB | modified %s" %
                          (path, size / (1024.0 * 1024.0), modified))

    report.append("")
    report.append("=" * 90)
    report.append("INTERPRETATION")
    report.append("1. Prefer an actual .inp file associated with the ODB-producing job.")
    report.append("2. A *_CHECK.dat file is useful evidence, but does not prove that it is")
    report.append("   identical to the deck that generated the production ODB.")
    report.append("3. Compare the output blocks from the actual .inp with the CHECK.dat.")
    report.append("4. Confirm that the COH_ALL output block explicitly requests the needed")
    report.append("   cohesive variables (for example S, LE, SDEG, and applicable criteria).")
    report.append("5. Do not edit the input deck or rerun the simulation until the source deck")
    report.append("   and ODB provenance have been matched.")

    diagnostics = os.path.join(root, "results", "PF_CZM_04C1_K11", "diagnostics")
    if not os.path.isdir(diagnostics):
        os.makedirs(diagnostics)
    report_path = os.path.join(diagnostics, "PF_CZM_04C3R_source_deck_recovery.txt")
    with io.open(report_path, "w", encoding="utf-8") as f:
        f.write(u"\n".join(report) + u"\n")

    print("\n".join(report))
    print("")
    print("REPORT SAVED: " + report_path)


if __name__ == "__main__":
    main()
