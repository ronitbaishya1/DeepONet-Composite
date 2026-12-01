# PF_CZM_04C3_OUTPUT_REQUEST_AUDIT.py
# Read-only audit of the Abaqus input deck and solver text files.
# Purpose: determine whether multiple output requests could explain why
# frames 161 and 502 contain contact output + C3D8I S/LE + COH3D8 STATUS,
# but omit cohesive integration-point variables.
#
# Run:
#   cd /d "C:\Users\rrb225_lehigh\Pictures\ODBS"
#   abaqus python scripts\PF_CZM_04C3_OUTPUT_REQUEST_AUDIT.py --root .
#
# Expected input deck:
#   results\PF_CZM_04C1_K11\solver\PF04C_BASE_HR.inp
# The script also searches the solver directory for matching text files.
# It does not modify the INP, ODB, or solver files.

from __future__ import print_function
import argparse
import os
import re
import io

JOB = "PF04C_BASE_HR"
STEP = "D10P_R1_HEALTHY"
TARGET_INCREMENTS = ("409607", "1302794")
TARGET_TIMES = ("0.016000038", "0.050000034")


def read_text(path):
    try:
        with io.open(path, "r", encoding="utf-8", errors="replace") as stream:
            return stream.readlines()
    except TypeError:
        # Compatibility fallback for older Abaqus Python builds.
        with open(path, "rb") as stream:
            raw = stream.read()
        try:
            return raw.decode("utf-8", "replace").splitlines(True)
        except Exception:
            return raw.decode("latin-1", "replace").splitlines(True)


def find_files(folder, job):
    found = {}
    if not os.path.isdir(folder):
        return found

    extensions = (".inp", ".msg", ".sta", ".dat", ".prt", ".log")
    for name in os.listdir(folder):
        lower = name.lower()
        if lower.startswith(job.lower()) and any(lower.endswith(ext) for ext in extensions):
            ext = os.path.splitext(name)[1].lower()
            found[ext] = os.path.join(folder, name)
    return found


def is_keyword(line):
    stripped = line.strip()
    return stripped.startswith("*") and not stripped.startswith("**")


def extract_output_blocks(lines):
    blocks = []
    i = 0
    while i < len(lines):
        if is_keyword(lines[i]) and lines[i].strip().upper().startswith("*OUTPUT"):
            start = i
            block = [(i + 1, lines[i].rstrip())]
            i += 1
            while i < len(lines):
                current = lines[i]
                upper = current.strip().upper()
                if is_keyword(current) and upper.startswith("*OUTPUT"):
                    break
                if is_keyword(current) and upper.startswith("*END STEP"):
                    break
                if current.strip() and not current.strip().startswith("**"):
                    block.append((i + 1, current.rstrip()))
                i += 1
            blocks.append(block)
        else:
            i += 1
    return blocks


def extract_relevant_keywords(lines):
    wanted = (
        "*OUTPUT", "*FIELD OUTPUT", "*ELEMENT OUTPUT", "*NODE OUTPUT",
        "*CONTACT OUTPUT", "*CONTACT PRINT", "*RESTART",
        "*TIME POINTS", "*STEP", "*END STEP"
    )
    rows = []
    for idx, line in enumerate(lines):
        stripped = line.strip()
        upper = stripped.upper()
        if is_keyword(line) and any(upper.startswith(item) for item in wanted):
            rows.append((idx + 1, stripped))
    return rows


def matching_windows(lines, patterns, radius=4, max_windows=30):
    matches = []
    used = set()
    for idx, line in enumerate(lines):
        if any(re.search(pattern, line, re.I) for pattern in patterns):
            lo = max(0, idx - radius)
            hi = min(len(lines), idx + radius + 1)
            key = (lo, hi)
            if key in used:
                continue
            used.add(key)
            matches.append((idx + 1, lo, hi))
            if len(matches) >= max_windows:
                break
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--job", default=JOB)
    parser.add_argument("--step", default=STEP)
    args = parser.parse_args()

    root = os.path.abspath(args.root)
    solver_dir = os.path.join(root, "results", "PF_CZM_04C1_K11", "solver")
    files = find_files(solver_dir, args.job)

    output = []
    output.append("PF_CZM_04C3 OUTPUT-REQUEST AND SOLVER-LOG AUDIT")
    output.append("JOB: " + args.job)
    output.append("STEP OF INTEREST: " + args.step)
    output.append("SOLVER DIRECTORY: " + solver_dir)
    output.append("")
    output.append("FILES FOUND:")
    if not files:
        output.append("  No matching solver files found in the expected directory.")
    for ext in sorted(files.keys()):
        output.append("  %s : %s" % (ext, files[ext]))
    output.append("")

    inp_path = files.get(".inp")
    if inp_path and os.path.isfile(inp_path):
        inp_lines = read_text(inp_path)
        output.append("=" * 88)
        output.append("INPUT-DECK OUTPUT REQUESTS")
        output.append("INPUT: " + inp_path)
        output.append("Relevant keyword locations:")
        for line_no, keyword in extract_relevant_keywords(inp_lines):
            output.append("  L%05d  %s" % (line_no, keyword))

        output.append("")
        output.append("Complete *OUTPUT blocks (including nested output definitions):")
        blocks = extract_output_blocks(inp_lines)
        if not blocks:
            output.append("  No *OUTPUT blocks found.")
        for number, block in enumerate(blocks, 1):
            output.append("")
            output.append("--- OUTPUT BLOCK %d ---" % number)
            for line_no, line in block:
                output.append("L%05d  %s" % (line_no, line))

        output.append("")
        output.append("Other contact-related keyword locations:")
        contact_rows = []
        for idx, line in enumerate(inp_lines):
            stripped = line.strip()
            upper = stripped.upper()
            if is_keyword(line) and (
                upper.startswith("*CONTACT")
                or upper.startswith("*SURFACE INTERACTION")
                or upper.startswith("*SURFACE,")
                or upper.startswith("*FRICTION")
                or upper.startswith("*TIE")
            ):
                contact_rows.append((idx + 1, stripped))
        if contact_rows:
            for line_no, keyword in contact_rows:
                output.append("  L%05d  %s" % (line_no, keyword))
        else:
            output.append("  No matching contact keyword lines found.")
    else:
        output.append("=" * 88)
        output.append("INPUT DECK NOT FOUND")
        output.append("Expected: " + os.path.join(solver_dir, args.job + ".inp"))
        output.append("If the INP is stored elsewhere, copy it into the solver directory")
        output.append("or adjust the script's solver_dir before running.")

    log_patterns = [
        r"\b409607\b", r"\b1302794\b",
        r"0\.016000038", r"0\.050000034",
        r"contact", r"severe discontinuity", r"cutback",
        r"too many attempts", r"increment"
    ]

    for ext in (".msg", ".sta", ".dat", ".prt", ".log"):
        path = files.get(ext)
        if not path or not os.path.isfile(path):
            continue
        log_lines = read_text(path)
        output.append("")
        output.append("=" * 88)
        output.append("SOLVER TEXT WINDOWS: %s" % os.path.basename(path))
        windows = matching_windows(log_lines, log_patterns, radius=3, max_windows=40)
        if not windows:
            output.append("  No matching increment/time/contact terms found.")
        for match_line, lo, hi in windows:
            output.append("--- Match near line %d ---" % match_line)
            for j in range(lo, hi):
                output.append("L%05d  %s" % (j + 1, log_lines[j].rstrip()))

    output.append("")
    output.append("=" * 88)
    output.append("QUESTIONS THIS AUDIT IS DESIGNED TO ANSWER")
    output.append("1. Are there multiple *OUTPUT, FIELD requests in the step?")
    output.append("2. Do element, node, and contact output requests have different scopes/frequencies?")
    output.append("3. Are cohesive output variables restricted to an ELSET or output request?")
    output.append("4. Do the solver logs identify a contact transition, cutback, or increment event")
    output.append("   at increments 409607 and 1302794?")
    output.append("")
    output.append("IMPORTANT:")
    output.append("- Contact output appearing in a frame does not by itself prove contact caused it.")
    output.append("- Do not interpolate missing cohesive values or alter the ODB.")
    output.append("- This is a read-only text audit; it does not submit or modify an analysis.")

    diagnostics_dir = os.path.join(root, "results", "PF_CZM_04C1_K11", "diagnostics")
    if not os.path.isdir(diagnostics_dir):
        os.makedirs(diagnostics_dir)
    report_path = os.path.join(
        diagnostics_dir, "PF04C_BASE_HR_output_request_audit.txt"
    )

    with io.open(report_path, "w", encoding="utf-8") as stream:
        stream.write(u"\n".join(output) + u"\n")

    print("\n".join(output))
    print("")
    print("AUDIT SAVED: " + report_path)


if __name__ == "__main__":
    main()
