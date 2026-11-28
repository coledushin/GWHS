#!/usr/bin/env python3
"""Render the reports with Quarto.

For each exam (*/*/report.yml): the public report (report.qmd) and a teacher-only report
(teacher.qmd → *_teacher.html, which lists students by name and is kept out of git).
For each subject (*/trends.yml): the month-over-month trends page (trends.qmd).

    python3 render.py                       # everything
    python3 render.py "US/June Regents"     # just the exams (and trends pages) whose path matches
    python3 render.py --no-teacher          # skip the teacher-only reports
    python3 render.py --teacher-only        # only the teacher-only reports
    python3 render.py --suffix .quarto      # write us_..._report.quarto.html (side-by-side checks)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = os.path.dirname(os.path.abspath(__file__))


def quarto(qmd, title, env, target, label):
    """Render qmd with the given environment and page title, then move the output to target."""
    tmp = os.path.splitext(qmd)[0] + '.html'   # Quarto writes next to the .qmd
    print(f'--- {label} ---', flush=True)
    # The page <title> comes from a metadata file (quarto's -M flag doesn't set it).
    with tempfile.NamedTemporaryFile('w', suffix='.yml', delete=False, encoding='utf-8') as meta:
        yaml.safe_dump({'title': title}, meta, allow_unicode=True)
    try:
        result = subprocess.run(['quarto', 'render', qmd, '--output', tmp, '--metadata-file', meta.name],
                                cwd=ROOT, capture_output=True, text=True, env={**os.environ, **env})
    finally:
        os.unlink(meta.name)
    if result.returncode != 0:
        print(result.stderr[-3000:], file=sys.stderr)
        print(f'  FAILED: {label}', file=sys.stderr)
        return False
    shutil.move(os.path.join(ROOT, tmp), target)
    print(f'  Done → {os.path.relpath(target, ROOT)}  ({os.path.getsize(target) // 1024} KB)')
    return True


def git_ignored(path):
    return subprocess.run(['git', 'check-ignore', '-q', path], cwd=ROOT).returncode == 0


def render_exam(cfg_path, suffix='', teacher=True, public=True):
    with open(cfg_path, encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)
    stem, ext = os.path.splitext(cfg['output'])
    ok = True
    if public:
        ok = quarto('report.qmd', cfg['title'], {'REPORT_CONFIG': cfg_path},
                    os.path.join(ROOT, stem + suffix + ext), cfg_path)
    if teacher:
        target = os.path.join(ROOT, stem.removesuffix('_report') + '_teacher' + suffix + ext)
        if not git_ignored(target):   # never write a page with student names where git could pick it up
            print(f'  SKIPPED teacher report: {os.path.relpath(target, ROOT)} is not git-ignored', file=sys.stderr)
            return False
        ok = quarto('teacher.qmd', cfg['title'] + ' — Teacher-only', {'REPORT_CONFIG': cfg_path},
                    target, cfg_path + ' (teacher-only)') and ok
    return ok


def render_trends(path, suffix=''):
    with open(path, encoding='utf-8') as fh:
        t = yaml.safe_load(fh)
    stem, ext = os.path.splitext(t['output'])
    return quarto('trends.qmd', t['title'], {'TRENDS_CONFIG': path},
                  os.path.join(ROOT, stem + suffix + ext), path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('match', nargs='?', default='', help='only paths containing this')
    ap.add_argument('--suffix', default='', help='added before .html in the output name')
    ap.add_argument('--no-teacher', action='store_true', help='skip the teacher-only reports')
    ap.add_argument('--teacher-only', action='store_true', help='only the teacher-only reports')
    args = ap.parse_args()
    os.chdir(ROOT)
    configs = sorted(p for p in glob.glob('*/*/report.yml') if args.match in p)
    trends = sorted(p for p in glob.glob('*/trends.yml')
                    if args.match in p or any(args.match in e for e in yaml.safe_load(open(p))['exams']))
    if not configs and not trends:
        sys.exit(f'Nothing found matching "{args.match}"')
    ok = [render_exam(p, args.suffix, not args.no_teacher, not args.teacher_only) for p in configs]
    if not args.teacher_only:
        ok += [render_trends(p, args.suffix) for p in trends]
    print(f'\n{sum(ok)} of {len(ok)} rendered')
    sys.exit(0 if all(ok) else 1)


if __name__ == '__main__':
    main()
