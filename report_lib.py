"""
Shared library for GWHS exam report generation.

Analysis and charts for the exam reports. The page layout is report.qmd (Quarto);
render.py renders it once per exam folder's report.yml.

report.yml keys:
  file          – path to the Excel data file (relative to the repo root)
  title         – report title shown in the header and <title>
  output        – path to write the HTML output
  home_link     – href for the ← All reports link (default: '../../index.html')
  class_colors  – class name → palette name from C (e.g. blue) or hex code
  show_classes  – include per-class charts (default true)
  subject       – 'US' or 'Global' (default: inferred from content-standard codes)
"""

import glob
import json
import os
import re as _re
import uuid
from collections import defaultdict
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats
from scipy.ndimage import gaussian_filter1d

# ── Palette ───────────────────────────────────────────────────────────────────
C = dict(
    red='#DC4A5A', orange='#F2A541', teal='#35AE97', green='#1E8A6E',
    blue='#3D6FE8', purple='#8B5CF6', navy='#1F2A44', gray='#8A8F98', lgray='#D9DCE1',
)
GRID = '#EEF0F3'
FONT = "Inter, system-ui, -apple-system, 'Segoe UI', sans-serif"

# Default class colors — overridden by report.yml's class_colors (load_config)
CLASS_COLORS = {'Bermejo': C['blue'], 'Sourial': C['blue'], 'Dushin': C['orange'], 'Kovelsky': C['teal'], 'Antaky': C['red'],
                'Other': C['gray']}

LAYOUT = dict(
    plot_bgcolor='white', paper_bgcolor='white',
    font=dict(family=FONT, size=12, color=C['navy']),
    hoverlabel=dict(bgcolor='white', bordercolor=C['lgray'], font_size=12, font_family=FONT,
                    font_color=C['navy']),
    margin=dict(l=20, r=20, t=50, b=20),
)

LEGEND_ITEMS = [
    ('Below 50% — reteach', C['red']),
    ('50–70% — review',     C['orange']),
    ('Above 70% — strong',  C['teal']),
]


# ── Helpers ───────────────────────────────────────────────────────────────────
def pct_color(p):
    if p >= 0.70: return C['teal']
    if p >= 0.50: return C['orange']
    return C['red']


def score_color(s, nq):
    p = s / nq
    if p >= 0.78: return C['green']
    if p >= 0.56: return C['teal']
    if p >= 0.34: return C['orange']
    return C['red']


def hex_to_rgba(hex_color, alpha=0.09):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'


def add_color_legend(fig):
    for label, color in LEGEND_ITEMS:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
            marker=dict(color=color, size=10, symbol='square'),
            name=label, showlegend=True))


def _style(fig):
    """Shared chart polish: left-aligned titles, soft gridlines, muted axis text."""
    fig.update_layout(title=dict(x=0, xref='container', xanchor='left', pad=dict(l=4),
                                 font=dict(size=15, color=C['navy'], family=FONT)))
    fig.update_xaxes(gridcolor=GRID, linecolor=C['lgray'], tickfont_color='#5B6475',
                     title_font=dict(size=12, color='#5B6475'))
    fig.update_yaxes(gridcolor=GRID, linecolor=C['lgray'], tickfont_color='#5B6475',
                     title_font=dict(size=12, color='#5B6475'))
    return fig


def to_div(fig):
    return _style(fig).to_html(full_html=False, include_plotlyjs=False,
                               config={'displayModeBar': False, 'responsive': True})


# ── Written-response structure (NYS Regents) ──────────────────────────────────
# Global II:  Part II   CRQs 29–34b, 1 credit each (Set 1 = 29–31, Set 2 = 32–34b)
#             Part III  Enduring Issues Essay, 0–5 rubric (two raters averaged → half points)
# US History: Part II   two Short-Essay Questions (29, 30), 0–5 rubric each
#             Part IIIA Civic Literacy short answers (31–36), 1 credit each
#             Part IIIB Civic Literacy Essay (37), 0–5 rubric (two raters averaged)
WRITTEN_PARTS = {'Part II', 'Part III', 'Part IIIA', 'Part IIIB'}
_PART_ALIASES = {'Part II': ['SEQ', 'CRQ'], 'Part III': ['EIE'],
                 'Part IIIA': ['IIIA'], 'Part IIIB': ['IIIB', 'CLE']}

ESSAY_TARGET = 3   # rubric level treated as "on track" when summarizing 0–5 essays
# Scores-sheet columns that identify a student (used only by the teacher-only report)
NAME_COLS = ['Student', 'First', 'Last', 'Key', 'Student ID', 'ID']


def _infer_subject(q):
    """'US' or 'Global' from the content-standard codes (11.x = US, 10.x = Global)."""
    codes = q['Content_Std'].dropna().astype(str) if 'Content_Std' in q.columns else pd.Series(dtype=str)
    us, gl = codes.str.startswith('11.').sum(), codes.str.startswith('10.').sum()
    return 'US' if us > gl else ('Global' if gl > us else None)


def _task_tag(text):
    """Short task label for a 1-credit question, from its wording."""
    t = str(text).lower()
    for keys, tag in [
        (('cause-and-effect', 'cause and effect'),                   'Cause & effect'),
        (('turning point',),                                         'Turning point'),
        (('similarit', 'difference'),                                'Compare'),
        (('historical circumstance', 'historical context',
          'geographic context'),                                     'Context'),
        (('audience', 'purpose', 'point of view', 'bias', 'reliab'), 'Sourcing'),
        (('impact', 'effect'),                                       'Impact'),
        (('effort',),                                                'Efforts'),
    ]:
        if any(k in t for k in keys):
            return tag
    return ''


def _written_items(df, written_raw, subject):
    """Rubric type, max points, display group and label for each written question."""
    items = []
    n_seq = sum(1 for _, part, *_ in written_raw if part == 'Part II')
    for wid, part, row, _ in written_raw:
        col      = f'W_{wid}'
        vals     = df[col].dropna()
        question = '' if pd.isna(row.get('Question', np.nan)) else str(row['Question']).strip()
        content  = row.get('Content_standard', row.get('Content', ''))
        is_us    = subject == 'US' or (subject is None and vals.max() > 1 if len(vals) else False)

        if part == 'Part II' and is_us:
            kind, mx, group = 'essay', 5, 'Short-Essay Questions'
            k = sum(1 for it in items if it['group'] == group) + 1
            label = f'SEQ {k}' if n_seq > 1 else 'SEQ'
        elif part == 'Part II':
            kind, mx, group, label = 'short', 1, 'Constructed Response Questions', f'Q{wid}'
        elif part == 'Part IIIA':
            kind, mx, group, label = 'short', 1, 'Civic Literacy Short Answers', f'Q{wid}'
        elif part == 'Part IIIB':
            kind, mx, group, label = 'essay', 5, 'Civic Literacy Essay', 'Civic Literacy Essay'
        else:   # Part III
            kind, mx, group, label = 'essay', 5, 'Enduring Issues Essay', 'Enduring Issues Essay'

        set_name = ''
        if kind == 'short' and part == 'Part II':
            m = _re.match(r'^(\d+)', wid)
            if m and 29 <= int(m.group(1)) <= 34:
                set_name = 'Set 1' if int(m.group(1)) <= 31 else 'Set 2'

        skill = row.get('Skill_standard', row.get('Skill', ''))
        items.append(dict(id=wid, col=col, part=part, kind=kind, max=mx, group=group,
                          label=label, set=set_name, question=question,
                          skill='' if pd.isna(skill) else str(skill).strip(),
                          tag=_task_tag(question) if kind == 'short' else '',
                          std=_std_code(content) if pd.notna(content) else '',
                          entered=bool(len(vals))))
    return items


def load_conversion(file):
    """Parse a Regents 'Conversion Chart' sheet → (lookup, levels, raw_max) or None.

    lookup[(raw_credits, essay_score)] = scale score; levels = [(n, lo, hi), …] for Levels 1–5.
    """
    try:
        c = pd.read_excel(file, sheet_name='Conversion Chart', header=None)
    except Exception:
        return None
    hdr_row = next((i for i in range(len(c))
                    if pd.to_numeric(c.iloc[i, 2:], errors='coerce').notna().sum() >= 6), None)
    if hdr_row is None:
        return None
    essay_vals = pd.to_numeric(c.iloc[hdr_row, 2:], errors='coerce')
    lookup = {}
    for i in range(hdr_row + 1, len(c)):
        raw = pd.to_numeric(c.iloc[i, 1], errors='coerce')
        if pd.isna(raw):
            continue
        for j, ev in essay_vals.items():
            v = pd.to_numeric(c.iloc[i, j], errors='coerce')
            if pd.notna(ev) and pd.notna(v):
                lookup[(int(raw), float(ev))] = float(v)
    levels = []
    for i in range(len(c)):
        for j in range(c.shape[1]):
            cell = c.iloc[i, j]
            m = _re.search(r'Level\s*(\d)', str(cell)) if isinstance(cell, str) else None
            if not m:
                continue
            rng = _re.search(r'(\d+)\s*-\s*(\d+)', cell)
            if not rng and i + 1 < len(c):
                rng = _re.search(r'(\d+)\s*-\s*(\d+)', str(c.iloc[i + 1, j]))
            if rng:
                levels.append((int(m.group(1)), int(rng.group(1)), int(rng.group(2))))
    if not lookup:
        return None
    raw_max = max(r for r, _ in lookup)
    return lookup, sorted(set(levels)), raw_max


# ── Data loading ──────────────────────────────────────────────────────────────
def _std_code(v):
    """Strip a concatenated '<code>: <name>' content standard down to its code."""
    if pd.isna(v):
        return v
    return str(v).split(':', 1)[0].strip()


def load_data(file, subject=None):
    scores_raw = pd.read_excel(file, sheet_name='Scores')
    questions  = pd.read_excel(file, sheet_name='Questions')
    std_sheet  = pd.read_excel(file, sheet_name='Content Standards')

    # Written-response questions (Part II / III), one per id
    non_mc_ids = set()
    q_id_col   = None
    written_rows = []
    if 'Part' in questions.columns:
        q_id_col = '#' if '#' in questions.columns else ('CMA #' if 'CMA #' in questions.columns else None)
        if q_id_col:
            parts      = questions['Part'].astype(str).str.strip()
            non_mc_ids = set(questions[parts.isin(WRITTEN_PARTS)][q_id_col].astype(str).str.strip().tolist())
            seen = set()
            for _, row in questions[parts.isin(WRITTEN_PARTS)].iterrows():
                wid = str(row[q_id_col]).strip()
                if wid not in seen:      # e.g. the Global essay has one row per document
                    seen.add(wid)
                    written_rows.append((wid, str(row['Part']).strip(), row))

    # Scores column by Q# ('29', '34a'); a lone question in a part may use the part total (e.g. 'SEQ')
    score_cols = {str(c).strip(): c for c in scores_raw.columns}
    part_sizes = defaultdict(int)
    for _, part, _ in written_rows:
        part_sizes[part] += 1
    written_raw = []   # (id, part, question row, raw Scores column)
    for wid, part, row in written_rows:
        raw = score_cols.get(wid)
        if raw is None and part_sizes[part] == 1:
            raw = next((score_cols[a] for a in _PART_ALIASES.get(part, []) if a in score_cols), None)
        if raw is not None:
            written_raw.append((wid, part, row, raw))

    # MC columns: integer-named Scores columns outside Parts II/III
    mc_cols_raw = [c for c in scores_raw.columns
                   if str(c).strip().isdigit() and str(c).strip() not in non_mc_ids]
    NQ = len(mc_cols_raw)

    cols = std_sheet.columns.tolist()
    cols[0], cols[1] = 'Code', 'Framework'
    std_sheet.columns = cols
    std_sheet['Code'] = std_sheet['Code'].astype(str).str.strip()
    std_lookup = dict(zip(std_sheet['Code'], std_sheet['Framework'].astype(str)))

    def std_name(code, max_len=40):
        c = str(code).strip()
        if not c or c in ('nan', 'None', 'NaN', ''):
            return ''
        name = std_lookup.get(c, '')
        if not name or name.strip() in ('nan', 'None', 'NaN', ''):
            return ''
        return (name[:max_len] + '…') if len(name) > max_len else name

    answer_cols  = [f'Q{i}_ans' for i in range(1, NQ + 1)]
    correct_cols = [f'Q{i}'     for i in range(1, NQ + 1)]

    q = questions.copy()
    q = q.rename(columns={
        'CMA #':            'Q_Num',
        '#':                'Q_Num',
        'Source #':         'Source_Num',
        'Stimulus Type':    'Stimulus_Type',
        'Stimulus_type':    'Stimulus_Type',
        'Source Type':      'Source_Type',
        'Source_type':      'Source_Type',
        'Task Model':       'Task_Model',
        'Task_model':       'Task_Model',
        'Content':          'Content_Std',
        'Content_standard': 'Content_Std',
        'Need OI?':         'Need_OI',
        'Need_OI?':         'Need_OI',
        'Skill_standard':   'Skill',
        'Key':              'Answer',
        'Option 1': 'Opt1', 'Option 2': 'Opt2',
        'Option 3': 'Opt3', 'Option 4': 'Opt4',
        'Option_1': 'Opt1', 'Option_2': 'Opt2',
        'Option_3': 'Opt3', 'Option_4': 'Opt4',
    })
    q['Q_Num'] = pd.to_numeric(q['Q_Num'], errors='coerce')
    # Accept bare ('11.01c.2') or concatenated ('11.01c.2: Colonial …') codes
    if 'Content_Std' in q.columns:
        q['Content_Std'] = q['Content_Std'].map(_std_code)
    q = q[q['Q_Num'].isin(range(1, NQ + 1))].sort_values('Q_Num').reset_index(drop=True)
    q['Q_Num'] = q['Q_Num'].astype(int)

    # Full_Answer = text of the keyed option
    if 'Full Answer' in q.columns:
        q = q.drop(columns=['Full Answer'])
    def _full_ans(r):
        try:
            return str(r[f'Opt{int(r["Answer"])}'])
        except Exception:
            return ''
    q['Full_Answer'] = q.apply(_full_ans, axis=1)

    answer_key = {}
    for _, row in q.iterrows():
        ans = row['Answer']
        if pd.notna(ans):
            answer_key[int(row['Q_Num'])] = int(ans)

    rename = {
        'Student Name': 'Student',
        'ELL?': 'ELL',
        'IEP?': 'IEP',
    }
    for raw_col, i in zip(mc_cols_raw, range(1, NQ + 1)):
        rename[raw_col] = f'Q{i}_ans'
    for wid, _, _, raw_col in written_raw:
        rename[raw_col] = f'W_{wid}'

    df_renamed = scores_raw.rename(columns=rename)
    if 'Class' in df_renamed.columns and df_renamed['Class'].notna().any():
        df = df_renamed.dropna(subset=['Class']).copy()
    else:
        df = df_renamed.copy()
        df['Class'] = 'All Students'
    # Drop rows with no MC answers (empty or summary rows); named ones are kept aside as absent.
    # A "-" means the student took the test and left that question blank, so a row of all "-"
    # stays in: it scores 0 on those questions and counts toward "left a question blank".
    absent = df[df[answer_cols].isna().all(axis=1)]
    df = df.dropna(subset=answer_cols, how='all')
    for c in answer_cols:
        df[c] = df[c].mask(df[c].map(lambda v: isinstance(v, str) and v.strip() in ('-', '–', '—')))
    if 'Period' not in df.columns or df['Period'].isna().all():
        df['Period'] = 1
    for i in range(1, NQ + 1):
        student_ans = pd.to_numeric(df[f'Q{i}_ans'], errors='coerce')
        df[f'Q{i}'] = (student_ans == answer_key.get(i, -1)).astype(int)
    df['MC_Score'] = df[correct_cols].sum(axis=1)
    df['MC_Pct']   = df['MC_Score'] / NQ
    df['MC_Blank'] = df[answer_cols].isna().sum(axis=1)

    def _is_flagged(series):
        """Handles both NaN-sentinel style ('YES'/NaN) and numeric style (1/0)."""
        def check(v):
            if pd.isna(v): return False
            try:
                return float(v) != 0
            except (ValueError, TypeError):
                return str(v).strip().lower() not in ('false', 'no', 'n', '')
        return series.map(check)

    df['Is_ELL'] = _is_flagged(df['ELL'])
    df['Is_IEP'] = _is_flagged(df['IEP'])

    # Written scores: a number is the score; "-" means the student left it blank, which counts
    # as 0 and is tracked in WB_<id>; an empty cell means not scored yet (but see the
    # short-answer rule below).
    for wid, *_ in written_raw:
        raw = df[f'W_{wid}']
        blank = raw.map(lambda v: isinstance(v, str) and v.strip() in ('-', '–', '—'))
        df[f'W_{wid}'] = pd.to_numeric(raw, errors='coerce').mask(blank, 0.0)
        df[f'WB_{wid}'] = blank

    subject = subject or _infer_subject(q)
    written = _written_items(df, written_raw, subject)

    # Short answers (CRQs): once a student has any short answer scored, their other empty
    # short-answer cells are blank responses too. A student with none scored is not graded yet,
    # and a question nobody has scores for is skipped.
    short = [it for it in written if it['kind'] == 'short' and it['entered']]
    if short:
        graded = df[[it['col'] for it in short]].notna().any(axis=1)
        for it in short:
            empty = graded & df[it['col']].isna()
            df.loc[empty, it['col']] = 0.0
            df.loc[empty, f"WB_{it['id']}"] = True

    # Plain records, not a DataFrame: pandas compares attrs when it combines frames.
    df.attrs['absent'] = absent[[c for c in absent.columns if c in NAME_COLS + ['Class', 'Period']]].to_dict('records')
    return df, q, written, subject, std_lookup, std_name, answer_cols, correct_cols, NQ


# ── Figure builders ───────────────────────────────────────────────────────────
def fig_histogram(df, nq):
    mean_s = df['MC_Score'].mean()
    counts = [(df['MC_Score'] == s).sum() for s in range(nq + 1)]
    b1, b2, b3 = round(nq * 0.34), round(nq * 0.56), round(nq * 0.78)
    bands = [
        ('Needs Support', C['red'],    -0.5,      b1 + 0.5),
        ('Approaching',   C['orange'],  b1 + 0.5, b2 + 0.5),
        ('Meeting Standards',   C['teal'],    b2 + 0.5, b3 + 0.5),
        ('Exceeding',     C['green'],   b3 + 0.5, nq + 0.5),
    ]

    def _bc(s):
        if s > b3: return C['green']
        if s > b2: return C['teal']
        if s > b1: return C['orange']
        return C['red']

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=list(range(nq + 1)), y=counts,
        marker_color=[_bc(s) for s in range(nq + 1)],
        marker_line_color='white', marker_line_width=1.5,
        hovertemplate='Score %{x}/' + str(nq) + ': %{y} students<extra></extra>',
        showlegend=False,
    ))
    fig.add_vline(x=mean_s, line_dash='dot', line_color='rgba(100,100,100,0.4)', line_width=1.5)
    for label, color, lo, hi in bands:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=color, opacity=0.06, line_width=0,
                      annotation_text=label, annotation_position='top left',
                      annotation_font=dict(size=11, color=color))
    fig.update_layout(**LAYOUT,
        title='How Did Students Score?', height=350,
        xaxis=dict(title=f'Questions Correct (out of {nq})',
                   tickvals=list(range(nq + 1)), showgrid=False, zeroline=False),
        yaxis=dict(title='Number of Students', showgrid=True, gridcolor='#EEEEEE', zeroline=False),
    )
    return fig


def fig_class_bar(df, nq):
    return _class_period_bar(df, 'MC_Score', nq, 'Average Score by Class & Period',
                             f'Avg Score (out of {nq})', lambda m: f'Avg {m:.1f}/{nq}')


def _class_period_bar(df, col, ymax, title, ytitle, hover):
    """One bar per class period, grouped by class. hover(mean) -> hover text."""
    cp = df.groupby(['Class', 'Period'])[col].agg(['mean', 'count']).reset_index()
    classes = sorted(df['Class'].unique())
    bar_width, group_gap = 0.22, 0.15
    fig = go.Figure()
    current_x = 0.0
    class_centers = {}
    for cls in classes:
        cls_data = cp[cp['Class'] == cls].sort_values('Period')
        n_bars = len(cls_data)
        for pi, (_, row) in enumerate(cls_data.iterrows()):
            x_pos = current_x + pi * bar_width
            fig.add_trace(go.Bar(
                x=[x_pos], y=[row['mean']],
                marker_color=CLASS_COLORS.get(cls, C['blue']),
                marker_line_color='white', marker_line_width=1,
                text=[f"P{int(row['Period'])}"],
                textposition='inside', insidetextanchor='end',
                textfont=dict(color='white', size=11),
                hovertemplate=f'{hover(row["mean"])}  (n={int(row["count"])})<extra></extra>',
                showlegend=False, width=bar_width * 0.85,
            ))
        class_centers[cls] = current_x + (n_bars - 1) * bar_width / 2
        current_x += n_bars * bar_width + group_gap
    fig.update_xaxes(tickvals=list(class_centers.values()), ticktext=list(class_centers.keys()),
                     showgrid=False, zeroline=False,
                     range=[-0.25, current_x - group_gap + 0.25])
    fig.update_yaxes(title_text=ytitle, range=[0, ymax],
                     showgrid=True, gridcolor='#EEEEEE', zeroline=False)
    fig.update_layout(**LAYOUT, title=title, height=320)
    return fig


def fig_grade_bar(df, nq):
    """Average score by grade (6–13); None if fewer than two grades."""
    if 'Grade' not in df.columns:
        return None
    valid = df['Grade'].dropna()
    valid = pd.to_numeric(valid, errors='coerce').dropna()
    valid = valid[valid.between(6, 13)]
    grades = sorted(valid.unique())
    if len(grades) < 2:
        return None
    grade_palette = [C['blue'], C['orange'], C['teal'], C['green'], C['red']]
    df_g = df[pd.to_numeric(df['Grade'], errors='coerce').between(6, 13)]
    fig = go.Figure()
    for i, grade in enumerate(grades):
        g_df = df_g[df_g['Grade'] == grade]
        mean_val = g_df['MC_Score'].mean()
        n = len(g_df)
        fig.add_trace(go.Bar(
            x=[f'Grade {int(grade)}' if float(grade).is_integer() else f'Grade {grade}'],
            y=[mean_val],
            name=f'Grade {int(grade) if float(grade).is_integer() else grade}  (n={n})',
            marker_color=grade_palette[i % len(grade_palette)],
            marker_line_color='white', marker_line_width=1.5,
            text=[f'{mean_val:.1f}'], textposition='outside', cliponaxis=False,
            width=0.45,
            hovertemplate=f'Grade {grade}: {mean_val:.1f}/{nq} avg  (n={n})<extra></extra>',
        ))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(title_text=f'Avg Score (out of {nq})', range=[0, nq],
                     showgrid=True, gridcolor='#EEEEEE', zeroline=False)
    fig.update_layout(**LAYOUT, title='Average Score by Grade', height=320,
                      showlegend=False)
    return fig


def fig_class_dist(df, nq):
    classes = sorted(df['Class'].unique())
    fig = go.Figure()
    for cls in classes:
        cls_df = df[df['Class'] == cls]
        x_pts  = list(range(nq + 1))
        pcts   = np.array([(cls_df['MC_Score'] == s).sum() / len(cls_df) for s in x_pts])
        color  = CLASS_COLORS.get(cls, C['blue'])
        sigma  = max(0.4, nq / 28)
        y_smooth = np.clip(gaussian_filter1d(pcts.astype(float), sigma=sigma), 0, None).tolist()
        fig.add_trace(go.Scatter(
            x=x_pts, y=y_smooth, mode='lines',
            line=dict(color=color, width=2.5),
            name=f'{cls} (n={len(cls_df)})',
            hovertemplate='%{y:.1%} of class at score %{x}<extra></extra>',
        ))
    tick_step = max(1, nq // 10)
    fig.update_xaxes(title_text=f'Score (out of {nq})',
                     tickvals=list(range(0, nq + 1, tick_step)),
                     showgrid=False, zeroline=False)
    fig.update_yaxes(title_text='Share of Class', tickformat='.0%',
                     showgrid=True, gridcolor='#EEEEEE', zeroline=False)
    fig.update_layout(**LAYOUT, title='Score Distribution by Class', height=320,
                      legend=dict(orientation='h', y=-0.22, x=0.5, xanchor='center'))
    return fig


def difficulty_html(df, q, std_name, nq, show_classes=True):
    """Heatmap with Hardest→Easiest / Question Order toggle using .q-btn buttons."""
    overall_p     = [df[f'Q{i}'].mean() for i in range(1, nq + 1)]
    order         = list(np.argsort(overall_p))
    q_nums_sorted = [order[j] + 1 for j in range(nq)]
    col_labels    = [f'{q_nums_sorted[j]}' for j in range(nq)]
    full_q        = [str(q['Question'].tolist()[order[j]]).strip() for j in range(nq)]
    answers       = [str(q['Full_Answer'].tolist()[order[j]]).strip() for j in range(nq)]
    std_labels    = [std_name(q['Content_Std'].tolist()[order[j]], 35) for j in range(nq)]

    row_names = ['Overall'] + (sorted(df['Class'].unique().tolist()) if show_classes else [])
    ns        = []
    z_data, text_data, hover_data = [], [], []
    for row_name in row_names:
        fdf   = df if row_name == 'Overall' else df[df['Class'] == row_name]
        n     = len(fdf)
        ns.append(n)
        row_p = [float(fdf[f'Q{q_nums_sorted[j]}'].mean()) for j in range(nq)]
        z_data.append(row_p)
        text_data.append([f'{p:.0%}' for p in row_p])
        hover_data.append([
            f'<b>{q_nums_sorted[j]}: {std_labels[j]}</b><br>'
            f'{full_q[j]}<br><br>'
            f'✓ {answers[j]}<br>'
            f'{row_p[j]:.0%} correct'
            for j in range(nq)
        ])

    all_vals = [v for row in z_data for v in row]
    zmin_val, zmax_val = min(all_vals), max(all_vals)

    nat_answers = [str(q['Full_Answer'].tolist()[j]).strip() for j in range(nq)]
    nat_stds    = [std_name(q['Content_Std'].tolist()[j], 35) for j in range(nq)]
    nat_qs      = [str(q['Question'].tolist()[j]).strip() for j in range(nq)]

    col_nat = [f'{j+1}' for j in range(nq)]
    z_nat, txt_nat, hov_nat = [], [], []
    for ri, row_name in enumerate(row_names):
        z_nat.append([float(z_data[ri][order.index(j)]) for j in range(nq)])
        txt_nat.append([f'{z_nat[-1][j]:.0%}' for j in range(nq)])
        hov_nat.append([
            f'<b>{j+1}: {nat_stds[j]}</b><br>'
            f'{nat_qs[j]}<br><br>'
            f'✓ {nat_answers[j]}<br>'
            f'{z_nat[-1][j]:.0%} correct'
            for j in range(nq)
        ])

    # Single-row heatmap: hide the "Overall" label
    y_labels = row_names if show_classes else [''] * len(row_names)

    show_text = nq <= 20
    fig = go.Figure(go.Heatmap(
        z=z_data, x=col_labels, y=y_labels,
        colorscale=[[0, '#E5707C'], [0.5, '#FBEBD3'], [1.0, '#4CBBA5']],
        zmin=zmin_val, zmax=zmax_val, xgap=4, ygap=4,
        text=text_data, texttemplate='%{text}' if show_text else '',
        textfont=dict(size=12, color=C['navy']),
        hoverinfo='text', hovertext=hover_data, showscale=True,
        colorbar=dict(title=dict(text='% Correct', font=dict(size=11)), tickformat='.0%',
                      thickness=12, outlinewidth=0,
                      tickvals=[zmin_val, (zmin_val + zmax_val) / 2, zmax_val],
                      ticktext=[f'{zmin_val:.0%}', f'{(zmin_val+zmax_val)/2:.0%}', f'{zmax_val:.0%}']),
    ))
    fig.update_layout(**LAYOUT,
        title='', height=max(240, 80 + 70 * len(row_names)),
        xaxis=dict(side='top', title='Question', tickfont=dict(size=12), showgrid=False, ticklen=0),
        yaxis=dict(autorange='reversed', tickfont=dict(size=12), showgrid=False, ticklen=0,
                   ticksuffix='  '),
    )
    if show_classes:
        fig.add_shape(type='line', xref='paper', yref='y', x0=0, x1=1, y0=0.5, y1=0.5,
                      line=dict(color='white', width=12), layer='above')
    fig.update_layout(margin=dict(l=95 if show_classes else 20, r=20, t=70, b=20))

    chart_div = to_div(fig)
    m = _re.search(r'<div id="([^"]+)"', chart_div)
    fig_id = m.group(1) if m else 'plotly-diff'
    bid    = fig_id[-8:]

    hard_js = json.dumps({'x': [col_labels], 'z': [z_data],  'text': [text_data],  'hovertext': [hover_data]})
    nat_js  = json.dumps({'x': [col_nat],    'z': [z_nat],   'text': [txt_nat],    'hovertext': [hov_nat]})

    btn_html = (
        f'<div class="q-btns">'
        f'<span class="btn-label">Sort</span>'
        f'<button class="q-btn q-btn-active" id="diff-hard-{bid}">Hardest → Easiest</button>'
        f'<button class="q-btn" id="diff-nat-{bid}">Question Order</button>'
        f'</div>'
    )
    script = f'''
<script>
(function(){{
  var hardCfg={hard_js};
  var natCfg={nat_js};
  function attach(){{
    var el=document.getElementById('{fig_id}');
    if(!el){{setTimeout(attach,80);return;}}
    var bH=document.getElementById('diff-hard-{bid}');
    var bN=document.getElementById('diff-nat-{bid}');
    bH.addEventListener('click',function(){{
      Plotly.restyle(el,hardCfg);
      bH.classList.add('q-btn-active'); bN.classList.remove('q-btn-active');
    }});
    bN.addEventListener('click',function(){{
      Plotly.restyle(el,natCfg);
      bN.classList.add('q-btn-active'); bH.classList.remove('q-btn-active');
    }});
  }}
  attach();
}})();
</script>'''
    return chart_div + btn_html + script


def distractor_html(df, q, nq):
    """Question text + bar chart + Q-number buttons."""
    has_opts  = 'Opt1' in q.columns
    q_text_map = {int(r['Q_Num']): str(r['Question']).strip() for _, r in q.iterrows()}

    fig = go.Figure()
    for i in range(nq):
        q_num = i + 1
        qrow  = q.loc[q['Q_Num'] == q_num].iloc[0]
        ca    = int(qrow['Answer'])
        opts  = ([str(qrow[f'Opt{j}']).strip() for j in range(1, 5)]
                 if has_opts else [str(j) for j in range(1, 5)])
        answered = pd.to_numeric(df[f'Q{q_num}_ans'], errors='coerce').dropna().astype(int)
        total    = len(answered)
        counts   = answered.value_counts().reindex([1, 2, 3, 4], fill_value=0)
        pcts     = [counts[j] / total if total > 0 else 0 for j in range(1, 5)]
        fig.add_trace(go.Bar(
            x=[1, 2, 3, 4], y=pcts,
            marker_color=[C['teal'] if j == ca else '#C9CED6' for j in range(1, 5)],
            marker_line_width=0,
            text=[f'{p:.0%}' for p in pcts], textposition='outside',
            hovertext=[
                f'<b>{opts[j-1]}</b><br>'
                + ('✓ Correct' if j == ca else '✗ Incorrect')
                for j in range(1, 5)
            ],
            hoverinfo='text', visible=(q_num == 1), showlegend=False, cliponaxis=False,
            textfont=dict(size=13, color=C['navy']), width=0.6,
        ))

    fig.update_layout(**LAYOUT, height=320,
        xaxis=dict(tickvals=[1, 2, 3, 4], ticktext=['Choice 1', 'Choice 2', 'Choice 3', 'Choice 4'],
                   title='', showgrid=False, zeroline=False, tickfont=dict(size=13)),
        yaxis=dict(tickformat='.0%', title='% of Students', tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], range=[0, 1.12],
                   showgrid=True, gridcolor='#EEEEEE', zeroline=False),
    )
    fig.update_layout(margin=dict(l=0, r=20, t=5, b=20))

    chart_div = to_div(fig)
    m = _re.search(r'<div id="([^"]+)"', chart_div)
    fig_id = m.group(1) if m else 'plotly-dis'
    txt_id = f'dis-q-text-{fig_id[-8:]}'
    lbl_id = f'dis-q-lbl-{fig_id[-8:]}'

    texts_js = '[' + ','.join(json.dumps(q_text_map.get(i, '')) for i in range(1, nq + 1)) + ']'
    btn_items = ''.join(
        f'<button class="q-btn{"  q-btn-active" if q_num == 1 else ""}" '
        f'data-qi="{q_num - 1}" data-fig="{fig_id}">{q_num}</button>'
        for q_num in range(1, nq + 1)
    )

    return f'''
<div class="q-btns q-btns-center"><span class="btn-label">Question</span>{btn_items}</div>
<div class="q-card"><span class="q-card-num" id="{lbl_id}">Q1</span>
<p id="{txt_id}">{q_text_map[1]}</p></div>
<div class="dis-legend"><span><i style="background:{C['teal']}"></i>Correct answer</span>
<span><i style="background:#C9CED6"></i>Incorrect choice — a tall gray bar signals a common misconception</span></div>
{chart_div}
<script>
(function(){{
  var texts={texts_js};
  var td=document.getElementById('{txt_id}');
  var nq={nq};
  function attach(){{
    var el=document.getElementById('{fig_id}');
    if(!el){{setTimeout(attach,80);return;}}
    document.querySelectorAll('.q-btn[data-fig="{fig_id}"]').forEach(function(btn){{
      btn.addEventListener('click',function(){{
        var qi=parseInt(this.dataset.qi);
        var vis=Array(nq).fill(false); vis[qi]=true;
        Plotly.restyle(el,{{visible:vis}});
        td.textContent=texts[qi]||'';
        document.getElementById('{lbl_id}').textContent='Q'+(qi+1);
        document.querySelectorAll('.q-btn[data-fig="{fig_id}"]').forEach(function(b){{
          b.classList.toggle('q-btn-active', b===btn);
        }});
      }});
    }});
  }}
  attach();
}})();
</script>'''


def fig_standards(df, q, std_name, nq):
    rows = []
    for _, row in q.iterrows():
        qn = int(row['Q_Num'])
        rows.append(dict(Q_Num=qn,
            Std_Name=std_name(row['Content_Std'], 45),
            Question=str(row['Question']).strip(),
            Full_Answer=str(row['Full_Answer']).strip(),
            P_Value=df[f'Q{qn}'].mean()))
    sdf = pd.DataFrame(rows).sort_values('P_Value')
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=[f'Q{int(r.Q_Num)}' for r in sdf.itertuples()],
        x=sdf['P_Value'].tolist(), orientation='h',
        marker_color=[pct_color(p) for p in sdf['P_Value']],
        text=[f'{p:.0%}' for p in sdf['P_Value']], textposition='outside',
        hovertext=[
            f'<b>Q{int(r.Q_Num)}: {r.Std_Name}</b><br>{r.Question}<br><br>'
            f'✓ <b>Correct:</b> {r.Full_Answer}<br><b>% correct:</b> {r.P_Value:.0%}'
            for r in sdf.itertuples()],
        hoverinfo='text', cliponaxis=False, showlegend=False,
    ))
    add_color_legend(fig)
    fig.add_vline(x=0.70, line_dash='dot', line_color=C['navy'], opacity=0.4,
                  annotation_text='70% target', annotation_position='top right',
                  annotation_font=dict(size=10, color=C['navy']))
    fig.update_layout(**LAYOUT,
        title='Content Standards — Which Need More Practice?',
        height=max(380, 40 * nq + 100),
        legend=dict(orientation='h', y=-0.14, x=0.5, xanchor='center', font=dict(size=11)),
        xaxis=dict(tickformat='.0%', title='% Who Answered Correctly',
                   tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], range=[0, 1.12], showgrid=True, gridcolor='#EEEEEE', zeroline=False),
        yaxis=dict(showgrid=False, tickfont=dict(size=13), ticksuffix='  '),
    )
    fig.update_layout(margin=dict(l=80, r=20, t=60, b=80))
    return fig


def fig_groups(df, nq):
    return _groups_bar(df, 'MC_Score', nq, 'Average Score by Student Group',
                       f'Average Score (out of {nq})', '{:.1f}')


def _student_groups(df):
    masks = {
        'General Ed':    (~df['Is_ELL']) & (~df['Is_IEP']),
        'IEP only':      (~df['Is_ELL']) & df['Is_IEP'],
        'ELL only':       df['Is_ELL']  & (~df['Is_IEP']),
        'Both ELL & IEP': df['Is_ELL']  & df['Is_IEP'],
    }
    return {n: m for n, m in masks.items() if m.sum() > 0}


def _groups_bar(df, col, ymax, title, ytitle, fmt):
    """Average of col for General Ed / IEP / ELL / both, with the overall average dotted."""
    groups  = _student_groups(df)
    palette = [C['blue'], C['teal'], C['orange'], C['red']]
    fig = go.Figure()
    for (name, mask), color in zip(groups.items(), palette):
        mean_val = df[mask][col].mean()
        n = int(mask.sum())
        fig.add_trace(go.Bar(
            x=[name], y=[mean_val], name=f'{name}  (n={n})',
            marker_color=color, marker_line_color='white', marker_line_width=1.5,
            text=[fmt.format(mean_val)], textposition='outside', cliponaxis=False, width=0.45, hoverinfo='skip',
        ))
    fig.add_hline(y=df[col].mean(), line_dash='dot', line_color=C['navy'], opacity=0.55,
                  annotation_text=f'Overall: {fmt.format(df[col].mean())}',
                  annotation_position='top right', annotation_font=dict(size=10, color=C['navy']))
    fig.update_layout(**LAYOUT,
        title=title, height=380, showlegend=True,
        legend=dict(orientation='h', y=-0.2, x=0.5, xanchor='center'),
        barmode='group',
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(title=ytitle, range=[0, ymax], showgrid=True, gridcolor='#EEEEEE', zeroline=False,
                   tickformat='.0%' if fmt.endswith('%}') else None),
    )
    return fig


def fig_boxplot(df, nq):
    class_list = sorted(df['Class'].unique())
    fig = go.Figure()
    for cls in class_list:
        color = CLASS_COLORS.get(cls, C['blue'])
        vals  = df[df['Class'] == cls]['MC_Score'].tolist()
        fig.add_trace(go.Box(
            y=vals, name=cls,
            marker_color=color, line_color=color,
            fillcolor=hex_to_rgba(color, 0.35),
            boxpoints='all', jitter=0.35, pointpos=0,
            marker=dict(size=5, opacity=0.4, color=color),
            hovertemplate=f'{cls}: %{{y}}/{nq}<extra></extra>',
        ))
    fig.update_layout(**LAYOUT,
        title='Score Distribution by Class', height=380, showlegend=False,
        yaxis=dict(title=f'MC Score (out of {nq})', showgrid=True,
                   gridcolor='#EEEEEE', zeroline=False, range=[-0.5, nq + 0.5]),
        xaxis=dict(showgrid=False, zeroline=False),
    )
    return fig


PB_BANDS = [   # (minimum PB, label, color, what to do)
    (0.30, 'Strong',     C['green'],  'separates students well'),
    (0.20, 'Acceptable', C['blue'],   'fine as is'),
    (0.10, 'Weak',       C['orange'], 'check wording and distractors'),
    (-1.0, 'Poor',       C['red'],    'check the answer key'),
]


def _pb_band(v):
    return next((lbl, col) for lo, lbl, col, _ in PB_BANDS if v >= lo)


def _item_pb(fdf, i):
    """Point-biserial of question i against the rest-of-test MC score; None when undefined."""
    x, rest = fdf[f'Q{i}'], fdf['MC_Score'] - fdf[f'Q{i}']
    if len(fdf) < 3 or x.nunique() < 2 or rest.nunique() < 2:
        return None
    return float(stats.pointbiserialr(x, rest)[0])


def pb_guide_html(n):
    ranges = ['0.30+', '0.20–0.29', '0.10–0.19', 'below 0.10']
    bands = ''.join(
        f'<li><span class="pb-chip" style="background:{col}">{lbl}</span>'
        f'<span class="pb-range">{rng}</span><span class="pb-mean">{mean}</span></li>'
        for (_, lbl, col, mean), rng in zip(PB_BANDS, ranges))
    small = (f' With only {n} students, one PB can shift by 0.1 or more, so treat it as a prompt to look closer.'
             if n < 60 else '')
    return f'''<div class="pb-guide">
  <div class="pb-text">
    <div class="callout-title">How to read point-biserial (PB)</div>
    <p>PB shows whether a question separates strong students from struggling ones: the correlation between
    getting it right and scoring well on the rest of the test. Higher is better, and a negative value usually
    means a wrong answer key or a misleading distractor.{small}</p>
  </div>
  <ul class="pb-bands">{bands}</ul>
</div>'''


def pb_flags_html(df, q, std_name, nq):
    """Questions whose overall PB falls below 0.20, with a suggested reading for each."""
    rows, n_strong = [], 0
    for i in range(1, nq + 1):
        pv, pb = float(df[f'Q{i}'].mean()), _item_pb(df, i)
        topic = std_name(q.loc[q['Q_Num'] == i, 'Content_Std'].values[0], 50)
        if pb is None:
            reading = 'Everyone answered alike, so PB can\'t be calculated.'
            tag = f'{pv:.0%} correct'
        elif pb >= 0.30:
            n_strong += 1
            continue
        elif pb >= 0.20:
            continue
        else:
            if pb < 0:
                reading = 'Stronger students missed this more often. Check the answer key and the most-chosen wrong answer.'
            elif pv >= 0.85:
                reading = 'Nearly everyone got it right, so a low PB is expected. Probably fine.'
            elif pv < 0.50:
                reading = 'Hard and not discriminating. Students may be guessing; review the wording and distractors.'
            else:
                reading = 'Only loosely tied to overall performance. Review the wording and distractors.'
            tag = f'PB {pb:.2f} · {pv:.0%} correct'
        rows.append(f'<li><b>Q{i}</b>{" · " + topic if topic else ""} <span class="pill">{tag}</span>'
                    f'<span class="pb-reading">{reading}</span></li>')
    head = f'{n_strong} of {nq} questions have a PB of 0.30 or higher.'
    if not rows:
        return (f'<div class="callout"><div class="callout-title">Questions to review</div>'
                f'<p style="margin:0">{head} None fall below 0.20 on the overall view.</p></div>')
    return (f'<div class="callout"><div class="callout-title">Questions to review</div>'
            f'<p style="margin:0 0 6px">{head} These fall below 0.20 on the overall view:</p>'
            f'<ul class="pb-flags">{"".join(rows)}</ul></div>')


def scatter_html(df, q, std_name, nq, show_classes=True):
    """Difficulty vs. discrimination scatter with Overall / per-class toggle."""
    topics  = [std_name(q.loc[q['Q_Num'] == i, 'Content_Std'].values[0], 60) for i in range(1, nq + 1)]
    q_texts = [str(q.loc[q['Q_Num'] == i, 'Question'].values[0]).strip()[:80] for i in range(1, nq + 1)]

    def compute(fdf):
        p  = [float(fdf[f'Q{i}'].mean()) for i in range(1, nq + 1)]
        raw    = [_item_pb(fdf, i) for i in range(1, nq + 1)]
        pb     = [0.0 if v is None else v for v in raw]
        colors = [C['gray'] if r is None else _pb_band(r)[1] for r in raw]
        hover  = [
            f'<b>{i}: {topics[i-1]}</b><br>{q_texts[i-1]}…<br><br>'
            f'Difficulty: {p[i-1]:.0%} correct<br>'
            + (f'Point-biserial: {pb[i-1]:.2f} ({_pb_band(pb[i-1])[0].lower()})'
               if raw[i-1] is not None else 'Point-biserial: n/a (everyone answered alike)')
            for i in range(1, nq + 1)
        ]
        return p, pb, colors, hover

    views = ['Overall'] + (sorted(df['Class'].unique().tolist()) if show_classes else [])
    all_data = {}
    for view in views:
        fdf = df if view == 'Overall' else df[df['Class'] == view]
        all_data[view] = compute(fdf)

    p0, pb0, c0, h0 = all_data['Overall']
    all_pb = [v for d in all_data.values() for v in d[1]]
    y_lo   = min(-0.1, min(all_pb) - 0.05)
    y_hi   = max(0.6, max(all_pb) + 0.12)

    fig = go.Figure()
    fig.add_hrect(y0=y_lo, y1=0.20, fillcolor=C['red'], opacity=0.05, line_width=0, layer='below')
    fig.add_trace(go.Scatter(
        x=p0, y=pb0, mode='markers+text',
        text=[f'{i}' for i in range(1, nq + 1)], textposition='top right',
        textfont=dict(size=11, color=C['navy']),
        marker=dict(color=c0, size=14, line=dict(color='white', width=1.5)),
        hovertext=h0, hoverinfo='text', showlegend=False,
    ))
    for (_, label, color, _), rng in zip(PB_BANDS, ['0.30+', '0.20–0.29', '0.10–0.19', 'below 0.10']):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
            marker=dict(color=color, size=10), name=f'{label} ({rng})', showlegend=True))
    fig.add_hline(y=0.20, line_dash='dot', line_color=C['red'], opacity=0.6,
                  annotation_text='0.20 · below this, review', annotation_position='bottom right',
                  annotation_font=dict(size=10, color=C['red']))
    fig.add_hline(y=0.30, line_dash='dot', line_color=C['green'], opacity=0.6,
                  annotation_text='0.30 · strong', annotation_position='top right',
                  annotation_font=dict(size=10, color=C['green']))
    fig.add_vline(x=0.50, line_dash='dot', line_color=C['gray'], opacity=0.35)
    for x, y, xa, ya, txt in [(0.01, 0.99, 'left', 'top', 'Hard · discriminating'),
                              (0.99, 0.99, 'right', 'top', 'Easy · discriminating'),
                              (0.01, 0.01, 'left', 'bottom', 'Hard · flat — review first'),
                              (0.99, 0.01, 'right', 'bottom', 'Easy · flat — expected')]:
        fig.add_annotation(xref='paper', yref='paper', x=x, y=y, xanchor=xa, yanchor=ya, text=txt,
                           showarrow=False, font=dict(size=10, color=C['gray']))
    fig.update_layout(**LAYOUT,
        title='Difficulty vs. Discrimination', height=460,
        legend=dict(orientation='h', y=-0.16, x=0.5, xanchor='center', font=dict(size=11)),
        xaxis=dict(tickformat='.0%', title='Difficulty (% correct)',
                   showgrid=True, gridcolor='#EEEEEE', zeroline=False, range=[0, 1.05]),
        yaxis=dict(title='Point-biserial (higher = separates students better)',
                   showgrid=True, gridcolor='#EEEEEE', zeroline=False, range=[y_lo, y_hi]),
    )

    chart_div = to_div(fig)
    m = _re.search(r'<div id="([^"]+)"', chart_div)
    fig_id = m.group(1) if m else 'plotly-scatter'
    ctr_id = 'sc-' + fig_id[-8:]

    configs_js = json.dumps({
        view: {
            'x':            [all_data[view][0]],
            'y':            [all_data[view][1]],
            'marker.color': [all_data[view][2]],
            'hovertext':    [all_data[view][3]],
        }
        for view in views
    })

    btns = ''.join(
        f'<button class="q-btn{"  q-btn-active" if i == 0 else ""}" '
        f'data-view="{view}" data-ctr="{ctr_id}">{view}</button>'
        for i, view in enumerate(views)
    )

    script = f'''
<script>
(function(){{
  var cfgs={configs_js};
  function attach(){{
    var el=document.getElementById('{fig_id}');
    if(!el){{setTimeout(attach,80);return;}}
    document.querySelectorAll('.q-btn[data-ctr="{ctr_id}"]').forEach(function(btn){{
      btn.addEventListener('click',function(){{
        Plotly.restyle(el, cfgs[this.dataset.view], [0]);
        document.querySelectorAll('.q-btn[data-ctr="{ctr_id}"]').forEach(function(b){{
          b.classList.toggle('q-btn-active', b===btn);
        }});
      }});
    }});
  }}
  attach();
}})();
</script>'''

    if len(views) > 1:
        return f'<div class="q-btns"><span class="btn-label">View</span>{btns}</div>\n{chart_div}{script}'
    return chart_div


# ── Written response & scale score builders ───────────────────────────────────
ESSAY_COLORS = {0: '#B83246', 0.5: '#CF4556', 1: '#E0625F', 1.5: '#EB8058', 2: '#F2A541',
                2.5: '#F6C56F', 3: '#8ED1C0', 3.5: '#5BBFA9', 4: '#35AE97', 4.5: '#22917B', 5: '#16735F'}
LEVEL_COLORS = {1: C['red'], 2: C['orange'], 3: C['teal'], 4: C['green'], 5: '#145C4A'}


def _kpi(value, label, color, hint=''):
    hint_html = f'<div class="kpi-hint">{hint}</div>' if hint else ''
    return (f'<div class="kpi" style="--accent:{color}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>{hint_html}</div>')


def _wrap(text, width=70):
    words, lines, cur = str(text).split(), [], ''
    for w in words:
        if cur and len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f'{cur} {w}'.strip()
    return '<br>'.join(lines + ([cur] if cur else []))


def _essay_color(v):
    return ESSAY_COLORS.get(float(v), C['gray'])


def _essay_status_color(avg):
    return C['teal'] if avg >= ESSAY_TARGET else (C['orange'] if avg >= ESSAY_TARGET - 1 else C['red'])


def _written_pool(df, items):
    """Students with at least one written score entered."""
    cols = [it['col'] for it in items if it['entered']]
    return df[df[cols].notna().any(axis=1)] if cols else df.iloc[0:0]


def _views(df, show_classes):
    return ['Overall'] + (sorted(df['Class'].unique().tolist())
                          if show_classes and df['Class'].nunique() > 1 else [])


def _with_views(fig, cfgs, traces=None):
    """Chart plus Overall / per-class buttons. cfgs = {view: Plotly.restyle update}."""
    chart_div = to_div(fig)
    if len(cfgs) <= 1:
        return chart_div
    m = _re.search(r'<div id="([^"]+)"', chart_div)
    fig_id = m.group(1) if m else 'plotly-view'
    ctr_id = 'vw-' + fig_id[-8:]
    btns = ''.join(
        f'<button class="q-btn{" q-btn-active" if i == 0 else ""}" '
        f'data-view="{v}" data-ctr="{ctr_id}">{v}</button>'
        for i, v in enumerate(cfgs))
    tr_js = json.dumps(traces) if traces is not None else 'undefined'
    return f'''<div class="q-btns"><span class="btn-label">View</span>{btns}</div>
{chart_div}
<script>
(function(){{
  var cfgs={json.dumps(cfgs)};
  function attach(){{
    var el=document.getElementById('{fig_id}');
    if(!el){{setTimeout(attach,80);return;}}
    document.querySelectorAll('.q-btn[data-ctr="{ctr_id}"]').forEach(function(btn){{
      btn.addEventListener('click',function(){{
        Plotly.restyle(el, cfgs[this.dataset.view], {tr_js});
        document.querySelectorAll('.q-btn[data-ctr="{ctr_id}"]').forEach(function(b){{
          b.classList.toggle('q-btn-active', b===btn);
        }});
      }});
    }});
  }}
  attach();
}})();
</script>'''


def _category_bar_html(df, cats, title, width, show_classes=True, colors=None, tickfont=13):
    """Avg % correct per question category, with multi-select class buttons.
    cats = [(label, q_nums, hovertext)]; colors fixes bar colors, else shaded by band."""
    def avgs(fdf):
        return [float(np.mean([fdf[f'Q{qn}'].mean() for qn in qns])) for _, qns, _ in cats]

    v0 = avgs(df)
    fig = go.Figure(go.Bar(
        x=[lbl for lbl, _, _ in cats], y=v0,
        marker_color=colors or [pct_color(v) for v in v0],
        marker_line_color='white', marker_line_width=1.5,
        text=[f'{v:.0%}' for v in v0], textposition='outside', cliponaxis=False,
        hovertext=[h for _, _, h in cats], hoverinfo='text', showlegend=False, width=width,
    ))
    fig.update_layout(**LAYOUT,
        title=title, height=380,
        xaxis=dict(showgrid=False, zeroline=False, tickfont=dict(size=tickfont)),
        yaxis=dict(tickformat='.0%', title='Average % Correct', tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], range=[0, 1.12],
                   showgrid=True, gridcolor='#EEEEEE', zeroline=False),
    )
    classes = _views(df, show_classes)[1:]
    # Per class, per question: [sum correct, n answered] so any mix of classes can be pooled in JS
    sums = {c: {qn: [float(df.loc[df['Class'] == c, f'Q{qn}'].sum()),
                     int(df.loc[df['Class'] == c, f'Q{qn}'].count())]
                for _, qns, _ in cats for qn in qns}
            for c in classes}
    return f'<div>{_with_class_filter(fig, classes, sums, [qns for _, qns, _ in cats], v0, colors is None)}</div>'


def _with_class_filter(fig, classes, sums, cat_qs, overall, band_colors):
    """Chart plus class buttons. A click switches to that class (or Overall); shift-click adds
    or removes a class, and the bars then pool the students of every selected class."""
    chart_div = to_div(fig)
    if not classes:
        return chart_div
    m = _re.search(r'<div id="([^"]+)"', chart_div)
    fig_id = m.group(1) if m else 'plotly-view'
    ctr_id = 'cf-' + fig_id[-8:]
    btns = ''.join(
        f'<button class="q-btn{" q-btn-active" if v == "Overall" else ""}" '
        f'data-view="{v}" data-ctr="{ctr_id}"'
        + ('' if v == 'Overall' else ' title="Shift-click to combine classes"')
        + f'>{v}</button>'
        for v in ['Overall'] + classes)
    bands = json.dumps([C['teal'], C['orange'], C['red']])
    return f'''<div class="q-btns"><span class="btn-label">Classes</span>{btns}</div>
{chart_div}
<script>
(function(){{
  var sums={json.dumps({c: {str(k): v for k, v in d.items()} for c, d in sums.items()})},
      catQs={json.dumps(cat_qs)}, overall={json.dumps(overall)}, bands={bands};
  function band(p){{ return p>=0.70?bands[0]:(p>=0.50?bands[1]:bands[2]); }}
  function attach(){{
    var el=document.getElementById('{fig_id}');
    if(!el){{setTimeout(attach,80);return;}}
    var btns=document.querySelectorAll('.q-btn[data-ctr="{ctr_id}"]');
    function render(){{
      var sel=[].filter.call(btns,function(b){{return b.dataset.view!=='Overall'&&b.classList.contains('q-btn-active');}})
                 .map(function(b){{return b.dataset.view;}});
      btns[0].classList.toggle('q-btn-active', sel.length===0);
      var ys=sel.length===0?overall:catQs.map(function(qs){{
        var t=0,n=0;
        qs.forEach(function(q){{
          var s=0,c=0;
          sel.forEach(function(k){{ s+=sums[k][q][0]; c+=sums[k][q][1]; }});
          if(c){{ t+=s/c; n++; }}
        }});
        return n?t/n:0;
      }});
      var upd={{y:[ys], text:[ys.map(function(v){{return Math.round(v*100)+'%';}})]}};
      if({json.dumps(band_colors)}) upd['marker.color']=[ys.map(band)];
      Plotly.restyle(el, upd, [0]);
    }}
    btns.forEach(function(btn){{
      // Shift-click would otherwise also select the button text.
      btn.addEventListener('mousedown',function(e){{ if(e.shiftKey) e.preventDefault(); }});
      btn.addEventListener('click',function(e){{
        var cls=this.dataset.view!=='Overall';
        if(cls&&e.shiftKey){{ this.classList.toggle('q-btn-active'); }}   // add/remove a class
        else{{                                                             // switch to just this one
          btns.forEach(function(b){{b.classList.remove('q-btn-active');}});
          if(cls) this.classList.add('q-btn-active');
        }}
        render();
      }});
    }});
  }}
  attach();
}})();
</script>'''


def oi_html(df, q, nq, show_classes=True):
    if 'Need_OI' not in q.columns:
        return None

    def is_oi(val):
        if pd.isna(val): return False
        return str(val).strip().lower() not in ('', 'no', 'n', 'false', '0', 'nan', 'none')

    q_copy = q.copy()
    q_copy['OI_Required'] = q_copy['Need_OI'].apply(is_oi)
    oi_yes = q_copy[q_copy['OI_Required']]['Q_Num'].tolist()
    oi_no  = q_copy[~q_copy['OI_Required']]['Q_Num'].tolist()
    cats = [(lbl, qns, f'{len(qns)} questions')
            for lbl, qns in [('Requires OI', oi_yes), ('No OI Needed', oi_no)] if qns]
    if len(cats) < 2:
        return None
    return _category_bar_html(df, cats, 'Outside Information Required vs. Not', 0.4,
                              show_classes, tickfont=12)


def task_model_html(df, q, nq, show_classes=True):
    tms = q.dropna(subset=['Task_Model'])
    if tms.empty:
        return None

    def tm_sort_key(tm):
        m = _re.match(r'^(\d+)', tm.strip())
        return int(m.group(1)) if m else float('inf')

    def tm_num(tm):
        m = _re.match(r'^(\d+)', tm.strip())
        return m.group(1) if m else tm[:3]

    task_models = sorted(tms['Task_Model'].astype(str).str.strip().unique().tolist(), key=tm_sort_key)
    cats = []
    for tm in task_models:
        tm_qs  = q[q['Task_Model'].astype(str).str.strip() == tm]['Q_Num'].tolist()
        q_list = ', '.join(str(qn) for qn in sorted(tm_qs))
        cats.append((tm_num(tm), tm_qs, f'<b>{tm}</b><br>Questions: {q_list}'))
    return _category_bar_html(df, cats, 'Performance by Task Model', 0.5, show_classes)


def skill_html(df, q, nq, show_classes=True):
    sks = q.dropna(subset=['Skill'])
    if sks.empty:
        return None

    def skill_label(s):
        m = _re.match(r'^([A-Z](?:\.\d+)?)', s.strip())
        return m.group(1) if m else s[:2]

    skills = sorted(sks['Skill'].astype(str).str.strip().unique().tolist())
    cats = []
    for sk in skills:
        sk_qs  = q[q['Skill'].astype(str).str.strip() == sk]['Q_Num'].tolist()
        q_list = ', '.join(str(qn) for qn in sorted(sk_qs))
        cats.append((skill_label(sk), sk_qs, f'<b>{sk}</b><br>Questions: {q_list}'))
    return _category_bar_html(df, cats, 'Performance by Skill', 0.4, show_classes)


def stimulus_type_html(df, q, nq, show_classes=True):
    if 'Stimulus_Type' not in q.columns:
        return None
    sts = q.dropna(subset=['Stimulus_Type'])
    if sts.empty:
        return None

    stim_colors = {'Text-based': C['blue'], 'Visual-based': C['teal'], 'Map-based': C['orange']}
    types = sorted(sts['Stimulus_Type'].astype(str).str.strip().unique().tolist())
    cats = []
    for st in types:
        st_qs  = q[q['Stimulus_Type'].astype(str).str.strip() == st]['Q_Num'].tolist()
        q_list = ', '.join(str(qn) for qn in sorted(st_qs))
        cats.append((st, st_qs, f'Questions: {q_list}'))
    return _category_bar_html(df, cats, 'Performance by Stimulus Type', 0.4, show_classes,
                              colors=[stim_colors.get(st, C['gray']) for st in types])


def written_kpi_html(df, items):
    pool = _written_pool(df, items)
    if pool.empty:
        return ''
    tiles, groups = [], []
    for it in items:
        if it['entered'] and it['group'] not in groups:
            groups.append(it['group'])
    for g in groups:
        g_items = [it for it in items if it['group'] == g and it['entered']]
        if g_items[0]['kind'] == 'short':
            credits = pool[[it['col'] for it in g_items]].fillna(0).sum(axis=1)
            n   = len(g_items)
            avg = credits.mean()
            tiles.append(_kpi(f'{avg:.1f}<small> / {n}</small>', g, pct_color(avg / n),
                              f'{avg / n:.0%} of credits earned'))
        else:
            scores = pd.concat([pool[it['col']].fillna(0) for it in g_items])
            avg    = scores.mean()
            lbl    = f'{g} (avg per essay)' if len(g_items) > 1 else g
            tiles.append(_kpi(f'{avg:.1f}<small> / 5</small>', lbl, _essay_status_color(avg),
                              f'{(scores >= ESSAY_TARGET).mean():.0%} scored {ESSAY_TARGET} or higher'))
    return '<div class="kpi-row">' + ''.join(tiles) + '</div>'


SHORT_OUTCOMES = [('Correct', C['teal']), ('Incorrect', C['red']), ('Blank', C['lgray'])]


def written_short_html(df, items, show_classes=True):
    """Each 1-credit question as one stacked bar: % of scored students who earned the credit,
    attempted it without earning it, or left it blank ("-" or an empty cell; see load_data)."""
    items = [it for it in items if it['kind'] == 'short' and it['entered']]
    if not items:
        return ''
    pool  = _written_pool(df, items)
    names = [f"{it['label']} · {it['tag']}" if it['tag'] else it['label'] for it in items]
    y     = [[it['set'] or it['group'] for it in items], names] if any(it['set'] for it in items) else names

    def stats(fdf):
        """{outcome: ([share per question], [hover per question])}"""
        out = {o: ([], []) for o, _ in SHORT_OUTCOMES}
        for it in items:
            score, blank = fdf[it['col']], fdf[f"WB_{it['id']}"]
            scored = score.notna()
            n = int(scored.sum())
            counts = {'Correct': int((scored & (score > 0)).sum()),
                      'Blank': int(blank.sum())}
            counts['Incorrect'] = n - counts['Correct'] - counts['Blank']
            head = (f"<b>{it['label']}</b>{' · ' + it['tag'] if it['tag'] else ''}<br>"
                    f"{_wrap(it['question'])}<br><br>")
            for o, _ in SHORT_OUTCOMES:
                share = counts[o] / n if n else 0.0
                out[o][0].append(share)
                out[o][1].append(head + f'<b>{o}: {share:.0%}</b> ({counts[o]} of {n} students)')
        return out

    def labels(shares):
        return [f'{s:.0%}' if s >= 0.06 else '' for s in shares]

    views = _views(pool, show_classes)
    data  = {v: stats(pool if v == 'Overall' else pool[pool['Class'] == v]) for v in views}
    fig = go.Figure()
    for o, color in SHORT_OUTCOMES:
        shares, hover = data['Overall'][o]
        fig.add_trace(go.Bar(
            y=y, x=shares, name=o, orientation='h', marker_color=color, width=0.62,
            text=labels(shares), textposition='inside', insidetextanchor='middle',
            textfont=dict(size=12, color='white' if o != 'Blank' else C['navy']),
            hovertext=hover, hoverinfo='text',
        ))
    fig.update_layout(**LAYOUT,
        title='Short Answers — Correct, Incorrect, or Blank',
        barmode='stack', height=max(260, 110 + 44 * len(items)),
        legend=dict(orientation='h', y=-0.12, x=0.5, xanchor='center', yanchor='top', font=dict(size=11),
                    traceorder='normal'),
        xaxis=dict(tickformat='.0%', tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], range=[0, 1],
                   showgrid=True, zeroline=False),
        yaxis=dict(autorange='reversed', showgrid=False, tickfont=dict(size=12), ticksuffix='  '),
    )
    fig.update_layout(margin=dict(l=20, r=30, t=50, b=60))
    cfgs = {v: {'x': [data[v][o][0] for o, _ in SHORT_OUTCOMES],
                'text': [labels(data[v][o][0]) for o, _ in SHORT_OUTCOMES],
                'hovertext': [data[v][o][1] for o, _ in SHORT_OUTCOMES]} for v in views}
    return _with_views(fig, cfgs, traces=[0, 1, 2])


def written_essay_html(df, items, show_classes=True):
    """Rubric-score distribution (0–5, with half points) for each essay."""
    items = [it for it in items if it['kind'] == 'essay' and it['entered']]
    if not items:
        return ''
    pool   = _written_pool(df, items)
    scores = sorted(set(float(v) for it in items for v in pool[it['col']].dropna().unique())
                    | {0.0, 1.0, 2.0, 3.0, 4.0, 5.0})

    def stats(fdf):
        n = max(len(fdf), 1)
        shares = {s: [float((fdf[it['col']] == s).sum() / n) for it in items] for s in scores}
        blank  = [float(fdf[it['col']].isna().sum() / n) for it in items]
        labels = [f"{it['label']}  ·  avg {fdf[it['col']].fillna(0).mean():.1f}" for it in items]
        return shares, blank, labels

    views = _views(pool, show_classes)
    data  = {v: stats(pool if v == 'Overall' else pool[pool['Class'] == v]) for v in views}
    shares, blank, labels = data['Overall']

    def _txt(xs):
        return [f'{x:.0%}' if x >= 0.06 else '' for x in xs]

    fig = go.Figure()
    for s in scores:
        dark = s <= 2 or s >= 4
        fig.add_trace(go.Bar(
            y=labels, x=shares[s], orientation='h', name=f'{s:g}',
            marker_color=_essay_color(s), marker_line_color='white', marker_line_width=1,
            text=_txt(shares[s]), textposition='inside', insidetextanchor='middle',
            textfont=dict(color='white' if dark else C['navy'], size=11),
            hovertemplate=f'Score {s:g}: %{{x:.0%}}<extra></extra>',
        ))
    fig.add_trace(go.Bar(
        y=labels, x=blank, orientation='h', name='Blank', marker_color=C['lgray'],
        marker_line_color='white', marker_line_width=1, text=_txt(blank),
        textposition='inside', insidetextanchor='middle', textfont=dict(color=C['navy'], size=11),
        hovertemplate='No score entered: %{x:.0%}<extra></extra>',
    ))
    fig.update_layout(**LAYOUT,
        title='Essays — Rubric Score Distribution (0–5)', barmode='stack',
        height=max(240, 150 + 58 * len(items)),
        legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center', yanchor='top',
                    title=dict(text='Score  ', font=dict(size=11)), traceorder='normal', font=dict(size=11)),
        xaxis=dict(tickformat='.0%', range=[0, 1], showgrid=True, zeroline=False),
        yaxis=dict(autorange='reversed', showgrid=False, tickfont=dict(size=12), ticksuffix='  '),
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=60))
    cfgs = {v: {'x': [data[v][0][s] for s in scores] + [data[v][1]],
                'y': [data[v][2]] * (len(scores) + 1),
                'text': [_txt(data[v][0][s]) for s in scores] + [_txt(data[v][1])]} for v in views}
    return _with_views(fig, cfgs)


def _written_score_groups(df, items):
    """[(group name, kind, items, per-student score)] for each written group with scores entered,
    over the students in the written pool. Short-answer groups score the share of credits
    earned (0–1); essay groups score the average rubric level (0–5)."""
    pool, out = _written_pool(df, items), []
    for g in dict.fromkeys(it['group'] for it in items if it['entered']):
        g_items = [it for it in items if it['group'] == g and it['entered']]
        vals = pool[[it['col'] for it in g_items]].fillna(0)
        kind = g_items[0]['kind']
        score = vals.sum(axis=1) / len(g_items) if kind == 'short' else vals.mean(axis=1)
        out.append((g, kind, g_items, score))
    return pool, out


def written_totals_html(df, items, show_classes=True):
    """Short answers: how many students earned 0, 1, … credits (the written counterpart of
    'How Did Students Score?'), with Overall / class views."""
    pool, groups = _written_score_groups(df, items)
    html = ''
    for g, kind, g_items, score in groups:
        if kind != 'short':
            continue
        k = len(g_items)
        credits = (score * k).round().astype(int)
        xs = list(range(k + 1))

        def counts(mask):
            c = [int(((credits == x) & mask).sum()) for x in xs]
            n = max(sum(c), 1)
            return c, [f'{v} student{"s" if v != 1 else ""} earned {x} of {k} credit{"s" if k != 1 else ""} '
                       f'({v / n:.0%})' for x, v in zip(xs, c)]

        views = _views(pool, show_classes)
        data = {v: counts(pool['Class'].notna() if v == 'Overall' else pool['Class'] == v) for v in views}
        c0, h0 = data['Overall']
        fig = go.Figure(go.Bar(
            x=xs, y=c0, marker_color=[pct_color(x / k) for x in xs],
            marker_line_color='white', marker_line_width=1.5,
            text=c0, textposition='outside', cliponaxis=False, textfont=dict(size=12, color=C['navy']),
            hovertext=h0, hoverinfo='text', showlegend=False,
        ))
        fig.update_layout(**LAYOUT,
            title=f'{g}: Credits Earned per Student', height=330,
            xaxis=dict(title=f'Credits earned (out of {k})', tickvals=xs, showgrid=False, zeroline=False),
            yaxis=dict(title='Number of students', showgrid=True, gridcolor='#EEEEEE', zeroline=False,
                       rangemode='tozero'),
        )
        cfgs = {v: {'y': [data[v][0]], 'text': [data[v][0]], 'hovertext': [data[v][1]]} for v in views}
        html += _with_views(fig, cfgs, traces=[0])
    return html


def written_class_html(df, items, show_classes=True, kind='short'):
    """Written scores by class and period (the written counterpart of 'Average Score by Class &
    Period'): % of credits earned for short answers, average rubric level for essays."""
    if not show_classes:
        return ''
    pool, groups = _written_score_groups(df, items)
    if pool['Class'].nunique() < 2 and pool['Period'].nunique() < 2:
        return ''
    html = ''
    for g, g_kind, g_items, score in groups:
        if g_kind != kind:
            continue
        if kind == 'short':
            fig = _class_period_bar(pool.assign(_w=score), '_w', 1, f'{g}: % of Credits Earned by Class and Period',
                                    '% of credits earned', lambda m: f'{m:.0%} of credits')
            fig.update_yaxes(tickformat='.0%')
        else:
            fig = _class_period_bar(pool.assign(_w=score), '_w', 5, f'{g}: Average Rubric Score by Class and Period',
                                    'Average rubric score', lambda m: f'Avg {m:.1f} / 5')
            fig.add_hline(y=ESSAY_TARGET, line_dash='dot', line_color=C['navy'], opacity=0.45,
                          annotation_text=f'Level {ESSAY_TARGET}', annotation_position='top right',
                          annotation_font=dict(size=10, color=C['navy']))
        html += to_div(fig)
    return html


def written_groups_html(df, items):
    """Written scores by ELL / IEP group, with subgroup notes (the written counterpart of the
    Student Group Comparison). One chart per written group."""
    pool, groups = _written_score_groups(df, items)
    if pool.empty or not (pool['Is_ELL'] | pool['Is_IEP']).any():
        return ''
    html = ''
    for g, kind, g_items, score in groups:
        sdf = pool.assign(_w=score)
        if kind == 'short':
            fig = _groups_bar(sdf, '_w', 1, f'{g}: % of Credits Earned by Student Group',
                              '% of credits earned', '{:.0%}')
            notes = subgroup_notes_html(sdf, '_w', '{:.0%}', 'percentage points', 100, f'{g}: subgroup notes')
        else:
            fig = _groups_bar(sdf, '_w', 5, f'{g}: Average Rubric Score by Student Group',
                              'Average rubric score', '{:.1f}')
            notes = subgroup_notes_html(sdf, '_w', '{:.1f}', 'rubric levels', 1, f'{g}: subgroup notes')
        html += to_div(fig) + notes
    return html


def written_section_html(df, items, show_classes=True):
    entered = [it for it in items if it['entered']]
    if not entered:
        return ('<div class="callout"><div class="callout-title">No written scores yet</div>'
                '<p class="muted" style="margin:0">No scores have been entered yet.</p></div>')
    pool = _written_pool(df, items)
    html = ''
    if len(pool) < len(df):
        scored = sorted(pool['Class'].unique().tolist())
        html += (f'<p class="note" style="margin-top:14px">Written scores are entered for <b>{len(pool)} of '
                 f'{len(df)}</b> students' + (f' ({", ".join(scored)})' if len(scored) <= 3 else '')
                 + ' — the results below cover only those students.</p>')
    html += written_kpi_html(df, items)
    short = written_short_html(df, items, show_classes)
    essay = written_essay_html(df, items, show_classes)
    if short:
        html += ('<h3 class="sub-head">Short answers</h3>' + written_totals_html(df, items, show_classes)
                 + short + written_class_html(df, items, show_classes))
    if essay:
        html += '<h3 class="sub-head">Essays</h3>' + essay + written_class_html(df, items, show_classes, 'essay')
    groups = written_groups_html(df, items)
    if groups:
        html += '<h3 class="sub-head">By student group</h3>' + groups
    missing = [it['label'] for it in items if not it['entered']]
    if missing:
        html += f'<p class="note">No scores entered yet for: {", ".join(missing)}.</p>'
    return html


# ── Regents scale score ───────────────────────────────────────────────────────
def _level_of(score, levels):
    for n, lo, hi in levels:
        if lo <= score <= hi:
            return n
    return None


def _leverage_html(sdf, conv, items, subject):
    """Project pass rates under simple what-if scenarios using the exam's conversion chart."""
    lookup, levels, raw_max = conv
    essay = next((it for it in items if it['part'] in ('Part III', 'Part IIIB') and it['entered']), None)
    if essay is None:
        return ''
    others = [it for it in items if it is not essay]
    raw    = sdf['MC_Score'] + sum((sdf[it['col']].fillna(0) for it in others), pd.Series(0, index=sdf.index))
    ess    = sdf[essay['col']].fillna(0)
    final  = pd.to_numeric(sdf['Final'], errors='coerce')

    def scale(r_series, e_series):
        return pd.Series([lookup.get((int(min(round(r), raw_max)), float(min(e, 5))), np.nan)
                          for r, e in zip(r_series, e_series)], index=sdf.index)

    base = scale(raw, ess)
    if (base == final).mean() < 0.9:   # data doesn't reproduce the chart — skip projections
        return ''
    cut = next((lo for n, lo, _ in levels if n == 3), 65)
    base_pass = (base >= cut)
    extra = ('two more multiple-choice or short-answer credits, or one rubric level higher on both SEQs'
             if subject == 'US' else 'two more multiple-choice or CRQ credits')
    rows = []
    for name, detail, r2, e2 in [
        (f'Every {essay["label"]} one rubric level higher', 'e.g. a 2 becomes a 3', raw, (ess + 1).clip(upper=5)),
        ('Two more raw credits per student', extra, (raw + 2).clip(upper=raw_max), ess),
    ]:
        proj = scale(r2, e2)
        newly = int(((proj >= cut) & ~base_pass).sum())
        rows.append(f'<tr><td><b>{name}</b><span>{detail}</span></td>'
                    f'<td>{base_pass.mean():.0%} → <b>{(proj >= cut).mean():.0%}</b></td>'
                    f'<td>+{newly}</td><td>+{(proj - base).mean():.1f}</td></tr>')
    return (f'<h3 class="sub-head">What moves the scale score <span>projected with this exam\'s '
            f'conversion chart</span></h3>'
            f'<div class="scroll-x"><table class="lev-table"><thead><tr><th>If…</th><th>Passing ({cut}+)</th>'
            f'<th>Newly passing</th><th>Avg scale gain</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
            f'<p class="note">One rubric level is worth several scale points; one raw credit only two or three.</p>')


def scale_section_html(df, conv, items, subject, show_classes=True):
    lookup, levels, raw_max = conv
    final = pd.to_numeric(df['Final'], errors='coerce')
    sdf, f = df[final.notna()], final.dropna()
    if f.empty:
        return ''
    cut     = next((lo for n, lo, _ in levels if n == 3), 65)
    mastery = next((lo for n, lo, _ in levels if n == 5), 85)
    near    = int(((f >= cut - 5) & (f < cut)).sum())
    missing = [it['label'] for it in items if not it['entered']]
    warn = ('<div class="callout callout-warn"><div class="callout-title">Written scores not entered yet</div>'
            f'<p style="margin:0">No scores are in the data for {", ".join(missing)}, so these scale scores '
            'count only what has been entered. Treat them as a floor, not final results.</p></div>'
            if missing else '')
    kpis = warn + ('<div class="kpi-row">'
            + _kpi(f'{f.mean():.0f}', 'Average scale score', LEVEL_COLORS.get(_level_of(round(f.mean()), levels), C['blue']),
                   f'median {f.median():.0f}')
            + _kpi(f'{(f >= cut).mean():.0%}', f'Passing ({cut}+)', C['teal'] if (f >= cut).mean() >= 0.65 else C['orange'],
                   f'{int((f >= cut).sum())} of {len(f)} students')
            + _kpi(f'{(f >= mastery).mean():.0%}', f'Mastery ({mastery}+)', LEVEL_COLORS[5],
                   f'{int((f >= mastery).sum())} students')
            + _kpi(str(near), 'Within 5 of passing', C['orange'], f'scored {cut - 5}–{cut - 1}')
            + '</div>')

    bins = list(range(0, 100, 5))
    counts = [int(((f >= b) & (f < b + 5 if b < 95 else f <= 100)).sum()) for b in bins]
    fig = go.Figure(go.Bar(
        x=[b + 2.5 for b in bins], y=counts, width=4.4,
        marker_color=[LEVEL_COLORS.get(_level_of(b + 2, levels), C['gray']) for b in bins],
        hovertext=[f'{b}–{b + 4 if b < 95 else 100}: {c} students' for b, c in zip(bins, counts)],
        hoverinfo='text', showlegend=False,
    ))
    for n, lo, hi in levels:
        fig.add_vrect(x0=lo, x1=hi + 1, fillcolor=LEVEL_COLORS[n], opacity=0.06, line_width=0,
                      annotation_text=f'Level {n}', annotation_position='top',
                      annotation_font=dict(size=11, color=LEVEL_COLORS[n]))
    fig.add_vline(x=cut, line_dash='dot', line_color=C['navy'], opacity=0.5, line_width=1.5)
    fig.update_layout(**LAYOUT, title='Scale Score Distribution', height=340,
        xaxis=dict(title='Scale score', range=[0, 101], tickvals=list(range(0, 101, 10)),
                   showgrid=False, zeroline=False),
        yaxis=dict(title='Number of students', showgrid=True, zeroline=False),
    )
    html = kpis + to_div(fig)

    classes = _views(sdf, show_classes)[1:]
    if classes:
        rates = [float((pd.to_numeric(sdf[sdf['Class'] == c]['Final'], errors='coerce') >= cut).mean())
                 for c in classes]
        ns = [int((sdf['Class'] == c).sum()) for c in classes]
        cfig = go.Figure(go.Bar(
            x=classes, y=rates, marker_color=[CLASS_COLORS.get(c, C['blue']) for c in classes],
            text=[f'{r:.0%}' for r in rates], textposition='outside', cliponaxis=False,
            textfont=dict(size=12, color=C['navy']), width=0.5,
            hovertext=[f'{c}: {r:.0%} passing (n={n})' for c, r, n in zip(classes, rates, ns)],
            hoverinfo='text', showlegend=False,
        ))
        cfig.update_layout(**LAYOUT, title=f'Passing Rate ({cut}+) by Class', height=300,
            xaxis=dict(showgrid=False, zeroline=False),
            yaxis=dict(tickformat='.0%', tickvals=[0, 0.2, 0.4, 0.6, 0.8, 1.0], range=[0, 1.12],
                       showgrid=True, zeroline=False),
        )
        html += to_div(cfig)
    return html + _leverage_html(sdf, conv, items, subject)


# ── HTML helpers ──────────────────────────────────────────────────────────────
def kpi_html(df, nq):
    mean_s  = df['MC_Score'].mean()
    thresh  = round(nq * 0.67)
    pct_thr = (df['MC_Score'] >= thresh).mean()
    n       = len(df)
    n_blank = (df['MC_Blank'] > 0).sum()


    return ('<div class="kpi-row">'
            + _kpi(f'{mean_s:.1f}<small> / {nq}</small>', 'Average score', score_color(round(mean_s), nq),
                   f'{mean_s / nq:.0%} correct on average')
            + _kpi(f'{pct_thr:.0%}', f'Scored {thresh} or more',
                   C['teal'] if pct_thr >= 0.55 else C['orange'],
                   f'{int(thresh * 100 // nq)}%+ of questions correct')  # floor: never overstate
            + _kpi(str(n), 'Students tested', C['blue'], f'{df["Class"].nunique()} classes')
            + _kpi(str(n_blank), 'Left a question blank',
                   C['orange'] if n_blank > n * 0.10 else C['teal'], f'{n_blank / n:.0%} of students')
            + '</div>')


def subgroup_notes_html(df, col='MC_Score', fmt='{:.1f}', gap_unit='pts', scale=1.0, title='Subgroup notes'):
    """ELL / IEP averages of col vs. everyone else. Gaps are shown in gap_unit after
    multiplying by scale (e.g. scale=100, gap_unit='points' for a 0–1 share)."""
    lines = []
    for flag, name in [('Is_ELL', 'ELL'), ('Is_IEP', 'IEP'), (None, 'Both ELL & IEP')]:
        mask = (df['Is_ELL'] & df['Is_IEP']) if flag is None else df[flag]
        n_g  = int(mask.sum())
        if n_g > 0:
            avg_g = df[mask][col].mean()
            avg_o = df[~mask][col].mean()
            gap   = (avg_o - avg_g) * scale
            note  = (f'{abs(gap):.1f} {gap_unit} {"lower" if gap > 0 else "higher"}'
                     if abs(gap) >= 0.5 else 'minimal gap')
            lines.append(
                f'<li><b>{name}</b> <span class="muted">(n={n_g})</span> — averaged {fmt.format(avg_g)} '
                f'vs. {fmt.format(avg_o)} for other students <span class="pill">{note}</span></li>')
    if not lines:
        return (f'<div class="callout"><div class="callout-title">{title}</div>'
                '<p class="muted" style="margin:0">No students are flagged ELL or IEP in this data.</p></div>')
    return (f'<div class="callout"><div class="callout-title">{title}</div>'
            f'<ul>{"".join(lines)}</ul></div>')


def takeaways_html(df, q, std_name, nq, show_classes=True):
    container_id = 'tk-' + uuid.uuid4().hex[:8]
    views = ['Overall'] + (sorted(df['Class'].unique().tolist()) if show_classes else [])

    def std_items_for(fdf):
        std_groups = defaultdict(list)
        for _, row in q.iterrows():
            qn   = int(row['Q_Num'])
            raw  = row.get('Content_Std', '')
            code = '' if (raw is None or str(raw).strip().lower() in ('nan', 'none', '')) \
                   else str(raw).strip()
            std_groups[code or f'Q{qn}'].append(qn)
        items = []
        for code, qns in std_groups.items():
            avg_p = sum(fdf[f'Q{qn}'].mean() for qn in qns) / len(qns)
            label = std_name(code, 50) if code and not code.startswith('Q') else ''
            q_label = ', '.join(f'Q{n}' for n in sorted(qns))
            items.append((q_label, avg_p, label))
        return items

    def panel(title, subtitle, items, color, bg):
        rows = ''.join(
            f'<li><div class="tk-text">{lbl or ql}'
            + (f'<span class="tk-q">{ql}</span>' if lbl else '')
            + f'</div><div class="tk-pct" style="color:{color}">{p:.0%}</div>'
            f'<div class="tk-bar"><i style="width:{p:.0%};background:{color}"></i></div></li>'
            for ql, p, lbl in items
        ) or '<li class="tk-empty">Nothing in this range</li>'
        return (f'<div class="tk-panel" style="--accent:{color};--tint:{bg}">'
                f'<div class="tk-head"><span class="tk-title">{title}</span>'
                f'<span class="tk-count">{len(items)}</span></div>'
                f'<div class="tk-sub">{subtitle}</div><ul>{rows}</ul></div>')

    def panels_html(fdf):
        items   = std_items_for(fdf)
        reteach = sorted([(ql,p,lbl) for ql,p,lbl in items if p < 0.50],     key=lambda x: x[1])
        review  = sorted([(ql,p,lbl) for ql,p,lbl in items if 0.50<=p<0.70], key=lambda x: x[1])
        strong  = sorted([(ql,p,lbl) for ql,p,lbl in items if p >= 0.70],    key=lambda x: -x[1])
        return ('<div class="tk-grid">'
                + panel('Reteach', 'Below 50% correct', reteach, C['red'],    '#FDF1F2')
                + panel('Review',  '50–70% correct',    review,  C['orange'], '#FEF7EC')
                + panel('Strong',  '70% or more correct', strong, C['teal'],  '#EEF9F6')
                + '</div>')

    view_divs = ''
    for i, view in enumerate(views):
        fdf     = df if view == 'Overall' else df[df['Class'] == view]
        display = 'block' if i == 0 else 'none'
        view_divs += (f'<div id="{container_id}-{i}" style="display:{display}">'
                      + panels_html(fdf) + '</div>')

    btns = ''.join(
        f'<button class="q-btn{"  q-btn-active" if i == 0 else ""}" '
        f'data-vi="{i}" data-ctr="{container_id}">{view}</button>'
        for i, view in enumerate(views)
    )

    if len(views) == 1:
        return panels_html(df)

    return f'''<div class="q-btns"><span class="btn-label">View</span>{btns}</div>
{view_divs}
<script>
(function(){{
  var n={len(views)};
  document.querySelectorAll('.q-btn[data-ctr="{container_id}"]').forEach(function(btn){{
    btn.addEventListener('click',function(){{
      var vi=parseInt(this.dataset.vi);
      for(var i=0;i<n;i++){{
        document.getElementById('{container_id}-'+i).style.display=(i===vi?'block':'none');
      }}
      document.querySelectorAll('.q-btn[data-ctr="{container_id}"]').forEach(function(b){{
        b.classList.toggle('q-btn-active',b===btn);
      }});
    }});
  }});
}})();
</script>'''


# ── Section bodies (called from report.qmd) ────────────────────────
def class_period_html(df, nq):
    bar, dist, grade = fig_class_bar(df, nq), fig_class_dist(df, nq), fig_grade_bar(df, nq)
    if grade is not None:
        return ('<div class="chart-grid">' + to_div(bar) + to_div(grade) + '</div>'
                + to_div(dist))
    return '<div class="chart-grid">' + to_div(bar) + to_div(dist) + '</div>'


def difficulty_section_html(df, q, std_name, nq, show_classes=True):
    return (f'<div class="scroll-x"><div style="min-width:{max(520, nq * 34)}px">'
            + difficulty_html(df, q, std_name, nq, show_classes) + '</div></div>')


def groups_section_html(df, nq):
    return to_div(fig_groups(df, nq)) + subgroup_notes_html(df)


def appendix_html(df, q, std_name, nq, show_classes=True):
    return ('<div class="chart-grid-2">'
            + (oi_html(df, q, nq, show_classes) or '')
            + (stimulus_type_html(df, q, nq, show_classes) or '')
            + (task_model_html(df, q, nq, show_classes) or '')
            + (skill_html(df, q, nq, show_classes) or '')
            + '</div>'
            + '<div class="divider"></div>'
            + '<h3 class="sub-head" style="border-top:0;padding-top:0;margin-top:6px">Question quality '
              '<span>difficulty vs. point-biserial</span></h3>'
            + pb_guide_html(len(df))
            + scatter_html(df, q, std_name, nq, show_classes)
            + pb_flags_html(df, q, std_name, nq)
            + (('<div class="divider"></div>' + to_div(fig_boxplot(df, nq))) if show_classes else ''))


# ── Quarto support (report.qmd) ───────────────────────────────────────────────
def load_config(path):
    """Read an exam's report.yml and apply its class colors. Returns the config dict."""
    import yaml
    global CLASS_COLORS
    with open(path, encoding='utf-8') as fh:
        cfg = yaml.safe_load(fh)
    if cfg.get('class_colors'):
        CLASS_COLORS = {**CLASS_COLORS,
                        **{k: C.get(v, v) for k, v in cfg['class_colors'].items()}}
    return cfg


def prepare(cfg):
    """Load an exam's data and return everything report.qmd needs, as a namespace."""
    from types import SimpleNamespace
    df, q, written, subject, _, std_name, _, _, nq = load_data(cfg['file'], cfg.get('subject'))
    conv = load_conversion(cfg['file'])
    show_classes = cfg.get('show_classes', True)
    has_scale = (conv is not None and 'Final' in df.columns
                 and pd.to_numeric(df['Final'], errors='coerce').notna().any())
    return SimpleNamespace(df=df, q=q, written=written, subject=subject, conv=conv,
                           std_name=std_name, nq=nq, title=cfg['title'],
                           home_link=cfg.get('home_link', '../../index.html'),
                           show_classes=show_classes, has_written=bool(written),
                           has_scale=has_scale)


def raw(html):
    """Wrap HTML so Quarto passes it through untouched (use in an `output: asis` cell)."""
    # One wrapper per block keeps the section grid to a single item, so margins inside
    # collapse exactly as in a normal page flow.
    return f'\n```{{=html}}\n<div class="sec-body">{html}</div>\n```\n'


def md_section(title, anchor, label, html, subtitle=''):
    """A whole report section as Quarto markdown, for sections that only appear for some
    exams. Print it from an `output: asis` cell."""
    sub = f'\n::: {{.subtitle}}\n{subtitle}\n:::\n' if subtitle else ''
    return f'\n## {title} {{#{anchor} nav="{label}"}}\n{sub}{raw(html)}'


def hero_html(ctx, eyebrow='GWHS Social Studies · Assessment Report', home_link=None, extra_meta=()):
    n_classes = ctx.df['Class'].nunique()
    meta = [f'{len(ctx.df)} students', f'{ctx.nq} multiple-choice questions']
    if ctx.has_written:
        meta.append(f'{len(ctx.written)} written')
    if ctx.show_classes:
        meta.append(f'{n_classes} class{"es" if n_classes != 1 else ""}')
    meta_html = ''.join(f'<span>{m}</span>' for m in list(meta) + list(extra_meta))
    return f'''<header class="hero">
    <div class="hero-inner">
      <a class="home-link" href="{home_link or ctx.home_link}">← All reports</a>
      <p class="eyebrow">{eyebrow}</p>
      <h1>{ctx.title}</h1>
      <div class="meta">{meta_html}</div>
    </div>
  </header>
  <nav><div class="nav-inner"></div></nav>'''


def footer_html():
    return (f'<footer>Generated {date.today().strftime("%B %d, %Y")} · '
            'George Westinghouse CTE High School</footer>')


def write_plotly_js(path):
    """Write the installed plotly package's plotly.min.js, which Quarto embeds offline."""
    from plotly.offline import get_plotlyjs
    js = get_plotlyjs()
    if not os.path.exists(path) or os.path.getsize(path) != len(js.encode()):
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(js)


# ── Students and exam order (shared by the teacher report and the trends page) ────────────
def _present(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v).strip() not in ('', 'nan', 'None')


ROMAN_SUFFIXES = {'ii', 'iii', 'iv', 'vi', 'vii', 'viii'}


def name_case(name):
    """Title Case for a name typed in all capitals or all lowercase ("MARIA DE LA CRUZ-O'NEIL" →
    "Maria De La Cruz-O'Neil"); a name with its own mixed capitalization is left as typed."""
    name = ' '.join(name.split())
    if not (name.isupper() or name.islower()):
        return name
    def word(m):
        w = m.group()
        return w.upper() if w.lower() in ROMAN_SUFFIXES else w[0].upper() + w[1:].lower()
    return _re.sub(r"[^\W\d_]+", word, name)


def student_label(row):
    """Display name for a Scores row: the Student column if it holds a name, else First + Last,
    else 'Student <key/id/number>'. Names are shown in Title Case (see name_case)."""
    s = row.get('Student')
    if _present(s) and isinstance(s, str) and not s.strip().replace('.', '', 1).isdigit():
        return name_case(s)
    parts = [str(row.get(c)).strip() for c in ('First', 'Last') if _present(row.get(c)) and isinstance(row.get(c), str)]
    if parts:
        return name_case(' '.join(parts))
    for c in ('Key', 'Student ID', 'ID', 'Student'):
        v = row.get(c)
        if _present(v):
            return f'Student {int(v) if isinstance(v, float) and v.is_integer() else v}'
    return 'Unnamed student'


def is_named(label):
    return not (label.startswith('Student ') or label == 'Unnamed student')


def name_key(label):
    """Key for matching the same student across exams (case and spacing ignored)."""
    return ' '.join(label.lower().split())


def name_sort(label):
    if not is_named(label):
        tail = label.split(' ', 1)[-1]
        return (1, f'{float(tail):012.2f}' if tail.replace('.', '', 1).isdigit() else tail)
    return (0, label.split()[-1].lower(), label.lower())


def load_trends(path):
    import yaml
    with open(path, encoding='utf-8') as fh:
        return yaml.safe_load(fh)


def find_trends(cfg_path):
    """(trends.yml path, its contents) for the subject whose exam list includes cfg_path."""
    for p in sorted(glob.glob('*/trends.yml')):
        t = load_trends(p)
        if cfg_path in t.get('exams', []):
            return p, t
    return None, None


def previous_config(cfg_path):
    _, t = find_trends(cfg_path)
    if not t:
        return None
    exams = t['exams']
    i = exams.index(cfg_path)
    return exams[i - 1] if i > 0 else None


def exam_label(cfg_path):
    """'October CMA' from 'Global/October CMA/report.yml'."""
    return os.path.basename(os.path.dirname(cfg_path))


def exam_summary(cfg_path):
    """One exam, reduced to what the trends page and the teacher report compare across months:
    per-student percentages and per-skill percentages."""
    ctx = prepare(load_config(cfg_path))
    df, q, nq = ctx.df, ctx.q, ctx.nq
    stu = pd.DataFrame({
        'label': [student_label(r) for _, r in df.iterrows()],
        'Class': df['Class'].values, 'Period': df['Period'].values,
        'ELL': df['Is_ELL'].values, 'IEP': df['Is_IEP'].values,
        'mc': (df['MC_Score'] / nq).values,
    }, index=df.index)
    stu['key'] = stu['label'].map(name_key)
    kinds = {}
    for it in ctx.written:
        if it['entered']:
            kinds.setdefault(it['kind'], []).append(it)
    pool = _written_pool(df, ctx.written)
    if 'short' in kinds:
        cols = [it['col'] for it in kinds['short']]
        stu['crq'] = (df[cols].fillna(0).sum(axis=1) / len(cols)).where(df.index.isin(pool.index))
    if 'essay' in kinds:
        cols = [it['col'] for it in kinds['essay']]
        stu['essay'] = df[cols].mean(axis=1)
    skills = []
    if 'Skill' in q.columns:
        for skill, grp in q.groupby(q['Skill'].astype(str).str.strip()):
            if skill and skill.lower() not in ('nan', 'none'):
                qns = grp['Q_Num'].astype(int).tolist()
                skills.append((skill, 'MC', float(np.mean([df[f'Q{n}'].mean() for n in qns])), len(qns)))
    for it in kinds.get('short', []):
        if it['skill']:
            skills.append((it['skill'], 'CRQ', float(pool[it['col']].mean()), 1))
    return SimpleNamespace(label=exam_label(cfg_path), cfg=cfg_path, ctx=ctx, students=stu, skills=skills,
                           named=bool(stu['label'].map(is_named).any()))


# ── Teacher-only report (teacher.qmd) ─────────────────────────────────────────────────────
def _esc(s):
    import html as _h
    return _h.escape(str(s))


def _std_groups(q):
    groups = {}
    for _, row in q.iterrows():
        raw = row.get('Content_Std', '')
        code = str(raw).strip() if _present(raw) else ''
        groups.setdefault(code or f"Q{int(row['Q_Num'])}", []).append(int(row['Q_Num']))
    return groups


def _class_filter(target, classes):
    if len(classes) < 2:
        return ''
    btns = ''.join(f'<button class="q-btn{" q-btn-active" if c == "All classes" else ""}" '
                   f'data-tf="{_esc(target)}" data-class="{_esc(c)}">{_esc(c)}</button>'
                   for c in ['All classes'] + classes)
    return f'<div class="q-btns"><span class="btn-label">Classes</span>{btns}</div>'


def teacher_grid_html(ctx, prev=None):
    """One row per student: each MC answer (green right, red wrong, gray blank), MC score,
    written results, change since the previous CMA, and the standards to reteach."""
    df, q, nq = ctx.df, ctx.q, ctx.nq
    stds = _std_groups(q)
    q_std = {int(r['Q_Num']): (str(r['Content_Std']) if _present(r.get('Content_Std')) else '') for _, r in q.iterrows()}
    w_items = [it for it in ctx.written if it['entered']]
    prev_mc = {}
    if prev is not None and prev.named:
        prev_mc = dict(zip(prev.students['key'], prev.students['mc']))
    labels = {i: student_label(r) for i, r in df.iterrows()}

    head = ('<th data-sort="text">Student</th><th data-sort="text">Class</th><th data-sort="num">P</th>'
            '<th data-sort="text" title="ELL / IEP">Flags</th>'
            + ''.join(f'<th class="qc" data-sort="num" title="{_esc(ctx.std_name(q_std[i], 60) if q_std[i] else "")}">Q{i}</th>'
                      for i in range(1, nq + 1))
            + f'<th data-sort="num">MC</th>'
            + ''.join(f'<th class="qc" data-sort="num" title="{_esc(" ".join(str(it["question"]).split()))}">{_esc(it["label"])}</th>'
                      for it in w_items)
            + (f'<th data-sort="num" title="Change in MC % correct since {_esc(prev.label)}">vs. {_esc(prev.label.split()[0][:3])}</th>' if prev_mc else '')
            + '<th data-sort="text">Standards below 50%</th>')
    rows = []
    for i in sorted(df.index, key=lambda i: (str(df.at[i, 'Class']), name_sort(labels[i]))):
        r = df.loc[i]
        flags = ' '.join(f for f, on in (('ELL', r['Is_ELL']), ('IEP', r['Is_IEP'])) if on)
        cells = []
        for n in range(1, nq + 1):
            ans = r.get(f'Q{n}_ans')
            if not _present(ans):
                cells.append('<td class="qc blank" data-v="-1">–</td>')
            else:
                try:
                    a = int(ans) if float(ans).is_integer() else ans
                except (TypeError, ValueError):
                    a = str(ans).strip()   # a code such as 'M'; scored as incorrect
                ok = r[f'Q{n}'] == 1
                cells.append(f'<td class="qc {"ok" if ok else "no"}" data-v="{1 if ok else 0}">{a}</td>')
        pct = r['MC_Score'] / nq
        mc = (f'<td data-v="{pct:.4f}"><span class="chip" style="--c:{pct_color(pct)}">'
              f'{int(r["MC_Score"])}/{nq}</span></td>')
        wcells = []
        for it in w_items:
            v, blank = r.get(it['col']), bool(r.get(f"WB_{it['id']}", False))
            if not _present(v):
                wcells.append('<td class="qc" data-v="-2" title="Not scored yet"></td>')
            elif it['kind'] == 'short':
                cls, txt = (('blank', '–') if blank else (('ok', '✓') if v > 0 else ('no', '✗')))
                wcells.append(f'<td class="qc {cls}" data-v="{-1 if blank else v}">{txt}</td>')
            else:
                wcells.append(f'<td class="qc" data-v="{v}" style="color:{_essay_status_color(v)};font-weight:700">{v:g}</td>')
        chg = ''
        if prev_mc:
            pv = prev_mc.get(name_key(labels[i]))
            if pv is None or not is_named(labels[i]):
                chg = '<td data-v="-999" class="muted" title="Not matched to the previous CMA">—</td>'
            else:
                d = (pct - pv) * 100
                col = C['teal'] if d >= 5 else (C['red'] if d <= -5 else C['gray'])
                chg = f'<td data-v="{d:.1f}" style="color:{col};font-weight:600" title="{pv:.0%} → {pct:.0%}">{d:+.0f}</td>'
        weak = [code for code, qns in stds.items() if np.mean([r[f'Q{n}'] for n in qns]) < 0.5]
        reteach = ' '.join(f'<span class="tag" title="{_esc(ctx.std_name(c, 80) if not c.startswith("Q") else c)}">'
                           f'{_esc(c)}</span>' for c in weak)
        rows.append(f'<tr data-class="{_esc(r["Class"])}"><td class="nm">{_esc(labels[i])}</td><td>{_esc(r["Class"])}</td>'
                    f'<td>{int(r["Period"]) if _present(r["Period"]) else ""}</td><td class="flags">{flags}</td>'
                    + ''.join(cells) + mc + ''.join(wcells) + chg + f'<td class="rt">{reteach}</td></tr>')
    classes = sorted(df['Class'].unique().tolist())
    legend = ('<p class="note">Each cell shows the answer the student chose: <span class="lg ok">correct</span>, '
              '<span class="lg no">incorrect</span>, or <span class="lg blank">blank</span>. '
              'Written questions: ✓ earned the credit, ✗ attempted without credit, – left blank, and an empty '
              'cell means not scored yet. Click a column heading to sort. Hold the pointer over a heading to see '
              'its standard or question.'
              + (f' The <b>vs. {_esc(prev.label.split()[0][:3])}</b> column is the change in the student’s '
                 f'multiple-choice percentage since the {_esc(prev.label)}.' if prev_mc else '') + '</p>')
    return (_class_filter('grid', classes) + legend
            + f'<div class="tscroll"><table class="tgrid sortable" data-t="grid"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _names_by_class(df, mask, labels, extra=None):
    """'<b>Class</b>: name, name' lines (one per class), or '' when the mask is empty."""
    out = []
    for cls in sorted(df.loc[mask, 'Class'].unique().tolist()):
        idx = sorted(df.index[mask & (df['Class'] == cls)], key=lambda i: name_sort(labels[i]))
        names = ', '.join(_esc(labels[i]) + (f' <span class="muted">({extra(i)})</span>' if extra else '') for i in idx)
        out.append(f'<div class="rg-class" data-class="{_esc(cls)}"><b>{_esc(cls)}</b> '
                   f'<span class="muted">({len(idx)})</span>: {names}</div>')
    return ''.join(out)


def teacher_reteach_html(ctx):
    """Small groups: per content standard, students below 50% on its questions; per CRQ, who
    left it blank vs. attempted without credit; per essay, who scored below Level 3."""
    df, q = ctx.df, ctx.q
    labels = {i: student_label(r) for i, r in df.iterrows()}
    cards = []
    stds = _std_groups(q)
    order = sorted(stds, key=lambda c: np.mean([df[f'Q{n}'].mean() for n in stds[c]]))
    for code in order:
        qns = stds[code]
        per = df[[f'Q{n}' for n in qns]].mean(axis=1)
        mask = per < 0.5
        if not mask.any():
            continue
        overall = float(np.mean([df[f'Q{n}'].mean() for n in qns]))
        title = ctx.std_name(code, 70) if not code.startswith('Q') else code
        cards.append(f'<div class="rg"><div class="rg-head"><span class="chip" style="--c:{pct_color(overall)}">{overall:.0%}</span>'
                     f'<b>{_esc(title)}</b> <span class="muted">{", ".join(f"Q{n}" for n in qns)} · '
                     f'{int(mask.sum())} students below 50%</span></div>{_names_by_class(df, mask, labels)}</div>')
    for it in ctx.written:
        if not it['entered']:
            continue
        v = df[it['col']]
        if it['kind'] == 'short':
            blank = df[f"WB_{it['id']}"].astype(bool) & v.notna()
            wrong = (v == 0) & ~blank
            parts = ''.join(f'<div class="rg-sub">{lbl}</div>' + _names_by_class(df, m, labels)
                            for lbl, m in (('Left blank', blank), ('Answered, did not earn credit', wrong)) if m.any())
        else:
            low = v.notna() & (v < ESSAY_TARGET)
            parts = (f'<div class="rg-sub">Below Level {ESSAY_TARGET}</div>'
                     + _names_by_class(df, low, labels, extra=lambda i: f'{df.at[i, it["col"]]:g}')) if low.any() else ''
        if parts:
            tag = f' · {it["tag"]}' if it.get('tag') else ''
            cards.append(f'<div class="rg"><div class="rg-head"><b>{_esc(it["label"])}{_esc(tag)}</b> '
                         f'<span class="muted">{_esc(" ".join(str(it["question"]).split())) if it["question"] else ""}</span></div>{parts}</div>')
    classes = sorted(df['Class'].unique().tolist())
    if not cards:
        return '<p class="muted">No student is below 50% on any standard.</p>'
    return _class_filter('rg', classes) + f'<div class="rg-list" data-t="rg">{"".join(cards)}</div>'


def teacher_check_html(ctx):
    """Students to follow up with: absent, written not scored yet, MC questions left blank."""
    df = ctx.df
    labels = {i: student_label(r) for i, r in df.iterrows()}
    out = []
    absent = pd.DataFrame(df.attrs.get('absent') or [])
    if len(absent):
        al = {i: student_label(r) for i, r in absent.iterrows()}
        named = [i for i in absent.index if is_named(al[i]) or any(_present(absent.at[i, c]) for c in absent.columns if c in NAME_COLS)]
        if named:
            a = absent.loc[named].copy()
            a['Class'] = a['Class'].fillna('No class')
            out.append(f'<div class="rg"><div class="rg-head"><b>No answers entered</b> '
                       f'<span class="muted">absent or not entered yet ({len(named)})</span></div>'
                       + _names_by_class(a, pd.Series(True, index=a.index), al) + '</div>')
    pool = _written_pool(df, ctx.written)
    if any(it['entered'] for it in ctx.written) and len(pool) < len(df):
        m = ~df.index.isin(pool.index)
        out.append(f'<div class="rg"><div class="rg-head"><b>Written response not scored yet</b> '
                   f'<span class="muted">took the multiple choice ({int(m.sum())})</span></div>'
                   + _names_by_class(df, pd.Series(m, index=df.index), labels) + '</div>')
    m = df['MC_Blank'] > 0
    if m.any():
        out.append(f'<div class="rg"><div class="rg-head"><b>Left multiple-choice questions blank</b> '
                   f'<span class="muted">{int(m.sum())}</span></div>'
                   + _names_by_class(df, m, labels, extra=lambda i: f'{int(df.at[i, "MC_Blank"])} blank') + '</div>')
    if not out:
        return '<p class="muted">No follow-ups. Every student has answers and written scores.</p>'
    return _class_filter('chk', sorted(df['Class'].unique().tolist())) + f'<div class="rg-list" data-t="chk">{"".join(out)}</div>'


# ── Month-over-month trends (trends.qmd) ─────────────────────────────────────────────────
def _trend_line(exams, series, title, ytitle, ymax, fmt, colors=None, height=340):
    """series = {name: [value per exam or None]} → line chart over the exams."""
    x = [e.label for e in exams]
    fig = go.Figure()
    palette = [C['blue'], C['teal'], C['orange'], C['red'], C['purple'], C['green'], C['gray']]
    for k, (name, ys) in enumerate(series.items()):
        color = (colors or {}).get(name, palette[k % len(palette)])
        fig.add_trace(go.Scatter(
            x=x, y=ys, name=name, mode='lines+markers+text', connectgaps=False,
            line=dict(color=color, width=3), marker=dict(size=10, color=color),
            text=[fmt(v) if v is not None and not pd.isna(v) else '' for v in ys], textposition='top center',
            textfont=dict(size=11, color=color), hovertemplate=f'{name}: %{{text}}<extra>%{{x}}</extra>',
        ))
    fig.update_layout(**LAYOUT, title=title, height=height,
        legend=dict(orientation='h', y=-0.18, x=0.5, xanchor='center', yanchor='top'),
        xaxis=dict(showgrid=False, zeroline=False, type='category'),
        yaxis=dict(title=ytitle, range=[0, ymax * 1.12], showgrid=True, gridcolor='#EEEEEE', zeroline=False,
                   tickformat='.0%' if ymax == 1 else None),
    )
    return fig


def _exam_means(e):
    s = e.students
    return (s['mc'].mean(), s['crq'].mean() if 'crq' in s else None, s['essay'].mean() if 'essay' in s else None)


def trends_overview_html(exams):
    """Main page: one line for multiple choice (and one for CRQs) plus a plain sentence."""
    means = [_exam_means(e) for e in exams]
    series = {'Multiple choice': [m[0] for m in means]}
    if any(m[1] is not None and not pd.isna(m[1]) for m in means):
        series['Constructed response'] = [m[1] for m in means]
    html = to_div(_trend_line(exams, series, 'Average Score by CMA', '% correct', 1,
                              lambda v: f'{v:.0%}', {'Multiple choice': C['blue'], 'Constructed response': C['orange']}))
    if len(exams) > 1:
        a, b = means[-2][0], means[-1][0]
        word = 'up' if b - a >= 0.03 else ('down' if a - b >= 0.03 else 'about the same as')
        tail = f' {abs(b - a) * 100:.0f} points from' if word != 'about the same as' else ''
        html += (f'<p class="lead-note">On the multiple-choice questions, students averaged <b>{b:.0%}</b> on the '
                 f'{_esc(exams[-1].label)}, {word}{tail} the {_esc(exams[-2].label)} ({a:.0%}).</p>')
    return html


def trends_written_extra_html(exams):
    """Appendix: essay averages over time and the comparability caveat."""
    means = [_exam_means(e) for e in exams]
    html = ''
    if any(m[2] is not None and not pd.isna(m[2]) for m in means):
        html += to_div(_trend_line(exams, {'Short essay': [m[2] for m in means]}, 'Average Essay Rubric Score by CMA',
                                   'Average rubric score (0–5)', 5, lambda v: f'{v:.1f}', {'Short essay': C['purple']}))
    return html + ('<p class="note">Each CMA covers a different unit with different questions. A change in the '
                   'overall average can come from the test as well as from the students. The skill standards and '
                   'the students who took both CMAs give a closer comparison.</p>')


def trends_class_html(exams):
    """Main page: multiple-choice % correct by class, one line per class."""
    classes = sorted({c for e in exams for c in e.students['Class'].unique()})
    mc = {c: [(e.students.loc[e.students['Class'] == c, 'mc'].mean() if (e.students['Class'] == c).any() else None)
              for e in exams] for c in classes}
    return to_div(_trend_line(exams, mc, 'Multiple-Choice Average by Class', '% correct (multiple choice)', 1,
                              lambda v: f'{v:.0%}', {c: CLASS_COLORS.get(c, C['blue']) for c in classes}))


def trends_class_written_html(exams):
    """Appendix: written results by class over time."""
    classes = sorted({c for e in exams for c in e.students['Class'].unique()})
    html = ''
    for col, title, ytitle, ymax, fmt in (('crq', 'Constructed Response: % of Credits Earned by Class', '% of credits earned', 1, lambda v: f'{v:.0%}'),
                                          ('essay', 'Short Essay: Average Rubric Score by Class', 'Average rubric score', 5, lambda v: f'{v:.1f}')):
        ser = {c: [(e.students.loc[e.students['Class'] == c, col].mean() if col in e.students else None) for e in exams]
               for c in classes}
        ser = {c: [None if v is None or pd.isna(v) else v for v in ys] for c, ys in ser.items()}
        if any(v is not None for ys in ser.values() for v in ys):
            html += to_div(_trend_line(exams, ser, title, ytitle, ymax, fmt, {c: CLASS_COLORS.get(c, C['blue']) for c in classes}))
    return html


def trends_groups_html(exams):
    def grp(s, name):
        return {'General Ed': ~s['ELL'] & ~s['IEP'], 'IEP': s['IEP'], 'ELL': s['ELL']}[name]
    names = ['General Ed', 'IEP', 'ELL']
    ser = {}
    for n in names:
        ys = [e.students.loc[grp(e.students, n), 'mc'].mean() if grp(e.students, n).any() else None for e in exams]
        if any(y is not None for y in ys):
            ser[n] = ys
    html = to_div(_trend_line(exams, ser, 'Multiple Choice: % Correct by Student Group', '% correct', 1,
                              lambda v: f'{v:.0%}', {'General Ed': C['blue'], 'IEP': C['teal'], 'ELL': C['orange']}))
    counts = ' · '.join(f'{e.label}: IEP {int(e.students["IEP"].sum())}, ELL {int(e.students["ELL"].sum())}' for e in exams)
    return html + f'<p class="note">Number of students flagged: {counts}. Averages for small groups can change a lot from one month to the next.</p>'


def trends_skill_panels_html(exams):
    """Main page: skills tested this month, sorted into Getting stronger / About the same /
    Needs attention by the change since the skill was last tested (MC and CRQ combined)."""
    latest = exams[-1]
    def pct_by_skill(e):
        acc = {}
        for skill, kind, pct, n in e.skills:
            acc.setdefault(skill, []).append((pct, n))
        return {k: sum(p * n for p, n in v) / sum(n for _, n in v) for k, v in acc.items()}
    now = pct_by_skill(latest)
    if not now:
        return '<p class="muted">No skill standards are tagged on these CMAs.</p>'
    before = {}
    for e in exams[:-1]:
        before.update({k: (v, e.label) for k, v in pct_by_skill(e).items()})
    up, same, down, new = [], [], [], []
    for skill, p in now.items():
        if skill not in before:
            new.append((skill, p, f'{p:.0%}, first time tested'))
            continue
        b, lbl = before[skill]
        item = (skill, p, f'{b:.0%} in {lbl.split()[0]}, {p:.0%} now')
        (up if p - b >= 0.05 else down if b - p >= 0.05 else same).append(item)

    def panel(title, sub, items, color, bg):
        lis = ''.join(f'<li><div class="tk-text">{_esc(sk)}<span class="tk-q">{_esc(note)}</span></div>'
                      f'<div class="tk-pct" style="color:{color}">{p:.0%}</div>'
                      f'<div class="tk-bar"><i style="width:{p:.0%};background:{color}"></i></div></li>'
                      for sk, p, note in sorted(items, key=lambda x: x[1]))
        return (f'<div class="tk-panel" style="--accent:{color};--tint:{bg}"><div class="tk-head">'
                f'<span class="tk-title">{title}</span><span class="tk-count">{len(items)}</span></div>'
                f'<div class="tk-sub">{sub}</div><ul>{lis or "<li class=tk-empty>None</li>"}</ul></div>')
    html = ('<div class="tk-grid">'
            + panel('Higher than before', 'Up 5 or more points', up, C['teal'], '#EEF9F6')
            + panel('About the same', 'Within 5 points', same, C['orange'], '#FEF7EC')
            + panel('Lower than before', 'Down 5 or more points', down, C['red'], '#FDF1F2')
            + '</div>')
    if new:
        html += ('<p class="note">Tested for the first time: ' + '; '.join(f'{_esc(s)} ({p:.0%})' for s, p, _ in sorted(new, key=lambda x: x[1]))
                 + '.</p>')
    return html


def trends_skills_html(exams):
    """Heatmap of % correct by skill standard (rows) and CMA (columns); MC and CRQ shown separately."""
    cells = {}
    for j, e in enumerate(exams):
        for skill, kind, pct, n in e.skills:
            cells.setdefault((skill, kind), {})[j] = (pct, n)
    if not cells:
        return '<p class="muted">No skill standards are tagged on these CMAs.</p>'
    rows = sorted(cells, key=lambda k: (k[1] != 'MC', k[0]))
    ylab = [f'{s}' + ('  (CRQ)' if k == 'CRQ' else '') for s, k in rows]
    z = [[cells[r].get(j, (None, 0))[0] for j in range(len(exams))] for r in rows]
    txt = [[(f'{cells[r][j][0]:.0%}' + (f', {cells[r][j][1]}q' if r[1] == 'MC' else '')) if j in cells[r] else ''
            for j in range(len(exams))] for r in rows]
    fig = go.Figure(go.Heatmap(
        z=z, x=[e.label for e in exams], y=ylab, text=txt, texttemplate='%{text}', textfont=dict(size=12),
        colorscale=[[0, C['red']], [0.5, C['orange']], [0.7, C['teal']], [1, C['green']]], zmin=0.3, zmax=1,
        hovertemplate='%{y}<br>%{x}: %{text}<extra></extra>', xgap=3, ygap=3, showscale=False,
    ))
    fig.update_layout(**LAYOUT, title='% Correct by Skill Standard', height=max(260, 90 + 34 * len(rows)),
        xaxis=dict(side='top', showgrid=False, type='category'),
        yaxis=dict(autorange='reversed', showgrid=False, tickfont=dict(size=12), ticksuffix='  '))
    fig.update_layout(margin=dict(l=20, r=20, t=80, b=20))
    return (to_div(fig) + '<p class="note">Skill standards appear on more than one CMA, so they can be compared '
            'from month to month even though the content changes. "2q" means the cell is based on two '
            'multiple-choice questions. Cells based on one or two questions can change a lot by chance.</p>')


def trends_same_students_html(exams, detail=False):
    """Students who took consecutive CMAs, matched by name: how their MC % changed (aggregate only).
    detail=False gives the plain summary for the main page; True adds the distribution chart."""
    out = []
    for a, b in zip(exams, exams[1:]):
        if not (a.named and b.named):
            out.append(f'<p class="note">{_esc(a.label)} to {_esc(b.label)}: the score sheets do not both have '
                       'student names, so students cannot be matched between these CMAs.</p>')
            continue
        sa = a.students[a.students['label'].map(is_named)].drop_duplicates('key').set_index('key')
        sb = b.students[b.students['label'].map(is_named)].drop_duplicates('key').set_index('key')
        both = sa.index.intersection(sb.index)
        if not len(both):
            out.append(f'<p class="note">{_esc(a.label)} to {_esc(b.label)}: no students matched by name.</p>')
            continue
        d = (sb.loc[both, 'mc'] - sa.loc[both, 'mc']) * 100
        up, down = int((d >= 5).sum()), int((d <= -5).sum())
        bins = list(range(-60, 70, 10))
        counts = [int(((d >= lo) & (d < lo + 10)).sum()) for lo in bins]
        fig = go.Figure(go.Bar(
            x=[f'{lo:+d} to {lo + 10:+d}' for lo in bins], y=counts,
            marker_color=[C['red'] if lo + 10 <= 0 else (C['teal'] if lo >= 0 else C['gray']) for lo in bins],
            text=[c or '' for c in counts], textposition='outside', cliponaxis=False,
            hovertemplate='%{x} points: %{y} students<extra></extra>', showlegend=False,
        ))
        fig.update_layout(**LAYOUT, title=f'Change in Each Student’s Multiple-Choice Score, {a.label} to {b.label}', height=320,
            xaxis=dict(title='Change in % correct (points)', showgrid=False, tickangle=-35, tickfont=dict(size=10)),
            yaxis=dict(title='Students', showgrid=True, gridcolor='#EEEEEE', zeroline=False, rangemode='tozero'))
        by_cls = ''.join(
            f'<li><b>{_esc(c)}</b> <span class="muted">(n={int((sb.loc[both, "Class"] == c).sum())})</span>: '
            f'{d[sb.loc[both, "Class"] == c].mean():+.0f} points on average</li>'
            for c in sorted(sb.loc[both, 'Class'].unique()))
        if detail:
            out.append(to_div(fig) + f'<div class="callout"><div class="callout-title">{len(both)} students took both CMAs</div>'
                       f'<p style="margin:0 0 6px">Their multiple-choice score changed by {d.mean():+.1f} points on average '
                       f'(median {d.median():+.0f}). {up} went up 5 or more points, {down} went down 5 or more points, '
                       f'and {len(both) - up - down} stayed within 5 points.</p><ul>{by_cls}</ul></div>')
        else:
            out.append(f'<div class="callout"><div class="callout-title">{_esc(a.label)} to {_esc(b.label)}</div>'
                       f'<p style="margin:0"><b>{len(both)}</b> students took both CMAs. On the multiple-choice '
                       f'questions, <b>{up}</b> scored higher on the {_esc(b.label)}, <b>{down}</b> scored lower, and '
                       f'<b>{len(both) - up - down}</b> scored about the same (within 5 points).</p></div>')
    return ''.join(out)


def trends_hero_html(t, exams):
    meta = ''.join(f'<span>{_esc(e.label)} · {len(e.students)} students</span>' for e in exams)
    return f'''<header class="hero">
    <div class="hero-inner">
      <a class="home-link" href="../index.html">← All reports</a>
      <p class="eyebrow">GWHS Social Studies · Trends by Month</p>
      <h1>{_esc(t["title"])}</h1>
      <div class="meta">{meta}</div>
    </div>
  </header>
  <nav><div class="nav-inner"></div></nav>'''
