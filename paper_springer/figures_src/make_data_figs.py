"""Data figures and table inputs for the paper, read only from saved result files (no numbers typed by hand except where a
comment names the saved text file they come from). Usage (any dir):
    <nnv python> make_data_figs.py
Writes manuscript/Fig2.pdf, Fig4.pdf, Fig5.pdf, Fig6.pdf, Fig8.pdf, Fig9.pdf and notes/data_tables.json."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import figstyle as fs  # noqa: E402
from figstyle import ARM, NAME, NPG, plt  # noqa: E402

R = fs.ROOT / 'results'
NOTES = fs.ROOT / 'paper_springer' / 'notes'
(fs.ROOT / 'paper_springer' / 'figures_src' / 'png').mkdir(parents=True, exist_ok=True)
fs.setup()
data = {}


def rd(p):
    return pd.read_csv(R / p, index_col=0)


def block(txt, header, stop='\n\n'):
    """Rows of a whitespace table printed by the analysis scripts, after the line `header`."""
    part = txt.split(header, 1)[1].split(stop, 1)[0]
    return [ln for ln in part.strip('\n').split('\n')[1:] if ln.strip()]


def delta_row(txt, header, name):
    """(mean Δ, CI low, CI high) for the row starting with `name` in the block under `header`."""
    for ln in block(txt, header):
        if ln.strip().startswith(name):
            nums = re.findall(r'-?\d+\.\d+(?:e-?\d+)?', ln[len(name) + ln.index(name):])
            return float(nums[2]), float(nums[3]), float(nums[4])
    raise KeyError(name)


# ---------------------------------------------------------------- Table 2 / Fig 2: sites, scans, label availability
def site_table():
    subj = pd.read_csv(fs.ROOT / 'data' / 'prepared' / 'subjects.csv', keep_default_na=False)
    site_of = json.loads((R / 'phase1' / 'SA_fedclasp_s0' / 'run' / 'sites.json').read_text())['site_of']
    subj = subj[subj.id.isin(site_of)].assign(site=lambda d: d.id.map(site_of))
    rows = {}
    for s, d in subj.groupby('site'):
        age = pd.to_numeric(d.meta_age, errors='coerce')
        man = d.meta_manufacturer.str.lower().replace('', 'unknown')
        top = man.value_counts()
        rows[s] = dict(train=int((d.split == 'train').sum()), val=int((d.split == 'val').sum()),
                       test=int((d.split == 'test').sum()), age_median=float(age.median()),
                       age_q1=float(age.quantile(.25)), age_q3=float(age.quantile(.75)),
                       female=float((d.meta_gender == 'f').mean()), top_vendor=top.index[0],
                       top_vendor_share=float(top.iloc[0] / len(d)), n=len(d))
    return rows


def label_counts():
    sys.path.insert(0, str(fs.ROOT))
    import yaml
    from train import resolve_label_sets
    ids = json.loads((fs.ROOT / 'data' / 'prepared' / 'classes.json').read_text())  # {name: id}
    names = [n for n, _ in sorted(ids.items(), key=lambda kv: kv[1])]
    assert names[0] == 'background' and len(names) == 118
    groups = yaml.safe_load((fs.ROOT / 'configs' / 'label_sets' / 'groups.yaml').read_text())
    gsets = resolve_label_sets({'groups': groups, 'sites': {g: ['@' + g] for g in groups}}, list(groups), names)
    assert sum(len(v) for v in gsets.values()) == 117
    out = {'group_size': {g: len(v) for g, v in gsets.items()}}
    for key, f, sites in [('P1', 'sa_p1.yaml', ['J', 'other', 'unknown']), ('P2', 'sa_p2.yaml', ['J', 'other', 'unknown']),
                          ('P4', 'sa_p4.yaml', ['J', 'other', 'unknown']),
                          ('SB', 'sb.yaml', ['totalseg', 'amos', 'kits23', 'pediatric'])]:
        ls = resolve_label_sets(str(fs.ROOT / 'configs' / 'label_sets' / f), sites, names)
        out[key] = {s: {g: len(ls[s] & gs) for g, gs in gsets.items()} | {'total': len(ls[s])} for s in sites}
    return out


def fig2(sites, labels):
    fig = plt.figure(figsize=(fs.FULL, 52 * fs.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.6], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    order = [('J', 'S-A site J'), ('other', 'S-A site O'), ('unknown', 'S-A site U'),
             ('totalseg', 'S-B TotalSegmentator'), ('amos', 'S-B AMOS'), ('kits23', 'S-B KiTS23'),
             ('pediatric', 'S-B Pediatric-CT-SEG')]
    sb = data['sb_counts']
    y = np.arange(len(order))[::-1]
    for yi, (k, lab) in zip(y, order):
        c = sites[k] if k in sites else sb[k]
        left = 0
        for part, col in [('train', NPG['navy']), ('val', NPG['cyan']), ('test', NPG['red'])]:
            ax.barh(yi, c[part], left=left, color=col, height=0.62, lw=0)
            left += c[part]
        ax.text(left + 25, yi, f"{left:,}", va='center', fontsize=7)
    ax.set_yticks(y, [lab for _, lab in order])
    ax.set_xlabel('CT scans')
    ax.set_xlim(0, 2150)
    ax.axhline(3.5, color=fs.GRID, lw=0.6)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NPG['navy'], label='train'), Patch(color=NPG['cyan'], label='validation'),
                       Patch(color=NPG['red'], label='test')], loc='lower right', ncol=1, handlelength=1, fontsize=7)
    fs.panel(ax, 'a', x=-0.62)

    ax = fig.add_subplot(gs[1])
    grp = ['musculoskeletal', 'neuro', 'thorax', 'thoracic_vessels', 'abdomen', 'abdominal_vessels']
    cols = [('P1', 'J', 'J'), ('P1', 'other', 'O'), ('P1', 'unknown', 'U'), ('SB', 'totalseg', 'TS'),
            ('SB', 'amos', 'AMOS'), ('SB', 'kits23', 'KiTS'), ('SB', 'pediatric', 'Ped')]
    size = labels['group_size']
    M = np.array([[labels[p][s][g] / size[g] for (p, s, _) in cols] for g in grp])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('npg', ['#FFFFFF', NPG['lteal'], NPG['teal']])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    for i, g in enumerate(grp):
        for j, (p, s, _) in enumerate(cols):
            n = labels[p][s][g]
            ax.text(j, i, str(n) if n else '–', ha='center', va='center', fontsize=7,
                    color='white' if M[i, j] > 0.75 else fs.INK)
    ax.set_xticks(range(len(cols)), [c + '\n(' + str(labels[p][s]['total']) + ')' for p, s, c in cols])
    ax.set_yticks(range(len(grp)), [f'{fs.GROUP[g]} ({size[g]})' for g in grp])
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.axvline(2.5, color=fs.INK, lw=0.8)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(grp)), minor=True)
    ax.grid(which='minor', color='white', lw=1.2)
    ax.tick_params(which='minor', length=0)
    ax.text(1, -0.95, 'S-A (protocol P1)', ha='center', fontsize=7.5, fontweight='bold')
    ax.text(4.5, -0.95, 'S-B (real federation)', ha='center', fontsize=7.5, fontweight='bold')
    fs.panel(ax, 'b', x=-0.47)
    fs.save(fig, 'Fig2')


# ---------------------------------------------------------------- Fig 4: automatic vs prompted, annotated vs not
def fig4():
    t2 = rd('phase2_summary/tables/table2_main.csv')
    t4 = rd('phase2_summary/tables/table4_partial_labels.csv')
    arms = sorted(t2.index, key=lambda a: fs.mean_sd(t2.loc[a, 'auto Dice'])[0])
    fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 62 * fs.MM), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.08))
    ax = axs[0]
    y = np.arange(len(arms))
    for yi, a in zip(y, arms):
        col, mk = ARM[NAME[a]]
        for key, face, off in [('auto Dice', col, 0), ('box3d Dice', 'white', 0), ('oracle Dice', 'white', 0)]:
            m, s = fs.mean_sd(t2.loc[a, key])
            style = dict(auto=dict(marker=mk, ms=5, mfc=col, mec=col), box3d=dict(marker='|', ms=7, mec=fs.MUTED),
                         oracle=dict(marker=mk, ms=5, mfc='white', mec=col))[key.split()[0]]
            ax.errorbar(m, yi + off, xerr=s, fmt='none', ecolor=col if key == 'auto Dice' else fs.MUTED, elinewidth=0.7,
                        capsize=1.5)
            ax.plot(m, yi + off, ls='none', **style)
        ma = fs.mean_sd(t2.loc[a, 'auto Dice'])[0]
        mo = fs.mean_sd(t2.loc[a, 'oracle Dice'])[0]
        ax.plot([ma, mo], [yi, yi], color=col, lw=0.5, alpha=0.35, zorder=0)
    ax.set_yticks(y, [NAME[a] for a in arms])
    ax.set_xlim(0, 0.92)
    ax.set_xlabel('Dice per patient (S-A test set, 109 scans)')
    ax.grid(axis='x')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', mfc=fs.INK, mec=fs.INK, ms=4.5, label='automatic'),
                       Line2D([], [], marker='|', ls='none', mec=fs.MUTED, ms=7, label='one 3D box per structure'),
                       Line2D([], [], marker='o', ls='none', mfc='white', mec=fs.INK, ms=4.5, label='oracle slice boxes')],
              loc='lower left', bbox_to_anchor=(0.0, 1.0), fontsize=7, ncol=3, handletextpad=0.3, columnspacing=1.0)
    fs.panel(ax, 'a', x=-0.30, y=1.08)

    ax = axs[1]
    for yi, a in zip(y, arms):
        col, mk = ARM[NAME[a]]
        ma, sa = fs.mean_sd(t4.loc[a, 'auto: annotated'])
        mn, sn = fs.mean_sd(t4.loc[a, 'auto: not annotated'])
        ax.plot([mn, ma], [yi, yi], color=col, lw=1.2, alpha=0.6)
        ax.plot(ma, yi, marker=mk, ms=5, mfc=col, mec=col, ls='none')
        ax.plot(mn, yi, marker=mk, ms=5, mfc='white', mec=col, ls='none')
    ax.set_yticks(y, [])
    ax.set_xlim(-0.02, 0.56)
    ax.set_xlabel('Automatic Dice per patient')
    ax.grid(axis='x')
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', mfc=fs.INK, mec=fs.INK, ms=4.5,
                              label="annotated at the scan's site"),
                       Line2D([], [], marker='o', ls='none', mfc='white', mec=fs.INK, ms=4.5,
                              label='annotated only at other sites')], loc='lower left', bbox_to_anchor=(0.0, 1.0),
              fontsize=7, ncol=2, handletextpad=0.3, columnspacing=1.0)
    fs.panel(ax, 'b', x=-0.02, y=1.08)
    fs.save(fig, 'Fig4')
    data['fig4_order'] = arms


# ---------------------------------------------------------------- Fig 5: decomposition ladder and by group
def fig5():
    d1 = rd('phase2_dx/tables/dx1_mode_dice.csv')
    d3 = pd.read_csv(R / 'phase2_dx/tables/dx3_by_group.csv')
    fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 58 * fs.MM), gridspec_kw=dict(width_ratios=[1, 1.25], wspace=0.55))
    ax = axs[0]
    modes = ['auto Dice', 'auto_P Dice', 'auto_B Dice', 'auto_PB Dice', 'oracle Dice']
    lab = ['automatic', '+ true\npresence', '+ true\nboxes', '+ both', 'oracle\nprompts']
    x = np.arange(len(modes))
    for arm, name in [('Centralised', 'Centralised'), ('FedCLASP', 'FedCLASP'), ('FedAvg', 'FedAvg')]:
        col, mk = ARM[name]
        v = [fs.mean_sd(d1.loc[arm, m]) for m in modes]
        ax.errorbar(x, [a for a, _ in v], yerr=[b for _, b in v], color=col, marker=mk, ms=4.5, lw=1.0, capsize=1.5,
                    label=name)
    ax.set_xticks(x, lab)
    ax.set_ylim(0.2, 0.9)
    ax.set_ylabel('Dice per patient')
    ax.grid(axis='y')
    ax.legend(loc='lower right', fontsize=7)
    fs.panel(ax, 'a', x=-0.2)

    ax = axs[1]
    groups = ['ribs and vertebrae', 'abdominal_vessels', 'thoracic_vessels', 'abdomen', 'musculoskeletal', 'thorax', 'neuro']
    yy = np.arange(len(groups))[::-1]
    h = 0.36
    for k, (arm, off) in enumerate([('FedCLASP', h / 2), ('Centralised', -h / 2)]):
        sub = d3[d3.arm == arm].set_index('group')
        p = sub.loc[groups, 'presence share'].values
        b = sub.loc[groups, 'box share'].values
        auto = sub.loc[groups, 'auto'].values
        ax.barh(yy + off, auto, height=h, color='white', ec=fs.MUTED, lw=0.5, hatch='' if k == 0 else '')
        ax.barh(yy + off, p, left=auto, height=h, color=NPG['salmon'] if k == 0 else NPG['lteal'], lw=0)
        ax.barh(yy + off, b, left=auto + p, height=h, color=NPG['red'] if k == 0 else NPG['teal'], lw=0)
        for yi, a, pp, bb in zip(yy + off, auto, p, b):
            ax.text(1.0, yi, f'{bb / (pp + bb):.0%}', va='center', ha='right', fontsize=6.5,
                    color=NPG['red'] if k == 0 else NPG['teal'])
    ax.set_yticks(yy, [fs.GROUP[g] for g in groups])
    ax.set_xlim(0, 1.0)
    ax.text(1.0, len(groups) - 0.35, 'box share', ha='right', va='bottom', fontsize=6.5, color=fs.MUTED)
    ax.set_xlabel('Dice per patient')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(fc='white', ec=fs.MUTED, label='automatic'),
                       Patch(color=NPG['salmon'], label='presence (FedCLASP)'), Patch(color=NPG['red'], label='boxes (FedCLASP)'),
                       Patch(color=NPG['lteal'], label='presence (centralised)'),
                       Patch(color=NPG['teal'], label='boxes (centralised)')],
              loc='upper center', fontsize=6.5, ncol=3, bbox_to_anchor=(0.42, -0.2), handlelength=1, columnspacing=0.8)
    fs.panel(ax, 'b', x=-0.38)
    fs.save(fig, 'Fig5')


# ---------------------------------------------------------------- Fig 6: where automatic masks land
def fig6():
    c1 = pd.read_csv(R / 'phase2_conf/tables/conf1_categories.csv')
    c2 = pd.read_csv(R / 'phase2_conf/tables/conf2_by_group.csv')
    cats = ['right structure', 'neighbouring level', 'another structure', 'background', 'missed']
    ccol = {'right structure': NPG['teal'], 'neighbouring level': NPG['red'], 'another structure': NPG['salmon'],
            'background': NPG['beige'], 'missed': '#BDBDBD'}
    clab = {'right structure': 'right structure', 'neighbouring level': 'neighbouring rib/vertebra level',
            'another structure': 'another structure', 'background': 'background', 'missed': 'missed'}
    fig, axs = plt.subplots(1, 2, figsize=(fs.FULL, 56 * fs.MM), gridspec_kw=dict(width_ratios=[1, 1], wspace=0.62))
    ax = axs[0]
    rows = [('Centralised', 'oracle', 'Centralised, oracle prompts'), ('Centralised', 'auto_B', 'Centralised, true boxes'),
            ('Centralised', 'auto_P', 'Centralised, true presence'), ('Centralised', 'auto', 'Centralised'),
            ('FedAvg', 'auto', 'FedAvg'), ('FedCLASP', 'auto 3D', 'FedCLASP, 3D self-prompting'),
            ('FedCLASP', 'auto', 'FedCLASP')]
    for yi, (arm, mode, lab) in enumerate(rows):
        r = c1[(c1.arm == arm) & (c1['mode'] == mode)].iloc[0]
        left = 0
        for c in cats:
            v = r[c]
            ax.barh(yi, v, left=left, color=ccol[c], height=0.66, lw=0)
            if v >= 7:
                ax.text(left + v / 2, yi, f'{v:.0f}', ha='center', va='center', fontsize=6.5,
                        color='white' if c in ('right structure', 'neighbouring level') else fs.INK)
            left += v
    ax.set_yticks(range(len(rows)), [r[2] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel('Present structures (%)')
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=ccol[c], label=clab[c]) for c in cats], loc='lower center', ncol=5, fontsize=7,
               bbox_to_anchor=(0.5, 0.94), handlelength=1)
    fs.panel(ax, 'a', x=-0.62)

    ax = axs[1]
    groups = ['ribs and vertebrae', 'musculoskeletal', 'abdominal_vessels', 'thoracic_vessels', 'abdomen', 'thorax', 'neuro']
    sub = c2[(c2.arm == 'FedCLASP') & (c2['mode'] == 'auto')].set_index('group')
    for yi, g in enumerate(groups[::-1]):
        left = 0
        for c in cats:
            v = sub.loc[g, c]
            ax.barh(yi, v, left=left, color=ccol[c], height=0.66, lw=0)
            if v >= 7:
                ax.text(left + v / 2, yi, f'{v:.0f}', ha='center', va='center', fontsize=6.5,
                        color='white' if c in ('right structure', 'neighbouring level') else fs.INK)
            left += v
    ax.set_yticks(range(len(groups)), [fs.GROUP[g] for g in groups[::-1]])
    ax.set_xlim(0, 100)
    ax.set_xlabel('Present structures, FedCLASP automatic (%)')
    fs.panel(ax, 'b', x=-0.5)
    fs.save(fig, 'Fig6')


# ---------------------------------------------------------------- Fig 8: better localisers
def fig8():
    d4 = rd('phase2_dx/tables/dx4_auto3d.csv')
    d5 = rd('phase2_dx/tables/dx5_pred3d.csv')
    bf = rd('phase2_b3f/tables/b3_pred3d.csv')
    bc = rd('phase2_b3c/tables/b3_pred3d.csv')
    steps = ['2D\nmaps', '3D\nself-\nprompt', 'FedAvg\n-3D', 'ConDist\nFL-3D', 'central\nnnU-\nNet', 'true\nboxes']
    # revision (M4): TotalSegmentator boxes for the ribs and vertebrae only and for all structures, on all 109 test scans
    tsf = R / 'revision/tables/rv6_sa_localiser.csv'
    ts = pd.read_csv(tsf, header=[0, 1], index_col=[0, 1]).loc['109 test scans'] if tsf.exists() else None
    if ts is not None:
        steps = ['2D\nmaps', '3D\nself-\nprompt', 'Fed-\nAvg\n3D', 'Con-\nDist\nFL-3D', 'TS\nribs +\nvert.', 'TS\nall',
                 'central\nnnU-\nNet', 'true\nboxes']
    fig, ax = plt.subplots(figsize=(fs.COL, 62 * fs.MM))
    x = np.arange(len(steps))
    lo3, hi3 = bf.loc['FedCLASP', 'SA3D_fedavg itself'], bc.loc['FedCLASP', 'SA3D_condist itself']
    ax.axhspan(lo3 - 0.002, hi3 + 0.002, color=NPG['cyan'], alpha=0.35, lw=0)
    ax.text(-0.3, hi3 + 0.02, f'federated 3D models alone ({lo3:.3f}, {hi3:.3f})', fontsize=6.5, color=NPG['navy'])
    ax.axhline(0.8648, ls='-.', lw=0.8, color=NPG['teal'])
    ax.text(-0.3, 0.8648 + 0.017, 'central nnU-Net alone (0.865)', fontsize=6.5, color=NPG['teal'])
    for arm in ['Centralised', 'FedCLASP', 'FedAvg']:
        col, mk = ARM[arm]
        v = [d4.loc[arm, 'auto per slice'], d4.loc[arm, 'auto 3D'], bf.loc[arm, 'pred3d (SA3D_fedavg boxes)'],
             bc.loc[arm, 'pred3d (SA3D_condist boxes)'], d5.loc[arm, 'pred3d'], d5.loc[arm, 'auto_PB']]
        if ts is not None:
            v[4:4] = [ts.loc[f'SAM, {arm}', ('all structures', m)] for m in ('TS boxes for ribs and vertebrae', 'TS boxes for all')]
        ax.plot(x, v, marker=mk, color=col, ms=4, lw=1.0, label=arm)
    ax.set_xticks(x, steps, fontsize=6.8 if ts is None else 6.3)
    ax.set_xlabel('Source of the boxes given to SAM')
    ax.set_ylabel('Dice per patient')
    ax.set_ylim(0.2, 0.93)
    ax.grid(axis='y')
    if ts is None:
        ax.legend(loc='lower right', fontsize=6.8, title='SAM trained by', title_fontsize=6.8, bbox_to_anchor=(1.0, 0.1))
    else:  # between the 3D band and the nnU-Net line, clear of the TotalSegmentator points
        ax.legend(loc='upper left', fontsize=6.5, title='SAM trained by', title_fontsize=6.5, bbox_to_anchor=(0.0, 0.89))
    fs.save(fig, 'Fig8')


# ---------------------------------------------------------------- Fig 9: label structure, real federation, gradients
def fig9():
    p4 = (NOTES / 'p4_cm_out.txt').read_text(encoding='utf-8')
    na = (NOTES / 'new_arms_out.txt').read_text(encoding='utf-8')
    p2 = (R / 'phase2_summary_sb_p2' / 'full339.txt').read_text(encoding='utf-8')
    sb3 = rd('phase2_summary_sb_full/tables/tableSB3_fedclasp_vs_arms.csv')
    t3sa = rd('phase2_summary/tables/table3_primary_endpoint.csv')
    fig = plt.figure(figsize=(fs.FULL, 52 * fs.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.7, 1], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    rows = []
    d, lo, hi = t3sa.loc['SA_fedclasp − SA_fedavg', ['mean Δ Dice', '95% CI low', '95% CI high']]
    rows.append(('S-A, P1: groups shared by two sites', d, lo, hi, 'sim'))
    d, lo, hi = delta_row(na, 'auto mode\n', 'SA_fedclasp_p2 − SA_fedavg_p2')
    rows.append(('S-A, P2: every structure at one site', d, lo, hi, 'sim'))
    txt = p4.split('## P4', 1)[1]
    d, lo, hi = delta_row(txt, 'auto mode\n', 'SA_fedavg_p4 − SA_fedclasp_p4')  # printed as FedAvg − FedCLASP
    rows.append(('S-A, P4: S-B label sets on S-A scans', -d, -hi, -lo, 'sim'))
    d, lo, hi = sb3.loc['SB_fedclasp − SB_fedavg', ['mean Δ Dice', '95% CI low', '95% CI high']]
    rows.append(('S-B: real datasets, real label sets', d, lo, hi, 'real'))
    txt = p2.split('auto mode — all structures', 1)[1]
    d, lo, hi = delta_row('X\n' + txt, 'X\n', 'SB_fedavg_p2 − SB_fedclasp_p2')  # printed as FedAvg − FedCLASP
    rows.append(('S-B, P2: every structure at one site', -d, -hi, -lo, 'real'))
    # revision (M7): under P2, against FedAvg given FedCLASP's compute
    rv9 = R / 'revision/tables/rv9_p2_compute.csv'
    t9 = pd.read_csv(rv9, index_col=[0, 1, 2]) if rv9.exists() else pd.DataFrame()
    for scen, kind, after in (('S-A', 'sim', 'S-A, P2: every structure at one site'),
                              ('S-B', 'real', 'S-B, P2: every structure at one site')):
        if (scen, 'all', 'FedCLASP − FedAvg-cm-P2') in t9.index:
            r = t9.loc[(scen, 'all', 'FedCLASP − FedAvg-cm-P2')]
            rows.insert([x[0] for x in rows].index(after) + 1,
                        (f'{scen}, P2: against FedAvg at equal compute', r.difference, r.lo, r.hi, kind))
    fig.set_size_inches(fs.FULL, (52 + 7 * max(0, len(rows) - 5)) * fs.MM)
    data['fig9_deltas'] = rows
    yy = np.arange(len(rows))[::-1]
    for yi, (lab, d, lo, hi, kind) in zip(yy, rows):
        face = NPG['red'] if kind == 'real' else 'white'
        ax.errorbar(d, yi, xerr=[[d - lo], [hi - d]], fmt='o', mfc=face, mec=NPG['red'], ecolor=NPG['red'], ms=5,
                    capsize=2, elinewidth=0.9)
        ax.text(hi + 0.004, yi + 0.18, f'{d:+.3f}', va='center', ha='left', fontsize=6.8, color=fs.MUTED)
    ax.axvline(0, color=fs.INK, lw=0.6)
    ax.set_yticks(yy, [r[0] for r in rows])
    ax.set_xlim(-0.075, 0.11)
    ax.set_xlabel('FedCLASP − FedAvg, automatic Dice per patient')
    ax.grid(axis='x')
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker='o', ls='none', mfc='white', mec=NPG['red'], label='TotalSegmentator sites (S-A)'),
                       Line2D([], [], marker='o', ls='none', mfc=NPG['red'], mec=NPG['red'], label='four datasets (S-B)')],
              loc='lower left', bbox_to_anchor=(0.0, 1.0), ncol=2, fontsize=7)
    fs.panel(ax, 'a', x=-0.62, y=1.06)

    ax = fig.add_subplot(gs[1])
    g = pd.read_csv(R / 'phase2_grad/tables/grad_alignment_per_structure.csv')
    pos = []
    for k, (arm, sc, col) in enumerate([('SA_fedavg', 'SA', NPG['navy']), ('SA_fedclasp', 'SA', NPG['red']),
                                        ('SB_fedavg', 'SB', NPG['navy']), ('SB_fedclasp', 'SB', NPG['red'])]):
        v = g[(g.arm == arm)].alignment.dropna().values
        xk = k + (0.5 if sc == 'SB' else 0)
        bp = ax.boxplot(v, positions=[xk], widths=0.6, patch_artist=True, showfliers=False,
                        medianprops=dict(color=fs.INK, lw=0.9), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        bp['boxes'][0].set(facecolor='white', edgecolor=col, lw=0.9)
        rng = np.random.default_rng(k)
        ax.plot(xk + rng.uniform(-0.16, 0.16, len(v)), v, 'o', ms=1.6, color=col, alpha=0.65)
        pos.append(xk)
    ax.set_xticks([np.mean(pos[:2]), np.mean(pos[2:])], ['S-A (P1)', 'S-B'])
    ax.set_ylabel('Cross-site gradient alignment')
    ax.set_ylim(-0.15, 1.32)
    ax.grid(axis='y')
    ax.legend(handles=[Line2D([], [], color=NPG['navy'], lw=1.5, label='FedAvg'),
                       Line2D([], [], color=NPG['red'], lw=1.5, label='FedCLASP')], loc='lower left', fontsize=7)
    fs.panel(ax, 'b', x=-0.3, y=1.06)
    fs.save(fig, 'Fig9')


if __name__ == '__main__':
    sites = site_table()
    # S-B scan counts per dataset: from the S-B run's site_of and the S-B split recorded in its evaluation
    data['sa_sites'] = sites
    sbj = json.loads((R / 'phase1' / 'SB_fedclasp_s0' / 'run' / 'sites.json').read_text())
    data['sb_site_of_counts'] = pd.Series(sbj['site_of']).value_counts().to_dict()
    sbc = json.loads((NOTES / 'sb_counts.json').read_text())
    data['sb_counts'] = sbc
    labels = label_counts()
    data['labels'] = labels
    fig2(sites, labels)
    fig4()
    fig5()
    fig6()
    fig8()
    fig9()
    (NOTES / 'data_tables.json').write_text(json.dumps(data, indent=1, default=str), encoding='utf-8')
    print(json.dumps({k: data[k] for k in ['sa_sites', 'sb_site_of_counts', 'labels']}, indent=1, default=str)[:4000])
    print(data['fig9_deltas'])
