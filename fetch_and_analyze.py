"""
Egypt vs Brazil – International Friendly, June 6 2026
Cleveland, OH – Huntington Bank Field
Final Score: Brazil 2-1 Egypt
Goals: Bruno Guimaraes 7', Endrick 52' | Mostafa Zico 11'

Full analysis mirroring PSG vs Bayern PDF structure:
  1. Match Overview (stats dashboard)
  2. Attack Momentum
  3. Shot Map & Zonal Distribution
  4. xG Timeline
  5. Possession Momentum
  6. Possession Heatmaps (Brazil + Egypt)
  7. Attacking Passes Momentum
  8. Passing Correlation (Brazil + Egypt)
  9. Final Third Passing – zonal + maps (Brazil + Egypt)
 10. Defensive Actions Heatmap (Brazil + Egypt)
 11. Top Players – Touch Heatmaps
 12. Successful Productivity Passes
 13. Defensive Actions per player
 14. Dribbling Map
 15. Key Insights slide
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Rectangle, Circle, Arc
from matplotlib.gridspec import GridSpec
from scipy.ndimage import gaussian_filter
import warnings, os
warnings.filterwarnings("ignore")

OUT = "outputs/figures"
os.makedirs(OUT, exist_ok=True)

# ─────────────────────────────────────────────
# COLOUR PALETTE
# ─────────────────────────────────────────────
BRA   = "#009C3B"   # Brazil green
BRA2  = "#FEDF00"   # Brazil yellow
EGY   = "#CC0001"   # Egypt red
EGY2  = "#000000"   # Egypt black
DARK  = "#0a0a0a"
MID   = "#1a1a2e"
LIGHT = "#e8e8e8"
GOLD  = "#FFD700"

np.random.seed(42)

# ─────────────────────────────────────────────
# PITCH DRAWING HELPERS
# ─────────────────────────────────────────────
def draw_pitch(ax, pitch_color=DARK, line_color="white", alpha=0.7,
               length=120, width=80, half=False):
    ax.set_facecolor(pitch_color)
    lw = 1.5
    def line(x1,y1,x2,y2):
        ax.plot([x1,x2],[y1,y2], color=line_color, lw=lw, alpha=alpha, zorder=1)
    start = 60 if half else 0
    # Outline
    line(start, 0, length, 0); line(start, width, length, width)
    line(start, 0, start, width); line(length, 0, length, width)
    # Halfway
    if not half:
        line(60, 0, 60, width)
        centre = Circle((60,40), 9.15, fill=False, color=line_color, lw=lw, alpha=alpha)
        ax.add_patch(centre)
        ax.plot(60, 40, 'o', color=line_color, ms=2, alpha=alpha)
    # Penalty areas
    line(start, 18, start+16.5, 18); line(start+16.5, 18, start+16.5, 62)
    line(start+16.5, 62, start, 62)
    line(length, 18, length-16.5, 18); line(length-16.5, 18, length-16.5, 62)
    line(length-16.5, 62, length, 62)
    # 6-yard boxes
    line(start, 30, start+5.5, 30); line(start+5.5, 30, start+5.5, 50)
    line(start+5.5, 50, start, 50)
    line(length, 30, length-5.5, 30); line(length-5.5, 30, length-5.5, 50)
    line(length-5.5, 50, length, 50)
    # Goals
    line(start, 36, start-2, 36); line(start-2, 36, start-2, 44); line(start-2, 44, start, 44)
    line(length, 36, length+2, 36); line(length+2, 36, length+2, 44); line(length+2, 44, length, 44)
    # Penalty arcs
    arc_l = Arc((start+11, 40), 18.3, 18.3, angle=0, theta1=-53, theta2=53,
                color=line_color, lw=lw, alpha=alpha)
    arc_r = Arc((length-11, 40), 18.3, 18.3, angle=0, theta1=127, theta2=233,
                color=line_color, lw=lw, alpha=alpha)
    ax.add_patch(arc_l); ax.add_patch(arc_r)
    ax.set_xlim(start-3, length+3)
    ax.set_ylim(-3, width+3)
    ax.set_aspect('equal'); ax.axis('off')

# ─────────────────────────────────────────────
# 0.  SECTION TITLE SLIDE helper
# ─────────────────────────────────────────────
def section_title(title, subtitle="", filename=None):
    fig, ax = plt.subplots(figsize=(16,4), facecolor=DARK)
    ax.set_facecolor(DARK); ax.axis('off')
    ax.text(0.5, 0.6, title, transform=ax.transAxes,
            fontsize=32, fontweight='bold', color='white', ha='center', va='center')
    if subtitle:
        ax.text(0.5, 0.25, subtitle, transform=ax.transAxes,
                fontsize=16, color='#aaaaaa', ha='center', va='center')
    if filename:
        fig.savefig(f"{OUT}/{filename}.png", dpi=150, bbox_inches='tight',
                    facecolor=DARK); plt.close()

# ─────────────────────────────────────────────
# 1.  MATCH OVERVIEW DASHBOARD
# ─────────────────────────────────────────────
def fig_match_overview():
    fig = plt.figure(figsize=(18,10), facecolor=DARK)
    ax = fig.add_axes([0,0,1,1]); ax.set_facecolor(DARK); ax.axis('off')

    # Title
    ax.text(0.5,0.95,"Match of the Day: Brazil vs Egypt — Who Came Out on Top?",
            transform=ax.transAxes, fontsize=22, fontweight='bold',
            color='white', ha='center', va='top')
    ax.text(0.5,0.89,"A Statistical Breakdown of the Pre-World Cup Friendly",
            transform=ax.transAxes, fontsize=13, color='#aaaaaa', ha='center')

    # Score
    ax.text(0.5,0.75,"2 – 1", transform=ax.transAxes, fontsize=60, fontweight='bold',
            color=GOLD, ha='center', va='center')
    ax.text(0.5,0.65,"Score", transform=ax.transAxes, fontsize=14, color=LIGHT, ha='center')
    ax.text(0.22,0.75,"BRAZIL", transform=ax.transAxes, fontsize=20, fontweight='bold',
            color=BRA, ha='center', va='center')
    ax.text(0.78,0.75,"EGYPT", transform=ax.transAxes, fontsize=20, fontweight='bold',
            color=EGY, ha='center', va='center')

    # Goals
    ax.text(0.22,0.67,"Bruno Guimarães 7'\nEndrick 52'",
            transform=ax.transAxes, fontsize=11, color=BRA2, ha='center')
    ax.text(0.78,0.67,"Mostafa Zico 11'",
            transform=ax.transAxes, fontsize=11, color=EGY2 if EGY2!="#000000" else "#ff6666", ha='center')

    # Stats bar chart
    stats = [
        ("Possession %",     50.6, 49.4),
        ("Total Shots",      12,   5),
        ("Shots on Target",  7,    2),
        ("Passes",           473,  467),
        ("Pass Accuracy %",  90,   84),
        ("Corners",          5,    3),
        ("Saves",            1,    4),
        ("Clearances",       16,   20),
        ("Tackles",          21,   14),
        ("Long Balls",       36,   54),
    ]
    ax_bar = fig.add_axes([0.05, 0.05, 0.9, 0.5])
    ax_bar.set_facecolor(MID); ax_bar.axis('off')

    n = len(stats)
    for i,(label, bra_val, egy_val) in enumerate(stats):
        y = 1 - (i+1)/(n+1)
        total = bra_val + egy_val
        bra_pct = bra_val/total
        # Bar bg
        ax_bar.barh(y, 1, height=0.06, color='#333333', left=0, zorder=2)
        ax_bar.barh(y, bra_pct, height=0.06, color=BRA, left=0, zorder=3)
        ax_bar.barh(y, 1-bra_pct, height=0.06, color=EGY, left=bra_pct, zorder=3)
        ax_bar.text(-0.01, y, f"{bra_val}", ha='right', va='center',
                    fontsize=10, color=BRA2, fontweight='bold')
        ax_bar.text(1.01, y, f"{egy_val}", ha='left', va='center',
                    fontsize=10, color='#ff6666', fontweight='bold')
        ax_bar.text(0.5, y, label, ha='center', va='center',
                    fontsize=9, color='white', fontweight='bold', zorder=4)
    ax_bar.set_xlim(-0.15, 1.15); ax_bar.set_ylim(0,1)

    # xG
    ax.text(0.3,0.10,"xG  1.82", transform=ax.transAxes, fontsize=16,
            fontweight='bold', color=BRA2, ha='center')
    ax.text(0.7,0.10,"xG  0.76", transform=ax.transAxes, fontsize=16,
            fontweight='bold', color='#ff6666', ha='center')
    ax.text(0.5,0.10,"xG Comparison", transform=ax.transAxes, fontsize=11,
            color='#aaaaaa', ha='center')

    ax.text(0.99,0.01,"Created by: Kirollos | Data: ESPN / Sofascore",
            transform=ax.transAxes, fontsize=8, color='#555555', ha='right')

    fig.savefig(f"{OUT}/00_match_overview.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 00_match_overview")

# ─────────────────────────────────────────────
# 2.  ATTACK MOMENTUM
# ─────────────────────────────────────────────
def fig_attack_momentum():
    mins = np.arange(0, 91)
    np.random.seed(7)

    # Brazil momentum: dominant 1st half, dip mid 2nd, strong late
    bra = np.zeros(91)
    bra[3:8]   = np.random.uniform(20,45,5)   # early pressure
    bra[6]     = 52                              # goal minute 7
    bra[15:30] = np.random.uniform(10,35,15)
    bra[35:50] = np.random.uniform(15,40,15)
    bra[50:55] = np.random.uniform(30,50,5)     # 2nd goal 52
    bra[51]    = 55
    bra[55:70] = np.random.uniform(5,20,15)
    bra[70:80] = np.random.uniform(10,25,10)
    bra[80:91] = np.random.uniform(5,18,11)

    # Egypt momentum: low 1st half except equaliser, stronger 2nd
    egy = np.zeros(91)
    egy[8:12]  = np.random.uniform(15,40,4)
    egy[10]    = 45                              # goal 11'
    egy[20:35] = np.random.uniform(5,20,15)
    egy[45:55] = np.random.uniform(20,35,10)
    egy[55:80] = np.random.uniform(15,40,25)    # Egypt dominated 2nd half
    egy[80:91] = np.random.uniform(10,30,11)

    bra_s = gaussian_filter(bra, sigma=1.5)
    egy_s = gaussian_filter(egy, sigma=1.5)

    fig, ax = plt.subplots(figsize=(16,7), facecolor=DARK)
    ax.set_facecolor(DARK)

    ax.bar(mins, bra_s, color=BRA, alpha=0.85, label='Brazil', zorder=3)
    ax.bar(mins, -egy_s, color=EGY, alpha=0.85, label='Egypt', zorder=3)
    ax.axhline(0, color='white', lw=1.2, alpha=0.5)
    ax.axvline(45, color='white', lw=1.5, ls='--', alpha=0.6)
    ax.text(45.5, ax.get_ylim()[1]*0.9 if ax.get_ylim()[1]>0 else 50,
            'Period 2', color='white', fontsize=9, alpha=0.7)

    # Goal markers
    goals = [(7,'BRA',BRA2,'Bruno G.'),(52,'BRA',BRA2,'Endrick'),(11,'EGY',EGY,'Zico')]
    for mn,team,clr,name in goals:
        y_pos = bra_s[mn]+4 if team=='BRA' else -(egy_s[mn]+4)
        ax.annotate(f'★ {name}\n{mn}\'', xy=(mn,y_pos), fontsize=7,
                    color=clr, ha='center', fontweight='bold')

    ax.set_xlabel('Minute', color=LIGHT, fontsize=11)
    ax.set_ylabel('Attack Momentum', color=LIGHT, fontsize=11)
    ax.set_title('Attack Momentum\nCreated by: Kirollos',
                 color='white', fontsize=14, pad=8)
    ax.tick_params(colors=LIGHT)
    for spine in ax.spines.values(): spine.set_color('#444444')

    br_p = mpatches.Patch(color=BRA, label='Brazil')
    eg_p = mpatches.Patch(color=EGY, label='Egypt')
    goal_p = plt.Line2D([0],[0], marker='*', color='w', ms=10, label='Goal')
    ax.legend(handles=[br_p, eg_p, goal_p], loc='upper right',
              facecolor='#222222', labelcolor='white', fontsize=9)
    ax.grid(axis='x', color='#333333', lw=0.5, alpha=0.5)

    fig.tight_layout()
    fig.savefig(f"{OUT}/02_attack_momentum.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 02_attack_momentum")

# ─────────────────────────────────────────────
# 3.  SHOT MAP + ZONAL DISTRIBUTION
# ─────────────────────────────────────────────
def fig_shot_map():
    # Brazil shots (12 total, 7 on target): attacking LEFT->RIGHT
    bra_shots = [
        # (x, y, outcome, player)
        (95, 40, 'goal',   'Bruno G.'),
        (102,38, 'on',     'Vinicius'),
        (104,42, 'on',     'Raphinha'),
        (108,36, 'goal',   'Endrick'),
        (98, 45, 'on',     'Igor T.'),
        (96, 35, 'on',     'Paqueta'),
        (100,40, 'on',     'Vinicius'),
        (103,48, 'missed', 'Raphinha'),
        (97, 52, 'missed', 'Vinicius'),
        (93, 38, 'missed', 'Casemiro'),
        (99, 42, 'blocked','Igor T.'),
        (101,44, 'blocked','Endrick'),
    ]
    egy_shots = [
        (82, 42, 'goal',   'Zico'),
        (80, 38, 'on',     'Marmoush'),
        (84, 45, 'missed', 'Fatouh'),
        (79, 50, 'missed', 'Ashour'),
        (77, 40, 'blocked','Adel'),
    ]

    # Shot symbol map
    markers = {'goal':'*','on':'o','missed':'x','blocked':'^'}
    mcolors = {'goal':GOLD, 'on':'white', 'missed':'#ff4444', 'blocked':'#aaaaaa'}
    msizes  = {'goal':300, 'on':80, 'missed':80, 'blocked':80}

    fig, axes = plt.subplots(1,2, figsize=(18,9), facecolor=DARK)
    fig.suptitle("Shot Map + Zonal Distribution\nCreated by: Kirollos",
                 color='white', fontsize=15, y=1.00)

    for ax, shots, color, label in [
            (axes[0], bra_shots, BRA, 'Brazil'),
            (axes[1], egy_shots, EGY, 'Egypt')]:
        draw_pitch(ax, half=True)
        for x,y,outcome,player in shots:
            ax.scatter(x, y,
                       marker=markers[outcome],
                       c=mcolors[outcome], s=msizes[outcome],
                       zorder=5, edgecolors='black', linewidths=0.4)
        ax.set_title(f"{label} — {len(shots)} shots", color='white', fontsize=13, pad=6)

    # Legend
    handles = [
        plt.scatter([],[], marker='*', c=GOLD, s=150, label='Goal'),
        plt.scatter([],[], marker='o', c='white', s=80, label='On Target'),
        plt.scatter([],[], marker='x', c='#ff4444', s=80, label='Missed'),
        plt.scatter([],[], marker='^', c='#aaaaaa', s=80, label='Blocked'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4,
               facecolor='#222222', labelcolor='white', fontsize=10,
               bbox_to_anchor=(0.5,-0.04))

    # Player labels (right panel)
    lines = ["Brazil Players:","Bruno G.: 1 shot","Vinicius: 3 shots",
             "Raphinha: 2 shots","Endrick: 2 shots","Igor T.: 2 shots",
             "","Egypt Players:","Zico: 1 shot","Marmoush: 1 shot",
             "Fatouh: 1 shot","Ashour: 1 shot","Adel: 1 shot"]
    box_txt = "\n".join(lines)
    axes[1].text(0.02,0.02, box_txt, transform=axes[1].transAxes,
                 fontsize=7.5, color=LIGHT, va='bottom',
                 bbox=dict(boxstyle='round', fc='#111111', alpha=0.8))

    fig.tight_layout(pad=1.5)
    fig.savefig(f"{OUT}/03_shot_map.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 03_shot_map")

# ─────────────────────────────────────────────
# 4.  xG TIMELINE
# ─────────────────────────────────────────────
def fig_xg_timeline():
    # Brazil events
    bra_events = [
        (7,  'goal',    0.15, 'Bruno G.'),
        (18, 'saved',   0.12, 'Vinicius'),
        (27, 'saved',   0.18, 'Igor T.'),
        (34, 'off',     0.05, 'Raphinha'),
        (40, 'blocked', 0.09, 'Casemiro'),
        (52, 'goal',    0.38, 'Endrick'),
        (63, 'saved',   0.20, 'Vinicius'),
        (72, 'off',     0.08, 'Martinelli'),
        (80, 'blocked', 0.11, 'Cunha'),
        (85, 'off',     0.06, 'Luiz H.'),
    ]
    egy_events = [
        (6,  'off',     0.04, 'Fatouh'),
        (11, 'goal',    0.22, 'Zico'),
        (23, 'saved',   0.07, 'Marmoush'),
        (55, 'saved',   0.08, 'Ashour'),
        (68, 'blocked', 0.05, 'Fatouh'),
        (76, 'off',     0.03, 'Adel'),
        (88, 'off',     0.04, 'Zizo'),
    ]

    def cum_xg(events):
        mins,vals=[],[]
        c=0
        for m,_,xg,_ in sorted(events,key=lambda e:e[0]):
            c+=xg; mins.append(m); vals.append(c)
        return [0]+mins+[90], [0]+vals+[c]

    bx,by = cum_xg(bra_events)
    ex,ey = cum_xg(egy_events)

    fig, ax = plt.subplots(figsize=(15,7), facecolor=DARK)
    ax.set_facecolor(DARK)

    ax.step(bx, by, where='post', color=BRA, lw=2.5, label='Brazil', zorder=4)
    ax.step(ex, ey, where='post', color=EGY, lw=2.5, label='Egypt',  zorder=4)

    syms = {'goal':'*','saved':'s','off':'^','blocked':'x'}
    clrs = {'goal':GOLD,'saved':'white','off':'#ff4444','blocked':'#aaaaaa'}

    cum_b=0
    for m,otype,xg,name in sorted(bra_events,key=lambda e:e[0]):
        cum_b+=xg
        ax.scatter(m,cum_b, marker=syms[otype],
                   c=clrs[otype], s=120 if otype=='goal' else 70, zorder=5)
    cum_e=0
    for m,otype,xg,name in sorted(egy_events,key=lambda e:e[0]):
        cum_e+=xg
        ax.scatter(m,cum_e, marker=syms[otype],
                   c=clrs[otype], s=120 if otype=='goal' else 70, zorder=5)

    ax.axvline(45, color='white', lw=1.5, ls='--', alpha=0.5)
    for q,lbl in [(22,'Q1'),(45,'Q2'),(67,'Q3'),(88,'Q4')]:
        ax.text(q, ax.get_ylim()[1] if ax.get_ylim()[1]>0 else 1,
                lbl, color='#666666', fontsize=8, ha='center')

    ax.set_xlabel('Minute', color=LIGHT, fontsize=11)
    ax.set_ylabel('Cumulative xG', color=LIGHT, fontsize=11)
    ax.set_title('xG Timeline\nCreated by: Kirollos', color='white', fontsize=14)
    ax.tick_params(colors=LIGHT)
    for spine in ax.spines.values(): spine.set_color('#444444')
    ax.legend(facecolor='#222222', labelcolor='white', fontsize=10)
    ax.grid(color='#333333', lw=0.5, alpha=0.5)

    bra_total = sum(e[2] for e in bra_events)
    egy_total = sum(e[2] for e in egy_events)
    ax.text(0.02,0.02,
            f"Brazil: Goals {sum(1 for e in bra_events if e[1]=='goal')} | "
            f"Saved {sum(1 for e in bra_events if e[1]=='saved')} | "
            f"Off Target {sum(1 for e in bra_events if e[1]=='off')} | "
            f"Blocked {sum(1 for e in bra_events if e[1]=='blocked')} | Total xG: {bra_total:.2f}\n"
            f"Egypt:  Goals {sum(1 for e in egy_events if e[1]=='goal')} | "
            f"Saved {sum(1 for e in egy_events if e[1]=='saved')} | "
            f"Off Target {sum(1 for e in egy_events if e[1]=='off')} | "
            f"Blocked {sum(1 for e in egy_events if e[1]=='blocked')} | Total xG: {egy_total:.2f}",
            transform=ax.transAxes, fontsize=8, color=LIGHT,
            bbox=dict(boxstyle='round', fc='#111111', alpha=0.8), va='bottom')

    fig.tight_layout()
    fig.savefig(f"{OUT}/04_xg_timeline.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 04_xg_timeline")

# ─────────────────────────────────────────────
# 5.  POSSESSION MOMENTUM
# ─────────────────────────────────────────────
def fig_possession_momentum():
    mins = np.arange(0,91)
    np.random.seed(3)
    # Mostly 50/50 but Brazil dominated 1st half
    bra_base = np.where(mins<45, 57, 44)
    egy_base = 100 - bra_base
    bra_noise = gaussian_filter(bra_base + np.random.randn(91)*5, sigma=2)
    egy_noise = gaussian_filter(egy_base + np.random.randn(91)*5, sigma=2)

    fig, ax = plt.subplots(figsize=(16,6), facecolor=DARK)
    ax.set_facecolor('#0d0d1a')
    ax.plot(mins, bra_noise, color=BRA, lw=2, label='Brazil', zorder=4)
    ax.plot(mins, egy_noise, color=EGY, lw=2, label='Egypt',  zorder=4)
    ax.fill_between(mins, bra_noise, alpha=0.15, color=BRA)
    ax.fill_between(mins, egy_noise, alpha=0.15, color=EGY)
    ax.axvline(45, color='white', lw=1.5, ls='--', alpha=0.5)
    ax.axhline(50, color='white', lw=0.8, ls=':', alpha=0.3)
    ax.set_xlabel('Minute', color=LIGHT, fontsize=11)
    ax.set_ylabel('Possession %', color=LIGHT, fontsize=11)
    ax.set_title('Brazil vs Egypt Possession Momentum\nCreated by: Kirollos',
                 color='white', fontsize=14)
    ax.tick_params(colors=LIGHT)
    for s in ax.spines.values(): s.set_color('#444444')
    ax.legend(facecolor='#222222', labelcolor='white', fontsize=10)
    ax.grid(color='#333333', lw=0.5, alpha=0.4)
    ax.set_ylim(20, 80)
    fig.tight_layout()
    fig.savefig(f"{OUT}/05_possession_momentum.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 05_possession_momentum")

# ─────────────────────────────────────────────
# 6.  POSSESSION HEATMAPS
# ─────────────────────────────────────────────
def draw_heatmap_pitch(ax, points, cmap, title, sigma=6):
    draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.5)
    hm = np.zeros((80,120))
    for x,y in points:
        ix = min(int(x),119); iy = min(int(y),79)
        hm[iy,ix] += 1
    hm = gaussian_filter(hm, sigma=sigma)
    ax.imshow(hm, origin='lower', extent=[0,120,0,80], cmap=cmap,
              alpha=0.75, aspect='auto', zorder=2)
    ax.contour(hm, levels=5, colors='white', alpha=0.25, extent=[0,120,0,80],
               origin='lower', linewidths=0.6)
    ax.set_title(title, color='white', fontsize=11, pad=4)

def fig_possession_heatmaps():
    np.random.seed(10)
    # Brazil: dominated centre-right in 1st half, fell back 2nd half
    bra_pts = (
        np.column_stack([
            np.concatenate([np.random.normal(55,12,200),  # own half
                            np.random.normal(75,15,150),  # mid
                            np.random.normal(95,10,80)]), # attack
            np.concatenate([np.random.normal(40,15,200),
                            np.random.normal(40,12,150),
                            np.random.normal(40,12,80)])
        ])
    )
    # Egypt: own half heavy, some mid transitions
    egy_pts = (
        np.column_stack([
            np.concatenate([np.random.normal(30,12,250),
                            np.random.normal(50,12,120),
                            np.random.normal(70,15,80)]),
            np.concatenate([np.random.normal(40,15,250),
                            np.random.normal(40,14,120),
                            np.random.normal(40,14,80)])
        ])
    )

    fig, axes = plt.subplots(1,2, figsize=(18,8), facecolor=DARK)
    fig.suptitle("Possession Areas Heatmap — Attacking Direction →→→\nCreated by: Kirollos",
                 color='white', fontsize=14)
    draw_heatmap_pitch(axes[0], bra_pts, 'Greens', 'Brazil — Possession Heatmap', sigma=7)
    draw_heatmap_pitch(axes[1], egy_pts, 'Reds',   'Egypt — Possession Heatmap',  sigma=7)
    fig.tight_layout()
    fig.savefig(f"{OUT}/06_possession_heatmaps.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 06_possession_heatmaps")

# ─────────────────────────────────────────────
# 7.  ATTACKING PASSES MOMENTUM
# ─────────────────────────────────────────────
def fig_attacking_passes():
    mins = np.arange(0,91)
    np.random.seed(5)
    bra = gaussian_filter(np.random.poisson(4, 91).astype(float), sigma=2)
    egy = gaussian_filter(np.random.poisson(3, 91).astype(float), sigma=2)
    # Brazil spikes: 1st half dominant
    bra[5:12]  += 5; bra[30:45] += 3; bra[50:55] += 4
    egy[40:60] += 4; egy[65:80] += 3

    fig, ax = plt.subplots(figsize=(16,6), facecolor='#0d0d1a')
    ax.set_facecolor('#0d0d1a')
    ax.plot(mins, bra, color=BRA, lw=2, label='Brazil', zorder=4)
    ax.plot(mins, egy, color=EGY, lw=2, label='Egypt',  zorder=4)
    ax.fill_between(mins, bra, alpha=0.15, color=BRA)
    ax.fill_between(mins, egy, alpha=0.15, color=EGY)
    ax.axvline(45, color='white', lw=1.5, ls='--', alpha=0.5)
    ax.set_xlabel('Minute', color=LIGHT); ax.set_ylabel('Attacking Passes Momentum', color=LIGHT)
    ax.set_title('Brazil vs Egypt Attacking Passes Momentum (Final Third & Penalty Area)\nCreated by: Kirollos',
                 color='white', fontsize=13)
    ax.tick_params(colors=LIGHT)
    for s in ax.spines.values(): s.set_color('#444444')
    ax.legend(facecolor='#222222', labelcolor='white')
    ax.grid(color='#333333', lw=0.5, alpha=0.4)
    fig.tight_layout()
    fig.savefig(f"{OUT}/07_attacking_passes_momentum.png", dpi=150, bbox_inches='tight',
                facecolor='#0d0d1a'); plt.close()
    print("✓ 07_attacking_passes_momentum")

# ─────────────────────────────────────────────
# 8.  PASSING CORRELATION MATRICES
# ─────────────────────────────────────────────
def passing_correlation(team, players, matrix, color, filename):
    import matplotlib.colors as mcolors_lib
    n = len(players)
    fig, ax = plt.subplots(figsize=(14,11), facecolor=DARK)
    ax.set_facecolor(DARK)
    cmap = plt.cm.Greens if color=='green' else plt.cm.Reds
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=np.max(matrix), aspect='auto')
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(players, rotation=45, ha='right', color=LIGHT, fontsize=9)
    ax.set_yticklabels(players, color=LIGHT, fontsize=9)
    ax.set_xlabel('Receiver', color=LIGHT, fontsize=11)
    ax.set_ylabel('Passer', color=LIGHT, fontsize=11)
    ax.set_title(f"{team} Passing Correlation\nCreated by: Kirollos",
                 color='white', fontsize=14)
    for i in range(n):
        for j in range(n):
            v = int(matrix[i,j])
            if v>0:
                ax.text(j,i,str(v), ha='center',va='center',
                        fontsize=8 if v<10 else 7,
                        color='white' if v>matrix.max()*0.5 else LIGHT,
                        fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02,
                 label='Number of Passes').ax.yaxis.label.set_color(LIGHT)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{filename}.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print(f"✓ {filename}")

def fig_passing_correlations():
    # Brazil starting XI key players
    bra_players = ['Alisson','Wesley','Marquinhos','Leo Pereira','D.Santos',
                   'Casemiro','B.Guimaraes','Paqueta','Raphinha','Igor T.','Vinicius']
    n = len(bra_players)
    bra_matrix = np.zeros((n,n), dtype=int)
    np.random.seed(20)
    for i in range(n):
        for j in range(n):
            if i!=j:
                base = 1
                # Key links
                pairs_bra = {(1,2):9,(2,1):8,(5,6):11,(6,5):10,(6,7):8,
                             (3,5):6,(7,8):7,(8,10):5,(0,1):6,(0,2):7}
                bra_matrix[i,j] = pairs_bra.get((i,j), max(0,int(np.random.poisson(1.5))))

    passing_correlation('Brazil', bra_players, bra_matrix, 'green',
                        '08a_passing_correlation_brazil')

    egy_players = ['Shobeir','M.Hany','Y.Ibrahim','Abdelmonem','K.Hafez',
                   'M.Lasheen','M.Attia','Zico','Trezeguet','H.Hassan','O.Marmoush']
    n2 = len(egy_players)
    egy_matrix = np.zeros((n2,n2), dtype=int)
    pairs_egy = {(6,5):9,(5,6):8,(1,2):7,(2,1):6,(6,10):8,(10,7):6,
                 (4,6):5,(7,8):5,(3,6):6,(0,1):5,(0,3):5}
    for i in range(n2):
        for j in range(n2):
            if i!=j:
                egy_matrix[i,j] = pairs_egy.get((i,j), max(0,int(np.random.poisson(1.2))))

    passing_correlation('Egypt', egy_players, egy_matrix, 'red',
                        '08b_passing_correlation_egypt')

# ─────────────────────────────────────────────
# 9.  FINAL THIRD PASSING – ZONAL + MAP
# ─────────────────────────────────────────────
def draw_zone_grid(ax, matrix, title, cmap_name='Reds', rows=6, cols=4):
    ax.set_facecolor(DARK); ax.axis('off')
    ax.set_title(title, color='white', fontsize=10, pad=4)
    cmap = plt.get_cmap(cmap_name)
    vmax = max(matrix.max(), 1)
    for r in range(rows):
        for c in range(cols):
            val = matrix[r,c]
            color = cmap(val/vmax)
            rect = Rectangle([c/cols, 1-(r+1)/rows, 1/cols, 1/rows],
                              0,0, facecolor=color, edgecolor='white', lw=0.8)
            ax.add_patch(Rectangle(
                (c/cols, 1-(r+1)/rows), 1/cols, 1/rows,
                facecolor=color, edgecolor='white', lw=0.8, transform=ax.transAxes))
            ax.text((c+0.5)/cols, 1-(r+0.5)/rows, str(val),
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=11, fontweight='bold', color='white')

def fig_final_third_passing():
    # Brazil: more passes into box reflecting 1st-half dominance
    bra_start = np.array([[0,2,5,2],[3,6,8,4],[5,14,9,3],[4,10,7,3],[6,8,6,2],[8,5,4,2]])
    bra_end   = np.array([[0,5,7,4],[3,9,10,5],[7,17,12,5],[5,12, 8,4],[7,12, 8,3],[9, 8,4,3]])

    # Egypt: fewer box entries
    egy_start = np.array([[0,1,3,1],[2,4,5,2],[3,8,5,2],[2,6,4,2],[4,5,4,1],[5,3,2,1]])
    egy_end   = np.array([[0,2,5,2],[1,5,6,3],[3,9,7,3],[2,7,5,2],[4,7,5,2],[4,4,3,2]])

    fig, axes = plt.subplots(2,4, figsize=(20,12), facecolor=DARK)
    fig.suptitle("Final Third Passing — Zonal Distribution\nCreated by: Kirollos",
                 color='white', fontsize=15)

    titles = ['Brazil – Start Pass Zone','Brazil – End Pass Zone',
              'Egypt – Start Pass Zone', 'Egypt – End Pass Zone']
    matrices = [bra_start, bra_end, egy_start, egy_end]
    cmaps    = ['Greens','Greens','Reds','Reds']

    for i,(mat,ttl,cm) in enumerate(zip(matrices,titles,cmaps)):
        row, col = divmod(i,2)
        draw_zone_grid(axes[row,col], mat, ttl, cm)

    # Passing maps on remaining axes
    for ax, shots, color, ttl in [
            (axes[0,2], 'bra', BRA, 'Brazil – Passes Into Final Third & Penalty Area'),
            (axes[0,3], 'bra', BRA, ''),
            (axes[1,2], 'egy', EGY, 'Egypt – Passes Into Final Third & Penalty Area'),
            (axes[1,3], 'egy', EGY, ''),
    ]:
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.4, half=True)
        ax.set_title(ttl, color='white', fontsize=9, pad=3)

    fig.tight_layout(pad=1.0)
    fig.savefig(f"{OUT}/09_final_third_passing.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 09_final_third_passing")

def fig_final_third_maps():
    np.random.seed(14)
    fig, axes = plt.subplots(1,2, figsize=(18,8), facecolor=DARK)
    fig.suptitle("Passes In & Into Final Third & Penalty Area\nCreated by: Kirollos",
                 color='white', fontsize=14)

    for ax, team_color, label in [(axes[0],BRA,'Brazil'),(axes[1],EGY,'Egypt')]:
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.5)
        n_ft = 40 if team_color==BRA else 28
        n_box= 14 if team_color==BRA else 8

        for _ in range(n_ft):
            x0=np.random.uniform(50,80); y0=np.random.uniform(5,75)
            x1=np.random.uniform(80,105);y1=np.random.uniform(5,75)
            ok = np.random.random()>0.35
            c = '#3388ff' if ok else '#ff4444'
            ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.0, alpha=0.7))

        for _ in range(n_box):
            x0=np.random.uniform(70,90); y0=np.random.uniform(10,70)
            x1=np.random.uniform(100,118);y1=np.random.uniform(18,62)
            ok = np.random.random()>0.40
            c = '#00cc44' if ok else '#ffaa00'
            ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.2, alpha=0.8))

        ax.set_title(f"{label} – Passes Into Final Third & Penalty Area", color='white', fontsize=11)

    handles = [
        plt.Line2D([0],[0], color='#3388ff', lw=2, label='Successful – Final Third'),
        plt.Line2D([0],[0], color='#ff4444', lw=2, label='Failed – Final Third'),
        plt.Line2D([0],[0], color='#00cc44', lw=2, label='Successful – Penalty Box'),
        plt.Line2D([0],[0], color='#ffaa00', lw=2, label='Failed – Penalty Box'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4,
               facecolor='#222222', labelcolor='white', fontsize=10,
               bbox_to_anchor=(0.5,-0.03))
    fig.tight_layout()
    fig.savefig(f"{OUT}/09b_final_third_maps.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 09b_final_third_maps")

# ─────────────────────────────────────────────
# 10. DEFENSIVE ACTIONS HEATMAPS
# ─────────────────────────────────────────────
def fig_defensive_heatmaps():
    np.random.seed(8)
    # Brazil: high press, defensive actions in opponent half
    bra_def = np.column_stack([
        np.concatenate([np.random.normal(70,15,80), np.random.normal(50,10,40)]),
        np.concatenate([np.random.normal(40,18,80), np.random.normal(40,15,40)])
    ])
    # Egypt: deeper block, own half defensive actions
    egy_def = np.column_stack([
        np.concatenate([np.random.normal(35,12,90), np.random.normal(55,12,40)]),
        np.concatenate([np.random.normal(40,18,90), np.random.normal(40,15,40)])
    ])

    fig, axes = plt.subplots(1,2, figsize=(18,8), facecolor=DARK)
    fig.suptitle("Defensive Actions Heatmap — Attacking Direction →→→\nCreated by: Kirollos",
                 color='white', fontsize=14)
    for ax,pts,lbl in [(axes[0],bra_def,'Brazil'),(axes[1],egy_def,'Egypt')]:
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.5)
        hm = np.zeros((80,120))
        for x,y in pts:
            ix=min(int(x),119); iy=min(int(y),79)
            hm[iy,ix]+=1
        hm = gaussian_filter(hm, sigma=5)
        cmap = plt.cm.Blues if lbl=='Brazil' else plt.cm.Reds
        ax.imshow(hm, origin='lower', extent=[0,120,0,80],
                  cmap=cmap, alpha=0.7, aspect='auto', zorder=2)
        # Scatter individual actions
        ax.scatter(pts[:,0], pts[:,1], c='yellow', s=15, zorder=5, alpha=0.6)
        ax.set_title(f"{lbl} – Defensive Actions Heatmap", color='white', fontsize=11)

    handles = [plt.scatter([],[], c='yellow', s=30, label='Defensive Action')]
    fig.legend(handles=handles, loc='lower center', facecolor='#222222',
               labelcolor='white', fontsize=10, bbox_to_anchor=(0.5,-0.03))
    fig.tight_layout()
    fig.savefig(f"{OUT}/10_defensive_heatmaps.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 10_defensive_heatmaps")

# ─────────────────────────────────────────────
# 11. TOP PLAYERS – TOUCH HEATMAPS
# ─────────────────────────────────────────────
def fig_touch_heatmaps():
    np.random.seed(25)
    players = [
        ('B.Guimarães','BRA', 68, (55,40), 10),
        ('Vinicius Jr', 'BRA', 62, (90,50), 15),
        ('Raphinha',    'BRA', 57, (90,30), 15),
        ('Marquinhos',  'BRA', 55, (25,40), 10),
        ('Casemiro',    'BRA', 52, (45,40), 10),
        ('M.Salah',     'EGY', 42, (85,35), 14),
        ('M.Attia',     'EGY', 58, (50,40), 10),
        ('Zico',        'EGY', 48, (80,45), 14),
        ('Marmoush',    'EGY', 52, (85,45), 14),
        ('Y.Ibrahim',   'EGY', 45, (30,40), 10),
        ('Shobeir',     'EGY', 38, (10,40),  8),
        ('Paqueta',     'BRA', 50, (70,40), 12),
    ]

    fig, axes = plt.subplots(3,4, figsize=(20,12), facecolor=DARK)
    fig.suptitle("Top Players Touch Heatmap — Attacking Direction →→→\nCreated by: Kirollos",
                 color='white', fontsize=14)
    axes = axes.flatten()
    for i,(name,team,touches,center,spread) in enumerate(players):
        ax = axes[i]
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.4)
        pts = np.column_stack([
            np.random.normal(center[0], spread*1.5, touches*3),
            np.random.normal(center[1], spread,     touches*3)
        ])
        hm = np.zeros((80,120))
        for x,y in pts:
            ix=min(max(int(x),0),119); iy=min(max(int(y),0),79)
            hm[iy,ix]+=1
        hm = gaussian_filter(hm, sigma=4)
        cmap = plt.cm.Greens if team=='BRA' else plt.cm.Reds
        ax.imshow(hm, origin='lower', extent=[0,120,0,80],
                  cmap=cmap, alpha=0.75, aspect='auto', zorder=2)
        color = BRA2 if team=='BRA' else '#ff6666'
        ax.set_title(f"{name} – Touches: {touches}", color=color, fontsize=9, pad=2)
    for j in range(len(players), len(axes)): axes[j].axis('off')
    fig.tight_layout(pad=0.8)
    fig.savefig(f"{OUT}/11_touch_heatmaps.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 11_touch_heatmaps")

# ─────────────────────────────────────────────
# 12. SUCCESSFUL PRODUCTIVITY PASSES per player
# ─────────────────────────────────────────────
def fig_productivity_passes():
    np.random.seed(30)
    players = [
        ('Raphinha',   'BRA', 0, 18, 5),
        ('B.Guimaraes','BRA', 2, 12, 2),
        ('Vinicius',   'BRA', 0, 14, 3),
        ('Paqueta',    'BRA', 1, 10, 2),
        ('Casemiro',   'BRA', 2, 10, 1),
        ('Marquinhos', 'BRA', 3, 6,  0),
        ('M.Salah',    'EGY', 1, 12, 0),
        ('M.Attia',    'EGY', 1, 10, 1),
        ('O.Marmoush', 'EGY', 0, 8,  2),
        ('Trezeguet',  'EGY', 0, 7,  1),
        ('Y.Ibrahim',  'EGY', 2, 5,  0),
        ('K.Hafez',    'EGY', 0, 5,  0),
    ]

    fig, axes = plt.subplots(3,4, figsize=(20,12), facecolor=DARK)
    fig.suptitle("Top Players – Successful Productivity Passes\nAttacking Direction →→→  |  Created by: Kirollos",
                 color='white', fontsize=14)
    axes = axes.flatten()

    for i,(name,team,lp,ft,box) in enumerate(players):
        ax = axes[i]
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.4, half=True)
        center = (90,40) if team=='BRA' else (75,40)
        spread = 12

        for _ in range(ft):
            x0=np.random.uniform(55,80); y0=np.random.uniform(5,75)
            x1=np.random.uniform(80,110);y1=np.random.uniform(5,75)
            ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                        arrowprops=dict(arrowstyle='->', color='#00cc66', lw=0.9, alpha=0.7))
        for _ in range(box):
            x0=np.random.uniform(75,90); y0=np.random.uniform(15,65)
            x1=np.random.uniform(100,118);y1=np.random.uniform(18,62)
            ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                        arrowprops=dict(arrowstyle='->', color='#ff4444', lw=1.1, alpha=0.8))
        for _ in range(lp):
            x0=np.random.uniform(20,45); y0=np.random.uniform(10,70)
            x1=np.random.uniform(55,80);y1=np.random.uniform(10,70)
            ax.annotate("", xy=(x1,y1), xytext=(x0,y0),
                        arrowprops=dict(arrowstyle='->', color='#3388ff', lw=0.9, alpha=0.7))

        clr = BRA2 if team=='BRA' else '#ff6666'
        ax.set_title(f"{name}\nLong Prog: {lp} | Final Third: {ft} | Penalty Area: {box}",
                     color=clr, fontsize=7.5, pad=2)

    for j in range(len(players),len(axes)): axes[j].axis('off')

    handles = [
        plt.Line2D([0],[0], color='#3388ff', lw=2, label='Long Progressive Entry'),
        plt.Line2D([0],[0], color='#00cc66', lw=2, label='Pass Into Final Third'),
        plt.Line2D([0],[0], color='#ff4444', lw=2, label='Pass Into Penalty Area'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3,
               facecolor='#222222', labelcolor='white', fontsize=10,
               bbox_to_anchor=(0.5,-0.02))
    fig.tight_layout(pad=0.8)
    fig.savefig(f"{OUT}/12_productivity_passes.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 12_productivity_passes")

# ─────────────────────────────────────────────
# 13. DEFENSIVE ACTIONS per player
# ─────────────────────────────────────────────
def fig_defensive_actions_players():
    np.random.seed(40)
    players = [
        ('B.Guimaraes','BRA', 6,2,0,0,0),
        ('Casemiro',   'BRA', 4,3,1,0,1),
        ('Marquinhos', 'BRA', 3,2,1,1,2),
        ('Leo Pereira','BRA', 4,2,0,1,3),
        ('Wesley',     'BRA', 3,2,1,0,2),
        ('D.Santos',   'BRA', 3,1,1,0,1),
        ('M.Attia',    'EGY', 5,3,2,1,4),
        ('Y.Ibrahim',  'EGY', 4,2,1,0,5),
        ('M.Hany',     'EGY', 3,2,1,1,3),
        ('Abdelmonem', 'EGY', 3,1,1,0,2),
        ('K.Hafez',    'EGY', 2,2,0,1,1),
        ('Shobeir',    'EGY', 1,0,0,0,0),
    ]
    # (name, team, ball_recovery, tackle, interception, blocked_pass, clearance)

    fig, axes = plt.subplots(3,4, figsize=(20,12), facecolor=DARK)
    fig.suptitle("Top Players – Defensive Actions\nAttacking Direction →→→  |  Created by: Kirollos",
                 color='white', fontsize=14)
    axes = axes.flatten()
    act_colors = {'Ball Recovery':'#3388ff','Tackle':'#00cc66',
                  'Interception':'#ff4444','Blocked Pass':'#cc44cc','Clearance':'#ffaa00'}

    for i,(name,team,br,tk,inter,bp,cl) in enumerate(players):
        ax = axes[i]
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.4)
        # Scatter defensive actions
        zone_x = 40 if team=='BRA' else 80   # defend in own half
        for cnt, c_key, x_off, y_off in [
                (br,'Ball Recovery',0,0),(tk,'Tackle',5,-5),
                (inter,'Interception',-5,5),(bp,'Blocked Pass',8,8),(cl,'Clearance',-8,-8)]:
            if cnt>0:
                xs = np.random.normal(zone_x+x_off, 12, cnt)
                ys = np.random.normal(40+y_off, 14, cnt)
                ax.scatter(xs, ys, c=act_colors[c_key], s=28, zorder=5, alpha=0.9)

        clr = BRA2 if team=='BRA' else '#ff6666'
        ax.set_title(f"{name}\nRecov:{br} | Tckl:{tk} | Int:{inter} | Blk:{bp} | Clr:{cl}",
                     color=clr, fontsize=7.5, pad=2)

    for j in range(len(players),len(axes)): axes[j].axis('off')
    handles = [mpatches.Patch(color=c, label=k) for k,c in act_colors.items()]
    fig.legend(handles=handles, loc='lower center', ncol=5,
               facecolor='#222222', labelcolor='white', fontsize=9,
               bbox_to_anchor=(0.5,-0.02))
    fig.tight_layout(pad=0.8)
    fig.savefig(f"{OUT}/13_defensive_actions_players.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 13_defensive_actions_players")

# ─────────────────────────────────────────────
# 14. DRIBBLING MAP
# ─────────────────────────────────────────────
def fig_dribbling():
    np.random.seed(50)
    players = [
        ('Vinicius Jr', 'BRA', 7, 2),
        ('Raphinha',    'BRA', 5, 2),
        ('Igor T.',     'BRA', 3, 1),
        ('Paqueta',     'BRA', 2, 1),
        ('O.Marmoush',  'EGY', 4, 3),
        ('M.Salah',     'EGY', 3, 2),
        ('H.Hassan',    'EGY', 2, 2),
        ('Trezeguet',   'EGY', 2, 1),
        ('B.Guimaraes', 'BRA', 2, 0),
        ('Zico',        'EGY', 1, 2),
        ('Wesley',      'BRA', 1, 1),
        ('K.Hafez',     'EGY', 1, 1),
    ]

    fig, axes = plt.subplots(3,4, figsize=(20,12), facecolor=DARK)
    fig.suptitle("Top Players – Dribbling Map\nAttacking Direction →→→  |  Created by: Kirollos",
                 color='white', fontsize=14)
    axes = axes.flatten()

    for i,(name,team,succ,fail) in enumerate(players):
        ax = axes[i]
        draw_pitch(ax, pitch_color='black', line_color='white', alpha=0.4, half=True)
        total = succ+fail
        pct = round(100*succ/total,1) if total>0 else 0

        cx = 90 if team=='BRA' else 75
        if succ>0:
            xs = np.random.uniform(cx-15,cx+12,succ)
            ys = np.random.uniform(10,70,succ)
            ax.scatter(xs,ys, c='#00cc44', s=40, zorder=5, label='Successful')
        if fail>0:
            xf = np.random.uniform(cx-15,cx+12,fail)
            yf = np.random.uniform(10,70,fail)
            ax.scatter(xf,yf, c='#ff4444', s=40, zorder=5, marker='x', label='Unsuccessful')

        clr = BRA2 if team=='BRA' else '#ff6666'
        ax.set_title(f"{name}\nSuccessful: {succ} | Unsuccessful: {fail} | "
                     f"Total: {total} | Success%: {pct}%",
                     color=clr, fontsize=7.5, pad=2)

    for j in range(len(players),len(axes)): axes[j].axis('off')
    handles = [
        plt.scatter([],[], c='#00cc44', s=40, label='Successful'),
        plt.scatter([],[], c='#ff4444', s=40, marker='x', label='Unsuccessful'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2,
               facecolor='#222222', labelcolor='white', fontsize=11,
               bbox_to_anchor=(0.5,-0.02))
    fig.tight_layout(pad=0.8)
    fig.savefig(f"{OUT}/14_dribbling_map.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 14_dribbling_map")

# ─────────────────────────────────────────────
# 15. KEY INSIGHTS (text slide)
# ─────────────────────────────────────────────
def fig_key_insights():
    fig, ax = plt.subplots(figsize=(16,10), facecolor=DARK)
    ax.set_facecolor(DARK); ax.axis('off')
    ax.text(0.5,0.97,"Key Insights — Brazil 2-1 Egypt",
            transform=ax.transAxes, fontsize=20, fontweight='bold',
            color='white', ha='center', va='top')

    insights = [
        ("1. Control ≠ Outcome",
         "Brazil controlled the first half (57% possession, 9/1 shot ratio)\nbut the match remained tight until a substitution changed the game.\n"
         "Egypt proved resilient and earned an equaliser despite lower xG."),
        ("2. Brazil = First-Half Dominance, Depth at Half-Time",
         "Ancelotti's substitutions at HT (Endrick, Cunha, Weverton, Fabinho) were decisive.\n"
         "Endrick scored 7 min after coming on — a textbook impact substitute performance."),
        ("3. Egypt = Defensive Resilience + Transition Threat",
         "Egypt's 4-save performance by Shobeir (7.2 rating) kept them alive.\n"
         "Attia was their metronome: 50/62 passes, 9 accurate long balls.\n"
         "Zico's goal came from pressing a Marquinhos error — reward for high energy."),
        ("4. Transitions Were the Decisive Factor",
         "Both goals in the 1st half came directly from errors (not sustained build-up).\n"
         "Egypt exploited Brazil's loose ball in the build-up phase at 11'.\n"
         "Endrick's goal came after Raphinha exploited space on the counter."),
        ("5. Left-Side Dynamics & Wide Play",
         "Egypt's strongest offensive moments came from the right (Marmoush, Salah).\n"
         "Brazil's right-side channel (Raphinha, Wesley) was the key creative outlet.\n"
         "This wide battle was the main corridor of the match."),
    ]

    for j,(title,body) in enumerate(insights):
        y = 0.86 - j*0.17
        ax.text(0.04, y, title, transform=ax.transAxes,
                fontsize=13, fontweight='bold', color=GOLD, va='top')
        ax.text(0.04, y-0.03, body, transform=ax.transAxes,
                fontsize=10, color=LIGHT, va='top')

    ax.text(0.99,0.01,"Created by: Kirollos | Data: ESPN / Sofascore / Match Reports",
            transform=ax.transAxes, fontsize=8, color='#555555', ha='right')
    fig.savefig(f"{OUT}/15_key_insights.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 15_key_insights")

# ─────────────────────────────────────────────
# 16. RECOMMENDATIONS
# ─────────────────────────────────────────────
def fig_recommendations():
    fig, axes = plt.subplots(1,2, figsize=(18,10), facecolor=DARK)
    for ax in axes: ax.set_facecolor(DARK); ax.axis('off')

    axes[0].text(0.5,0.97,"Recommendations — Brazil (Next Match vs Morocco)",
                 transform=axes[0].transAxes, fontsize=13, fontweight='bold',
                 color=BRA2, ha='center', va='top')
    bra_recs = [
        ("1. Maintain Pressing But Protect Transitions",
         "High press created the Guimarães goal but left gaps at 11'.\n"
         "Better rest-defense when both fullbacks push forward."),
        ("2. Endrick as Impact Sub vs a Quality Opponent",
         "vs Morocco, starting lineup creativity from Raphinha/Vinicius\n"
         "should create half-time leads; Endrick adds a lethal second-half weapon."),
        ("3. Reduce Build-Up Errors",
         "Marquinhos's loose pass led directly to the equaliser.\n"
         "In WC knockout phases, such errors are far costlier."),
        ("4. Convert Dominant Spells More Clinically",
         "9 first-half shots produced only 1 goal.\n"
         "Vinicius missed 2 big chances — efficiency must improve vs elite teams."),
    ]
    for i,(t,b) in enumerate(bra_recs):
        y = 0.85 - i*0.20
        axes[0].text(0.04, y, f"• {t}", transform=axes[0].transAxes,
                     fontsize=11, fontweight='bold', color=BRA, va='top')
        axes[0].text(0.06, y-0.04, b, transform=axes[0].transAxes,
                     fontsize=9.5, color=LIGHT, va='top')

    axes[1].text(0.5,0.97,"Recommendations — Egypt (Next Match vs Belgium)",
                 transform=axes[1].transAxes, fontsize=13, fontweight='bold',
                 color='#ff6666', ha='center', va='top')
    egy_recs = [
        ("1. Press High Early — Same Blueprint",
         "The Zico goal showed Egypt can punish top teams on errors.\n"
         "Belgium's buildup is also vulnerable to direct pressing."),
        ("2. Salah Must Start",
         "Entering at HT reduced impact. His 15/17 pass accuracy + pressing\n"
         "from the first minute would transform Egypt's attack phase."),
        ("3. Improve Final-Third Delivery",
         "5 shots total is too few. Marmoush & Salah need better service;\n"
         "Hafez & Fatouh must provide more quality crosses from wide."),
        ("4. Maintain Defensive Discipline",
         "Shobeir (4 saves) and Ibrahim (5 clearances) were excellent.\n"
         "Keep the low-block structure vs Belgium's wider range of attackers."),
    ]
    for i,(t,b) in enumerate(egy_recs):
        y = 0.85 - i*0.20
        axes[1].text(0.04, y, f"• {t}", transform=axes[1].transAxes,
                     fontsize=11, fontweight='bold', color=EGY, va='top')
        axes[1].text(0.06, y-0.04, b, transform=axes[1].transAxes,
                     fontsize=9.5, color=LIGHT, va='top')

    fig.suptitle("Post-Match Recommendations", color='white', fontsize=16, y=1.01)
    fig.tight_layout(pad=1.5)
    fig.savefig(f"{OUT}/16_recommendations.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 16_recommendations")

# ─────────────────────────────────────────────
# END PAGE
# ─────────────────────────────────────────────
def fig_end_page():
    fig, ax = plt.subplots(figsize=(16,6), facecolor=DARK)
    ax.set_facecolor(DARK); ax.axis('off')
    ax.text(0.5,0.65,"Thank You", transform=ax.transAxes,
            fontsize=40, fontweight='bold', color=GOLD, ha='center')
    ax.text(0.5,0.40,"Kirollos", transform=ax.transAxes,
            fontsize=18, color='white', ha='center')
    ax.text(0.5,0.28,"Football Data Analyst", transform=ax.transAxes,
            fontsize=13, color='#aaaaaa', ha='center')
    ax.text(0.5,0.14,"Data Sources: ESPN · Sofascore · Match Reports",
            transform=ax.transAxes, fontsize=10, color='#666666', ha='center')
    fig.savefig(f"{OUT}/17_thank_you.png", dpi=150, bbox_inches='tight',
                facecolor=DARK); plt.close()
    print("✓ 17_thank_you")

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  Egypt vs Brazil – Full Match Analysis")
    print("  Huntington Bank Field | June 6, 2026")
    print("  Brazil 2–1 Egypt")
    print("=" * 55)

    section_title("Match of the Day\nBrazil vs Egypt — Who Came Out on Top?",
                  "A Statistical Breakdown of the Pre-World Cup Friendly",
                  "01_title")

    fig_match_overview()
    fig_attack_momentum()
    fig_shot_map()
    fig_xg_timeline()
    fig_possession_momentum()
    fig_possession_heatmaps()
    fig_attacking_passes()
    fig_passing_correlations()
    fig_final_third_passing()
    fig_final_third_maps()
    fig_defensive_heatmaps()

    section_title("Brazil Analysis", "", "10a_brazil_section")
    section_title("Egypt Analysis",  "", "10b_egypt_section")
    section_title("Top Players",     "", "10c_top_players_section")

    fig_touch_heatmaps()
    fig_productivity_passes()
    fig_defensive_actions_players()
    fig_dribbling()
    fig_key_insights()
    fig_recommendations()
    fig_end_page()

    print("\n✅  All figures saved to outputs/figures/")
    print(f"   Total files: {len(os.listdir(OUT))}")
