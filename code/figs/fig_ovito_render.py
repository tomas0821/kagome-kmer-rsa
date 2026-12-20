"""OVITO figures, step 2 (structviz venv, OVITO 3.17): render Figures 1, 2 and 4 from the geometry written by
fig_ovito_dump.py (Tachyon, ambient occlusion 0.8, 12 antialiasing samples, orthographic top view, 600 dpi) and compose
them with matplotlib in the layout of the vector figures (same titles, notes, legend and axis limits; text stays
vector). Every mark keeps the width it has in the vector figure: line widths and marker diameters in points are
converted to lattice units per panel, from the panel's actual scale on the page. Empty sites (Figure 4) stay vector
open circles, because white spheres vanish against the page.
Figure 1 has a third row (since 2026-12-19) with one wide panel, (g), on what wrapping means: the periodic images
outside the cell are faded with a white veil and the cell is outlined, both vector.
usage: LD_LIBRARY_PATH=<structviz libOpenGL> python fig_ovito_render.py GEOMETRY.json OUTDIR [fig1,fig2,fig4]
       (see fig_ovito.sh; the optional third argument renders only the figures named)"""
import sys, os, json
import numpy as np
from ovito.data import DataCollection
from ovito.pipeline import Pipeline, StaticSource
from ovito.vis import Viewport, TachyonRenderer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import PathPatch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S                      # palette and rcParams (pure matplotlib)
S.apply()
DPI = 600
def rgb(h): return [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]

# point sizes of the vector figures in fig_schematic.py: line widths, and scatter diameters sqrt(s)
SPEC = {'fig1': dict(name='fig1_lattices', figsize=(6.6, 6.75), grid=(2, 3), adjust=dict(wspace=0.08, hspace=0.36, top=0.97,
                     bottom=0.04), wide=0.78,                # wide: height ratio of the extra full-width row, panel (g)
                     tfs=8.0, lat=0.8, site=2.0, contact=2.2, rod=3.2, bead=4.0),
        'fig2': dict(name='fig2_snapshots', figsize=(7.0, 3.4), grid=(2, 3), adjust=dict(wspace=0.05, hspace=0.14, bottom=0.06, top=0.93),
                     tfs=7.4, rod=[1.5, 1.1, 0.7, 1.5, 1.5, 1.5]),         # per panel; Lieb panels at the scale of (a)
        'fig4': dict(name='fig4_constructions', figsize=(6.0, 5.0), grid=(2, 2), adjust=dict(wspace=0.08, hspace=0.18),
                     tfs=7.6, lat=0.7, site=0, contact=0, rod=3.0, bead=3.0 * 1.15)}
CLS = {'0': S.SLOT[0], '2': S.INK2, '1': S.GRAY}          # fig2: largest cluster / other clusters / isolated

def pipeline(pos, radius, color, bonds=None, bond_width=None):
    """Spheres at pos (n x 3) and, optionally, cylinders between index pairs."""
    pos = np.asarray(pos, float); n = len(pos)
    dc = DataCollection()
    cell = dc.create_cell(np.diag([1e4, 1e4, 1e4]), pbc=(False, False, False)); cell[:, 3] = (-5e3, -5e3, -5e3)
    cell.vis.enabled = False
    pc = dc.create_particles(count=n)
    pc.create_property('Position', data=pos)
    pc.create_property('Color', data=np.tile(rgb(color), (n, 1)))
    pc.create_property('Radius', data=np.full(n, radius))
    if bonds is not None and len(bonds):
        bo = pc.create_bonds(count=len(bonds))
        bo.create_property('Topology', data=np.asarray(bonds))
        bo.create_property('Color', data=np.tile(rgb(color), (len(bonds), 1)))
        bo.vis.width = bond_width
    pipe = Pipeline(source=StaticSource(data=dc)); pipe.add_to_scene()
    return pipe

def network(points, segs, radius, color, z, bond_width):
    """Shared-vertex network: one sphere per distinct point, cylinders along segs."""
    idx, pos = {}, []
    def at(p):
        key = (round(p[0], 6), round(p[1], 6))
        if key not in idx: idx[key] = len(pos); pos.append([p[0], p[1], z])
        return idx[key]
    for p in points: at(p)
    bonds = [[at(a), at(b)] for a, b in segs]
    return pipeline(pos, radius, color, bonds, bond_width) if pos else None

def rods(segs, radius, color, z):
    """Separate rods with round caps pulled in by the radius, so each ends where the vector segment ends."""
    if not segs: return None
    s = np.asarray(segs, float); u = s[:, 1] - s[:, 0]; u /= np.linalg.norm(u, axis=1)[:, None]
    n = len(s); pos = np.zeros((2 * n, 3)); pos[:, 2] = z
    pos[0::2, :2] = s[:, 0] + radius * u; pos[1::2, :2] = s[:, 1] - radius * u
    return pipeline(pos, radius, color, np.column_stack([np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]), 2 * radius)

def render(pipes, lims, ptu, fname):
    x0, x1, y0, y1 = lims; w, h = x1 - x0, y1 - y0
    vp = Viewport(type=Viewport.Type.Ortho, camera_dir=(0, 0, -1), camera_pos=((x0 + x1) / 2, (y0 + y1) / 2, 50.0),
                  fov=h / 2)                                # OVITO's orthographic fov is half the image height
    ppu = ptu / 72 * DPI
    vp.render_image(filename=fname, size=(int(round(w * ppu)), int(round(h * ppu))), background=(1, 1, 1),
                    renderer=TachyonRenderer(ambient_occlusion=True, ambient_occlusion_brightness=0.8,
                                             antialiasing_samples=12, shadows=False))
    for q in pipes:
        if q is not None: q.remove_from_scene()

def scene(fig_id, p, ptu, spec):
    r = lambda pt: pt / 2 / ptu                             # width or diameter in points -> radius in lattice units
    if fig_id == 'fig2':
        rr = r(spec['rod'][p['i']])
        return [rods(p['rods']['1'], rr, CLS['1'], 0.0), rods(p['rods']['2'], rr, CLS['2'], 0.0),
                rods(p['rods']['0'], rr, CLS['0'], 0.3)]
    pipes = [network([], p['segs'], r(spec['lat']), S.LIGHT, 0.0, 2 * r(spec['lat']))]
    if spec['site'] and p['sites']: pipes.append(network(p['sites'], [], r(spec['site']), S.GRAY, 0.05, None))
    if p['contacts']: pipes.append(network([], p['contacts'], r(spec['contact']), S.SLOT[7], 0.3, 2 * r(spec['contact'])))
    for pts, col in p['rods']:
        pipes.append(network(pts, list(zip(pts[:-1], pts[1:])), r(spec['bead']), col, 0.6, 2 * r(spec['rod'])))
    return pipes

geo = json.load(open(sys.argv[1])); outdir = sys.argv[2]
work = os.path.join(outdir, 'ovito'); os.makedirs(work, exist_ok=True)
which = sys.argv[3].split(',') if len(sys.argv) > 3 else ('fig1', 'fig2', 'fig4')
for fig_id in which:
    spec, panels = SPEC[fig_id], geo[fig_id]
    if 'wide' in spec:                                      # grid plus one full-width row below it
        nr, nc = spec['grid']
        fig = plt.figure(figsize=spec['figsize'])
        gs = fig.add_gridspec(nr + 1, nc, height_ratios=[1] * nr + [spec['wide']], **spec['adjust'])
        axs = np.array([fig.add_subplot(gs[i, j]) for i in range(nr) for j in range(nc)] + [fig.add_subplot(gs[nr, :])])
    else:
        fig, axs = plt.subplots(*spec['grid'], figsize=spec['figsize'])
        fig.subplots_adjust(**spec['adjust'])
    for ax, p in zip(axs.flat, panels):
        x0, x1, y0, y1 = p['lims']; ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.axis('off')
    fig.canvas.draw()                                       # apply the equal-aspect box adjustment
    for i, (ax, p) in enumerate(zip(axs.flat, panels)):
        p['i'] = i
        bb = ax.get_window_extent(); x0, x1, y0, y1 = p['lims']
        ptu = min(bb.width / fig.dpi * 72 / (x1 - x0), bb.height / fig.dpi * 72 / (y1 - y0))
        f = os.path.join(work, f'{fig_id}_panel{i}.png')
        render(scene(fig_id, p, ptu, spec), p['lims'], ptu, f)
        ax.imshow(plt.imread(f), extent=(x0, x1, y0, y1), interpolation='lanczos', zorder=0)
        if p.get('empties'):
            e = np.array(p['empties'])
            ax.scatter(e[:, 0], e[:, 1], s=9, facecolors='white', edgecolors=S.INK2, linewidths=0.6, zorder=3)
        if p.get('outline'):
            o = np.array(p['outline'])
            if p.get('fade'):                               # white veil over the window outside the cell
                box = [(x0, y0), (x0, y1), (x1, y1), (x1, y0), (x0, y0)]
                # box clockwise, cell anticlockwise, so the cell is a hole in the veil
                path = Path(np.vstack([box, o]), [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY]
                            + [Path.MOVETO] + [Path.LINETO] * (len(o) - 2) + [Path.CLOSEPOLY])
                ax.add_patch(PathPatch(path, facecolor='white', edgecolor='none', alpha=0.62, zorder=2))
            ax.plot(o[:, 0], o[:, 1], color=S.INK, lw=0.8, ls=(0, (4, 2.5)), zorder=4)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.set_title(p['title'], fontsize=spec['tfs'], color=S.INK, loc='left')
        for j, t in enumerate(p.get('notes', [])):
            ax.text(0.5, -0.04 - 0.075 * j, t, transform=ax.transAxes, ha='center', va='top', fontsize=7.2, color=S.INK2)
        print(fig_id, p['title'].split('\n')[0], f'{ptu:.2f} pt per lattice unit', flush=True)
    if fig_id == 'fig2':
        h = [Line2D([0], [0], color=CLS[c], lw=2) for c in ('0', '2', '1')]
        fig.legend(h, ['largest cluster', 'other clusters', 'isolated k-mers'], loc='lower center', ncol=3,
                   bbox_to_anchor=(0.5, -0.02))
    for ext in ('pdf', 'png'): fig.savefig(os.path.join(outdir, f"{spec['name']}.{ext}"), dpi=DPI)
    plt.close(fig)
    print('wrote', os.path.join(outdir, spec['name'] + '.pdf'), flush=True)
