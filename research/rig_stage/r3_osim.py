"""General reader for OpenSim models (.osim, 4.x): how bones move together, and where the muscles run, as published.
No OpenSim install needed; everything is read from the model file.
  Model(path)                    bodies, joints (CustomJoint, Weld, Pin), coordinate couplers, muscle paths, wrap cylinders
  model.fk(q, scale)             each body's frame in ground (4x4) for coordinate values q (dict; missing = default;
                                 coupled coordinates follow their CoordinateCouplerConstraint); scale = per-body factor
                                 (proportional scaling as OpenSim's ScaleTool: offsets and joint translations scale with the
                                 body they are written in)
  model.path(muscle, X, scale)   muscle path in ground: its points, wrapped over the model's cylinders (shortest way round)
  register(...)                  per-body similarity from the model's bone meshes to another skeleton's bones (ICP)
Conventions (OpenSim): offset frame orientation = body-fixed X-Y-Z Euler; CustomJoint rotations applied in order about
successive (body-fixed) axes, translations along the parent offset frame's axes; SimmSpline = Forsythe-Malcolm-Moler cubic
spline; WrapCylinder axis = its local z."""
import os, numpy as np, xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation as Ro


def _vec(el, tag, n=3):
    t = el.findtext(tag)
    return np.zeros(n) if t is None or not t.strip() else np.array([float(x) for x in t.split()])


def _H(R=np.eye(3), p=np.zeros(3)):
    H = np.eye(4); H[:3, :3] = R; H[:3, 3] = p; return H


def _inv(H):
    return _H(H[:3, :3].T, -H[:3, :3].T @ H[:3, 3])


class FMMSpline:
    """Forsythe, Malcolm & Moler (1977) cubic spline, as OpenSim's SimmSpline (end third derivatives from the cubics
    through the first and last four points)."""
    def __init__(s, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); n = len(x); s.x, s.y = x, y
        b, c, d = np.zeros(n), np.zeros(n), np.zeros(n)
        if n < 3:
            b[:] = (y[1] - y[0]) / (x[1] - x[0]) if n == 2 else 0.0; s.b, s.c, s.d = b, c, d; return
        nm1 = n - 1; d[0] = x[1] - x[0]; c[1] = (y[1] - y[0]) / d[0]
        for i in range(1, nm1):
            d[i] = x[i + 1] - x[i]; b[i] = 2 * (d[i - 1] + d[i]); c[i + 1] = (y[i + 1] - y[i]) / d[i]; c[i] = c[i + 1] - c[i]
        b[0] = -d[0]; b[nm1] = -d[n - 2]; c[0] = c[nm1] = 0.0
        if n > 3:
            c[0] = c[2] / (x[3] - x[1]) - c[1] / (x[2] - x[0]); c[nm1] = c[n - 2] / (x[n - 1] - x[n - 3]) - c[n - 3] / (x[n - 2] - x[n - 4])
            c[0] = c[0] * d[0] ** 2 / (x[3] - x[0]); c[nm1] = -c[nm1] * d[n - 2] ** 2 / (x[n - 1] - x[n - 4])
        for i in range(1, n):
            t = d[i - 1] / b[i - 1]; b[i] -= t * d[i - 1]; c[i] -= t * c[i - 1]
        c[nm1] /= b[nm1]
        for i in range(n - 2, -1, -1): c[i] = (c[i] - d[i] * c[i + 1]) / b[i]
        b[nm1] = (y[nm1] - y[n - 2]) / d[n - 2] + d[n - 2] * (c[n - 2] + 2 * c[nm1])
        for i in range(nm1):
            b[i] = (y[i + 1] - y[i]) / d[i] - d[i] * (c[i + 1] + 2 * c[i]); d[i] = (c[i + 1] - c[i]) / d[i]; c[i] = 3 * c[i]
        c[nm1] = 3 * c[nm1]; d[nm1] = d[n - 2]; s.b, s.c, s.d = b, c, d

    def __call__(s, v):
        k = int(np.clip(np.searchsorted(s.x, v) - 1, 0, len(s.x) - 1)); dx = v - s.x[k]
        return s.y[k] + dx * (s.b[k] + dx * (s.c[k] + dx * s.d[k]))


def _function(el):
    for f in el:
        tag = f.tag
        if tag == 'Constant': v = float(f.findtext('value')); return lambda *a: v
        if tag == 'LinearFunction': a_, b_ = _vec(f, 'coefficients', 2); return lambda x, *r: a_ * x + b_
        if tag == 'SimmSpline': return FMMSpline(_vec(f, 'x', 0), _vec(f, 'y', 0))
        if tag == 'PolynomialFunction': co = _vec(f, 'coefficients', 0); return lambda x, *r: np.polyval(co, x)
        if tag == 'MultiplierFunction':
            g = _function(f.find('function')) if f.find('function') is not None else _function(f); m = float(f.findtext('scale'))
            return lambda *a: m * g(*a)
    return None


class Model:
    def __init__(s, path):
        root = ET.parse(path).getroot(); M = root.find('Model'); s.bodies = {'ground': dict(meshes=[], wraps={})}
        for b in M.find('BodySet/objects'):
            wr = {}
            for w in b.iter('WrapCylinder'):
                wr[w.get('name')] = dict(H=_H(Ro.from_euler('XYZ', _vec(w, 'xyz_body_rotation')).as_matrix(), _vec(w, 'translation')),
                                         r=float(w.findtext('radius')), length=float(w.findtext('length')), quadrant=(w.findtext('quadrant') or 'all').strip())
            s.bodies[b.get('name')] = dict(meshes=[m.text.strip() for m in b.iter('mesh_file')], wraps=wr)
        s.coords, s.joints = {}, []
        for j in M.find('JointSet/objects'):
            fr = {}
            for f in j.iter('PhysicalOffsetFrame'):
                fr[f.get('name')] = dict(body=f.findtext('socket_parent').split('/')[-1], H=_H(Ro.from_euler('XYZ', _vec(f, 'orientation')).as_matrix(), _vec(f, 'translation')))
            def frame(sock):
                n_ = j.findtext(sock).strip()
                return fr[n_] if n_ in fr else dict(body=n_.split('/')[-1], H=np.eye(4))
            for c in j.iter('Coordinate'):
                s.coords[c.get('name')] = dict(default=float(c.findtext('default_value') or 0), range=_vec(c, 'range', 2), joint=j.get('name'))
            ax = []
            st = j.find('SpatialTransform')
            if st is not None:
                for t in st.findall('TransformAxis'):
                    cn = (t.findtext('coordinates') or '').split(); fn = _function(t)
                    ax.append(dict(kind='rot' if t.get('name').startswith('rot') else 'tra', axis=_vec(t, 'axis'), coords=cn, f=fn))
            elif j.tag == 'PinJoint':
                ax = [dict(kind='rot', axis=np.array([0, 0, 1.0]), coords=[c.get('name') for c in j.iter('Coordinate')], f=lambda x: x)]
            s.joints.append(dict(name=j.get('name'), type=j.tag, parent=frame('socket_parent_frame'), child=frame('socket_child_frame'), axes=ax))
        s.couplers = []
        cs = M.find('ConstraintSet/objects')
        for c in (cs if cs is not None else []):
            if c.tag == 'CoordinateCouplerConstraint':
                s.couplers.append(dict(dep=c.findtext('dependent_coordinate_name').strip(), ind=c.findtext('independent_coordinate_names').split(),
                                       f=_function(c.find('coupled_coordinates_function')), k=float(c.findtext('scale_factor') or 1)))
        s.muscles = {}
        for m in M.find('ForceSet/objects'):
            gp = m.find('GeometryPath')
            if gp is None: continue
            pts = [dict(body=p.findtext('socket_parent_frame').split('/')[-1], loc=_vec(p, 'location')) for p in gp.find('PathPointSet/objects')]
            wps = gp.find('PathWrapSet/objects')
            wraps = [dict(obj=w.findtext('wrap_object').strip(), range=_vec(w, 'range', 2).astype(int)) for w in (wps if wps is not None else [])]
            s.muscles[m.get('name')] = dict(points=pts, wraps=wraps, el=m)
        # joints in tree order from ground
        order, done = [], {'ground'}
        while len(order) < len(s.joints):
            nxt = [j for j in s.joints if j['parent']['body'] in done and j['child']['body'] not in done]
            if not nxt: break
            for j in nxt: order.append(j); done.add(j['child']['body'])
        s.joints = order

    def values(s, q):
        v = {k: c['default'] for k, c in s.coords.items()}; v.update(q or {})
        for c in s.couplers: v[c['dep']] = c['k'] * c['f'](*[v[i] for i in c['ind']])
        return v

    def joint_H(s, j, v, sp=1.0):
        """Joint's moving transform (parent offset frame -> child offset frame), translations scaled by the parent's factor."""
        R = np.eye(3); p = np.zeros(3)
        for a in j['axes']:
            val = a['f'](*[v[c] for c in a['coords']]) if a['coords'] else a['f'](0.0)
            ax = a['axis'] / np.linalg.norm(a['axis'])
            if a['kind'] == 'rot': R = R @ Ro.from_rotvec(val * ax).as_matrix()
            else: p = p + sp * val * ax
        return _H(R, p)

    def fk(s, q=None, scale=None):
        v = s.values(q); sc = lambda b: (scale or {}).get(b, 1.0); X = {'ground': np.eye(4)}
        for j in s.joints:
            Pf, Cf = j['parent'], j['child']; Hp = Pf['H'].copy(); Hp[:3, 3] *= sc(Pf['body']); Hc = Cf['H'].copy(); Hc[:3, 3] *= sc(Cf['body'])
            X[Cf['body']] = X[Pf['body']] @ Hp @ s.joint_H(j, v, sc(Pf['body'])) @ _inv(Hc)
        return X

    def wrap_object(s, name):
        for b, d in s.bodies.items():
            if name in d['wraps']: return b, d['wraps'][name]
        raise KeyError(name)

    def path(s, muscle, place, wrapobj=None, nwrap=24):
        """place(body, local point (n,3)) -> ground points. wrapobj(name) -> (4x4 cylinder frame in ground, radius); default from
        place on the model's own cylinder. Returns the polyline (straight segments, helical arcs where it wraps) and the
        polyline index of each path point."""
        m = s.muscles[muscle]; P = np.array([place(p['body'], p['loc'][None])[0] for p in m['points']]); out = [P[0]]; kn = [0]
        for i in range(len(P) - 1):
            seg = [P[i], P[i + 1]]
            for w in m['wraps']:
                lo, hi = w['range']; lo = 1 if lo < 0 else lo; hi = len(P) if hi < 0 else hi       # 1-based point range
                if not (lo - 1 <= i < hi - 1): continue
                Hc, r = wrapobj(w['obj'])
                arc = _wrap_cylinder(seg[0], seg[-1], Hc, r, nwrap)
                if arc is not None: seg = [seg[0], *arc, seg[-1]]; break
            out += seg[1:]; kn.append(len(out) - 1)
        return np.array(out), np.array(kn)


def _wrap_cylinder(A, B, Hc, r, nwrap):
    """Shortest path from A to B over an infinite cylinder (axis z of Hc, radius r), if the straight line cuts it: tangent
    lines + helix (the geodesic: z linear in the unrolled length). Returns the arc points or None."""
    Ri, ti = Hc[:3, :3], Hc[:3, 3]; a, b = Ri.T @ (A - ti), Ri.T @ (B - ti)
    a2, b2 = a[:2], b[:2]; ra, rb = np.linalg.norm(a2), np.linalg.norm(b2)
    if ra <= r or rb <= r: return None
    d = b2 - a2; u = np.clip(-(a2 @ d) / max(d @ d, 1e-30), 0, 1)
    if np.linalg.norm(a2 + u * d) >= r: return None
    best = None
    for sgn in (1, -1):
        ta = np.arctan2(a2[1], a2[0]) + sgn * np.arccos(r / ra); tb = np.arctan2(b2[1], b2[0]) - sgn * np.arccos(r / rb)
        dth = (sgn * (tb - ta)) % (2 * np.pi)
        L = np.sqrt(ra ** 2 - r ** 2) + r * dth + np.sqrt(rb ** 2 - r ** 2)
        if best is None or L < best[0]: best = (L, ta, sgn * dth, dth)
    L, ta, signed, dth = best; la = np.sqrt(ra ** 2 - r ** 2)
    th = ta + np.linspace(0, signed, nwrap); ul = la + r * np.abs(th - ta)
    z = a[2] + (b[2] - a[2]) * ul / L
    pts = np.c_[r * np.cos(th), r * np.sin(th), z]
    return pts @ Ri.T + ti


def surface_points(mesh, n):
    import trimesh
    return trimesh.sample.sample_surface_even(mesh, n)[0] if len(mesh.faces) else np.asarray(mesh.vertices)


def register(src_pts, tgt_pts, inits, iters=60):
    """Similarity (scale, rotation, translation) taking src_pts onto the surface samples tgt_pts: ICP (trimesh, Umeyama
    steps) from each initial 4x4 in inits; returns the best (4x4 with scale, mean distance both ways)."""
    import trimesh
    from scipy.spatial import cKDTree
    best = None
    for H0 in inits:
        H, Q, _ = trimesh.registration.icp(src_pts, tgt_pts, initial=H0, threshold=1e-9, max_iterations=iters, reflection=False, translation=True, scale=True)
        cost = 0.5 * (cKDTree(tgt_pts).query(Q)[0].mean() + cKDTree(Q).query(tgt_pts)[0].mean())   # both ways: a shrunk fit is not a good one
        if best is None or cost < best[1]: best = (H, float(cost))
    return best


def split_similarity(H):
    """4x4 similarity -> (rigid 4x4, scale)."""
    sc = np.cbrt(np.linalg.det(H[:3, :3])); return _H(H[:3, :3] / sc, H[:3, 3]), float(sc)


def pca_inits(src, tgt):
    """Initial similarities: centroids matched, principal axes matched (all proper sign flips), size from the spread."""
    cs, ct = src.mean(0), tgt.mean(0); Us = np.linalg.svd(src - cs, full_matrices=False)[2]; Ut = np.linalg.svd(tgt - ct, full_matrices=False)[2]
    k = np.sqrt(((tgt - ct) ** 2).sum(1).mean() / ((src - cs) ** 2).sum(1).mean()); out = []
    for sx in (1, -1):
        for sy in (1, -1):
            S = np.diag([sx, sy, sx * sy * np.linalg.det(Us) * np.linalg.det(Ut)]); R = Ut.T @ S @ Us
            out.append(_H(k * R, ct - k * R @ cs))
    return out


class Placed:
    """The model's joint chain placed on another skeleton. regs: body -> similarity 4x4 (model body frame -> that
    skeleton's rest space) from register(). Each body gets a rigid frame E_b and a scale s_b; the chain is scaled per body."""
    def __init__(s, model, regs):
        s.M = model; s.E, s.s = {}, {}
        for b, H in regs.items(): s.E[b], s.s[b] = split_similarity(H)

    def rel(s, root, body, q):
        X = s.M.fk(q, s.s); return _inv(X[root]) @ X[body]

    def rest_coord(s, root, body, coord, pts):
        """Coordinate value at which the chain puts body where it was registered (pts: model points of body, its frame)."""
        lo, hi = s.M.coords[coord]['range']; P = s.s[body] * pts; tgt = P @ s.E[body][:3, :3].T + s.E[body][:3, 3]
        def err(v):
            H = s.E[root] @ s.rel(root, body, {coord: v}); return np.linalg.norm(P @ H[:3, :3].T + H[:3, 3] - tgt, axis=1).mean()
        g = np.linspace(lo, hi, 211); e = [err(v) for v in g]; k = int(np.argmin(e))
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(err, bounds=(g[max(k - 1, 0)], g[min(k + 1, len(g) - 1)]), method='bounded')
        return float(r.x), float(r.fun)

    def motion(s, root, body, q, q0):
        """Rigid motion (rest space) taking body from its rest placement (chain at q0) to the chain at q, root held still."""
        return s.E[root] @ s.rel(root, body, q) @ _inv(s.rel(root, body, q0)) @ _inv(s.E[root])

    def point(s, body, loc):
        return s.E[body] @ np.r_[s.s[body] * np.asarray(loc), 1.0]

    def cylinder(s, name):
        b, w = s.M.wrap_object(name); H = w['H'].copy(); H[:3, 3] *= s.s[b]; return b, s.E[b] @ H, w['r'] * s.s[b]


def model_points(model, body, geom_dir, n=3000):
    """Even surface samples of a body's bone meshes (model frame, metres)."""
    import trimesh, pyvista as pv
    ms = [pv.read(os.path.join(geom_dir, f)).triangulate() for f in model.bodies[body]['meshes'] if os.path.exists(os.path.join(geom_dir, f))]
    return surface_points(trimesh.util.concatenate([trimesh.Trimesh(np.asarray(m.points), m.faces.reshape(-1, 4)[:, 1:], process=False) for m in ms]), n)


def fit_bodies(model, geom_dir, targets, children=()):
    """Place the model's bones on another skeleton. targets: body -> surface samples of the matching bone there.
    Bodies not in children: ICP from principal-axis starts. children: (parent, child, coordinate): ICP started from the
    model's chain at a sweep of that coordinate (so a near-symmetric bone such as the kneecap is not fitted upside down).
    Returns body -> similarity 4x4, and body -> mean fit distance (target units)."""
    from scipy.spatial import cKDTree
    S = {b: model_points(model, b, geom_dir) for b in targets}; regs, err = {}, {}
    kids = {c for _, c, _ in children}
    for b in targets:
        if b not in kids: regs[b] = register(S[b], targets[b], pca_inits(S[b], targets[b]))[0]
    for p, c, co in children:
        P = Placed(model, {p: regs[p]}); P.s[c] = P.s[p]; lo, hi = model.coords[co]['range']; inits = []
        for v in np.linspace(lo, hi, 15):
            H = P.E[p] @ P.rel(p, c, {co: v}); H = H.copy(); H[:3, :3] *= P.s[p]; inits.append(H)
        regs[c] = register(S[c], targets[c], inits)[0]
    for b, H in regs.items():
        Q = S[b] @ H[:3, :3].T + H[:3, 3]; err[b] = float(0.5 * (cKDTree(targets[b]).query(Q)[0].mean() + cKDTree(Q).query(targets[b])[0].mean()))
    return regs, err, S


def _parent_of(model):
    return {j['child']['body']: j['parent']['body'] for j in model.joints}


def placed_frame(P, body, q=None):
    """Rest frame and scale of any body: registered ones as fitted; others carried from their nearest registered
    ancestor through the model's chain (at coordinates q, default the model's defaults), with that ancestor's scale."""
    if body in P.E: return P.E[body], P.s[body]
    par = _parent_of(P.M); a = body
    while a not in P.E: a = par[a]
    sc = dict(P.s); X = P.M.fk(q, {b: sc.get(b, P.s[a]) for b in P.M.bodies})
    return P.E[a] @ _inv(X[a]) @ X[body], P.s[a]


def nearest_placed(P, body):
    par = _parent_of(P.M); a = body
    while a not in P.E: a = par[a]
    return a
