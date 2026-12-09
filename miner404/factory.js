function factory404(THREE) {
  const F = {};
  const C = (c) => new THREE.Color(c);
  const S = (c) => new THREE.Color(c).convertLinearToSRGB();
  const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
  const fract = (x) => x - Math.floor(x);
  const h2 = (x, y, s) => fract(Math.sin(x * 127.1 + y * 311.7 + s * 74.7) * 43758.5453);
  function vnoise(x, y, s) {
    const xi = Math.floor(x), yi = Math.floor(y), xf = x - xi, yf = y - yi;
    const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
    const a = h2(xi, yi, s), b = h2(xi + 1, yi, s), c = h2(xi, yi + 1, s), d = h2(xi + 1, yi + 1, s);
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
  }
  function fbm(x, y, s, o) {
    let t = 0, w = 0.5, f = 1;
    for (let i = 0; i < (o || 4); i++) { t += w * vnoise(x * f, y * f, s + i); f *= 2; w *= 0.5; }
    return t / (1 - Math.pow(0.5, o || 4));
  }
  F.hash = h2; F.noise = vnoise; F.fbm = fbm; F.clamp = clamp;

  // Height field 0..1 per texel for each surface kind (u, v in 0..1, tiles seamlessly where it matters).
  const KINDS = {
    plain: (u, v, s) => 0.5 + 0.12 * (fbm(u * 8, v * 8, s, 3) - 0.5),
    noise: (u, v, s, q) => fbm(u * 6 * q, v * 6 * q, s, 5),
    wood: (u, v, s, q) => { const g = fbm(u * 2, v * 18 * q, s, 4); return 0.5 + 0.5 * Math.sin((u * 26 * q + g * 7) * 1.0) * 0.6 + 0.2 * fbm(u * 40, v * 3, s + 9, 2) - 0.1; },
    fabric: (u, v, s, q) => { const a = Math.sin(u * Math.PI * 2 * 64 * q), b = Math.sin(v * Math.PI * 2 * 64 * q); return 0.5 + 0.22 * (a > 0 ? b : -b) + 0.1 * (fbm(u * 20, v * 20, s, 3) - 0.5); },
    knit: (u, v, s, q) => { const x = u * 40 * q, y = v * 28 * q, k = fract(x) - 0.5, r = fract(y + Math.abs(k) * 0.9); return 0.35 + 0.55 * Math.sin(r * Math.PI) * (1 - Math.abs(k)); },
    leather: (u, v, s, q) => { const c = fbm(u * 30 * q, v * 30 * q, s, 3); return 0.55 + 0.35 * (c - 0.5) - 0.25 * Math.max(0, 0.04 - Math.abs(fbm(u * 9, v * 9, s + 3, 3) - 0.5)) * 10; },
    brushed: (u, v, s, q) => 0.5 + 0.25 * (fbm(u * 2, v * 260 * q, s, 3) - 0.5),
    plastic: (u, v, s, q) => 0.5 + 0.06 * (fbm(u * 60 * q, v * 60 * q, s, 2) - 0.5),
    rubber: (u, v, s, q) => 0.5 + 0.18 * (h2(Math.floor(u * 180 * q), Math.floor(v * 180 * q), s) - 0.5),
    stone: (u, v, s, q) => { const a = fbm(u * 5 * q, v * 5 * q, s, 5); return clamp(0.3 + a * 0.8 - 0.3 * Math.max(0, 0.03 - Math.abs(fbm(u * 7, v * 7, s + 5, 4) - 0.5)) * 30, 0, 1); },
    concrete: (u, v, s, q) => 0.5 + 0.3 * (fbm(u * 14 * q, v * 14 * q, s, 5) - 0.5) - (h2(Math.floor(u * 300), Math.floor(v * 300), s) > 0.985 ? 0.4 : 0),
    paper: (u, v, s, q) => 0.5 + 0.1 * (fbm(u * 40 * q, v * 40 * q, s, 4) - 0.5),
    ceramic: (u, v, s, q) => 0.5 + 0.04 * (fbm(u * 10 * q, v * 10 * q, s, 3) - 0.5),
    stripes: (u, v, s, q) => 0.5 + 0.5 * Math.sign(Math.sin(v * Math.PI * 2 * 8 * q)),
    checker: (u, v, s, q) => ((Math.floor(u * 8 * q) + Math.floor(v * 8 * q)) % 2 ? 1 : 0),
    grid: (u, v, s, q) => (fract(u * 10 * q) < 0.08 || fract(v * 10 * q) < 0.08 ? 0 : 1),
    dots: (u, v, s, q) => { const x = fract(u * 12 * q) - 0.5, y = fract(v * 12 * q) - 0.5; return x * x + y * y < 0.09 ? 0 : 1; },
    tiles: (u, v, s, q) => (fract(u * 6 * q) < 0.04 || fract(v * 6 * q) < 0.04 ? 0.1 : 0.55 + 0.15 * (fbm(u * 20, v * 20, s, 3) - 0.5)),
    quilt: (u, v, s, q) => { const a = fract((u + v) * 6 * q), b = fract((u - v) * 6 * q); return Math.min(1, Math.min(a, 1 - a, b, 1 - b) * 9); },
    perforated: (u, v, s, q) => { const x = fract(u * 30 * q) - 0.5, y = fract(v * 30 * q) - 0.5; return x * x + y * y < 0.06 ? 0 : 1; },
    scales: (u, v, s, q) => { const y = v * 16 * q, x = u * 16 * q + (Math.floor(y) % 2) * 0.5, dx = fract(x) - 0.5, dy = fract(y); return clamp(1 - Math.sqrt(dx * dx + dy * dy) * 1.4, 0, 1); },
    bark: (u, v, s, q) => { const g = fbm(u * 10 * q, v * 2 * q, s, 5); return clamp(0.2 + g * 1.0 - (fract(u * 14 * q + g * 2) < 0.12 ? 0.5 : 0), 0, 1); },
    fur: (u, v, s, q) => 0.5 + 0.35 * (fbm(u * 120 * q, v * 12 * q, s, 3) - 0.5),
  };
  const texCache = new Map();
  // F.tex(kind, {color, color2, size, repeat, scale, seed, contrast}) -> {map, bump}. color2 = the dark/recessed shade.
  F.tex = function (kind, o) {
    o = o || {};
    const key = JSON.stringify([kind, o]);
    if (texCache.has(key)) return texCache.get(key);
    const n = o.size || 256, q = o.scale || 1, s = o.seed || 1, k = o.contrast == null ? 1 : o.contrast;
    const fn = KINDS[kind] || KINDS.plain;
    // The texture's mean equals the requested color: variation is centered on it (+-12% by default, contrast scales it).
    // With color2 the pattern runs between color (raised) and color2 (recessed), mean in between, for two-tone prints.
    const c1 = S(o.color == null ? 0xbbbbbb : o.color), two = o.color2 != null, c2 = two ? S(o.color2) : null;
    const hs = new Float32Array(n * n); let mean = 0;
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const v = clamp(fn(x / n, y / n, s, q), 0, 1); hs[y * n + x] = v; mean += v; }
    mean /= n * n;
    const col = new Uint8Array(n * n * 4), bmp = new Uint8Array(n * n * 4), amp = 0.12 * k;
    for (let j = 0; j < n * n; j++) {
      const hgt = hs[j], i = j * 4;
      if (two) { const t = clamp(0.5 + (hgt - 0.5) * k, 0, 1); col[i] = 255 * (c2.r + (c1.r - c2.r) * t); col[i + 1] = 255 * (c2.g + (c1.g - c2.g) * t); col[i + 2] = 255 * (c2.b + (c1.b - c2.b) * t); }
      else { const f = 1 + (hgt - mean) * 2 * amp; col[i] = clamp(255 * c1.r * f, 0, 255); col[i + 1] = clamp(255 * c1.g * f, 0, 255); col[i + 2] = clamp(255 * c1.b * f, 0, 255); }
      col[i + 3] = 255; bmp[i] = bmp[i + 1] = bmp[i + 2] = 255 * hgt; bmp[i + 3] = 255;
    }
    const mk = (d, srgb) => {
      const t = new THREE.DataTexture(d, n, n);
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      const r = o.repeat == null ? [1, 1] : Array.isArray(o.repeat) ? o.repeat : [o.repeat, o.repeat];
      t.repeat.set(r[0], r[1]);
      t.magFilter = THREE.LinearFilter; t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true;
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      t.needsUpdate = true; return t;
    };
    const out = { map: mk(col, true), bump: mk(bmp, false) };
    texCache.set(key, out);
    return out;
  };
  // Label / print texture: draw(set) where set(x, y, hex) paints pixel x,y (0..size-1, y down) ; returns DataTexture.
  F.paint = function (size, bg, draw) {
    const n = size || 256, d = new Uint8Array(n * n * 4), b = S(bg == null ? 0xffffff : bg);
    for (let i = 0; i < n * n; i++) { d[i * 4] = b.r * 255; d[i * 4 + 1] = b.g * 255; d[i * 4 + 2] = b.b * 255; d[i * 4 + 3] = 255; }
    const tmp = new THREE.Color();
    const set = (x, y, hex) => { x = Math.floor(x); y = Math.floor(y); if (x < 0 || y < 0 || x >= n || y >= n) return; tmp.set(hex).convertLinearToSRGB(); const i = ((n - 1 - y) * n + x) * 4; d[i] = tmp.r * 255; d[i + 1] = tmp.g * 255; d[i + 2] = tmp.b * 255; };
    const rect = (x0, y0, x1, y1, hex) => { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) set(x, y, hex); };
    const disc = (cx, cy, r, hex) => { for (let y = cy - r; y <= cy + r; y++) for (let x = cx - r; x <= cx + r; x++) if ((x - cx) ** 2 + (y - cy) ** 2 <= r * r) set(x, y, hex); };
    draw(set, rect, disc, n);
    const t = new THREE.DataTexture(d, n, n); t.colorSpace = THREE.SRGBColorSpace; t.magFilter = THREE.LinearFilter;
    t.minFilter = THREE.LinearMipmapLinearFilter; t.generateMipmaps = true; t.needsUpdate = true; return t;
  };
  const matCache = new Map();
  // F.mat(color, {kind, color2, rough, metal, bump, repeat, scale, seed, contrast, clearcoat, sheen, opacity, side, emissive, map})
  F.mat = function (color, o) {
    o = o || {};
    const key = JSON.stringify([color, o.kind, o.color2, o.rough, o.metal, o.bump, o.repeat, o.scale, o.seed, o.contrast, o.clearcoat, o.sheen, o.opacity, o.side, o.emissive]);
    if (!o.map && matCache.has(key)) return matCache.get(key);
    const p = { color: o.kind && !o.map ? 0xffffff : color, roughness: o.rough == null ? 0.6 : o.rough, metalness: o.metal == null ? 0 : o.metal };
    if (o.map) p.map = o.map;
    else if (o.kind) {
      const t = F.tex(o.kind, { color, color2: o.color2, repeat: o.repeat, scale: o.scale, seed: o.seed, contrast: o.contrast, size: o.size });
      p.map = t.map; p.bumpMap = t.bump; p.bumpScale = o.bump == null ? 0.6 : o.bump;
    }
    if (o.opacity != null && o.opacity < 1) { p.transparent = true; p.opacity = o.opacity; p.depthWrite = false; }
    if (o.side === 'double') p.side = THREE.DoubleSide;
    if (o.emissive != null) { p.emissive = C(o.emissive); p.emissiveIntensity = o.emissiveIntensity || 0.6; }
    let m;
    if (o.clearcoat != null || o.sheen != null || o.transmission != null) {
      if (o.clearcoat != null) { p.clearcoat = o.clearcoat; p.clearcoatRoughness = 0.15; }
      if (o.sheen != null) { p.sheen = o.sheen; p.sheenColor = C(color); }
      m = new THREE.MeshPhysicalMaterial(p);
    } else m = new THREE.MeshStandardMaterial(p);
    if (!o.map) matCache.set(key, m);
    return m;
  };

  // ---------- geometry ----------
  // Rounded box: w,h,d with corner radius r (clamped), smooth corners (seg per corner).
  F.rbox = function (w, h, d, r, seg) {
    r = Math.min(r == null ? Math.min(w, h, d) * 0.08 : r, w / 2 - 1e-4, h / 2 - 1e-4, d / 2 - 1e-4);
    seg = seg || 4;
    const g = new THREE.BoxGeometry(w, h, d, 2 * seg + 1, 2 * seg + 1, 2 * seg + 1);
    const p = g.attributes.position, v = new THREE.Vector3(), inner = new THREE.Vector3(w / 2 - r, h / 2 - r, d / 2 - r);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const c = new THREE.Vector3(clamp(v.x, -inner.x, inner.x), clamp(v.y, -inner.y, inner.y), clamp(v.z, -inner.z, inner.z));
      const off = v.clone().sub(c);
      if (off.lengthSq() > 1e-12) v.copy(c.add(off.normalize().multiplyScalar(r)));
      p.setXYZ(i, v.x, v.y, v.z);
    }
    g.computeVertexNormals(); return g;
  };
  // Cushion / pillow: rounded box whose faces bulge outward by puff (fraction of the smallest size).
  F.cushion = function (w, h, d, puff, r) {
    const g = F.rbox(w, h, d, r == null ? Math.min(w, h, d) * 0.3 : r, 6), p = g.attributes.position, v = new THREE.Vector3();
    const k = (puff == null ? 0.15 : puff) * Math.min(w, h, d);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const fx = 1 - (2 * v.x / w) ** 2, fy = 1 - (2 * v.y / h) ** 2, fz = 1 - (2 * v.z / d) ** 2;
      p.setXYZ(i, v.x, v.y * (1 + k / h * 2 * Math.max(0, fx * fz)), v.z * (1 + k / d * 2 * Math.max(0, fx * fy)));
    }
    g.computeVertexNormals(); return g;
  };
  // 2D shapes. pts = [[x,y],...]. rrect: rounded rectangle centered.
  F.shape = function (pts, holes) {
    const s = new THREE.Shape(pts.map((q) => new THREE.Vector2(q[0], q[1])));
    (holes || []).forEach((hp) => s.holes.push(hp instanceof THREE.Path ? hp : new THREE.Path(hp.map((q) => new THREE.Vector2(q[0], q[1])))));
    return s;
  };
  F.rrectPts = function (w, h, r, n) {
    r = Math.min(r, w / 2, h / 2); n = n || 6; const pts = [];
    const cs = [[w / 2 - r, h / 2 - r, 0], [-w / 2 + r, h / 2 - r, 1], [-w / 2 + r, -h / 2 + r, 2], [w / 2 - r, -h / 2 + r, 3]];
    cs.forEach(([cx, cy, q]) => { for (let i = 0; i <= n; i++) { const a = (q + i / n) * Math.PI / 2; pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]); } });
    return pts;
  };
  F.circlePts = function (r, n, cx, cy) { const p = []; n = n || 32; for (let i = 0; i < n; i++) { const a = -i / n * Math.PI * 2; p.push([(cx || 0) + r * Math.cos(a), (cy || 0) + r * Math.sin(a)]); } return p; };
  // Extrude an outline (pts or Shape) along +Z by depth, centered on z=0, with a rounded bevel of size bevel.
  F.extrude = function (outline, depth, bevel, holes, curveSeg) {
    const s = outline instanceof THREE.Shape ? outline : F.shape(outline, holes);
    const b = bevel == null ? Math.min(depth * 0.2, 0.02) : bevel;
    const g = new THREE.ExtrudeGeometry(s, { depth: Math.max(1e-4, depth - 2 * b), bevelEnabled: b > 0, bevelThickness: b, bevelSize: b, bevelSegments: 4, curveSegments: curveSeg || 24 });
    g.translate(0, 0, -(depth - 2 * b) / 2); g.computeVertexNormals(); return g;
  };
  // Lathe from a profile [[radius, y], ...] (bottom to top). wall > 0 makes a hollow vessel with that wall thickness
  // (outside up, round rim, inside down to a floor of the same thickness). smooth: spline-resample the profile.
  F.lathe = function (profile, o) {
    o = o || {};
    let pts = profile.map((q) => new THREE.Vector2(Math.max(0, q[0]), q[1]));
    if (o.smooth !== false && pts.length > 2) pts = new THREE.SplineCurve(pts).getPoints(Math.max(24, pts.length * 8));
    if (o.wall) {
      const w = o.wall, inner = [];
      for (let i = pts.length - 1; i >= 0; i--) { const q = pts[i]; if (q.y > pts[0].y + w) inner.push(new THREE.Vector2(Math.max(0, q.x - w), q.y)); }
      const top = pts[pts.length - 1], rim = [];
      for (let i = 1; i < 6; i++) { const a = i / 6 * Math.PI; rim.push(new THREE.Vector2(top.x - w / 2 + Math.cos(a) * w / 2, top.y + Math.sin(a) * w / 2)); }
      pts = [new THREE.Vector2(0, pts[0].y), ...pts, ...rim, ...inner, new THREE.Vector2(0, pts[0].y + w)];
    } else if (o.closed !== false) {
      if (pts[0].x > 0) pts.unshift(new THREE.Vector2(0, pts[0].y));
      const l = pts[pts.length - 1]; if (l.x > 0) pts.push(new THREE.Vector2(0, l.y));
    }
    const g = new THREE.LatheGeometry(pts, o.seg || 64); g.computeVertexNormals(); return g;
  };
  // Tube through points [[x,y,z],...] with radius r (number, or function t->r for taper), closed loop optional.
  F.tube = function (points, r, o) {
    o = o || {};
    const curve = new THREE.CatmullRomCurve3(points.map((q) => new THREE.Vector3(q[0], q[1], q[2])), !!o.closed, 'catmullrom', o.tension == null ? 0.5 : o.tension);
    const seg = o.seg || Math.max(32, points.length * 12), rs = o.rseg || 16;
    const g = new THREE.TubeGeometry(curve, seg, typeof r === 'number' ? r : 1, rs, !!o.closed);
    if (typeof r === 'function') {
      const p = g.attributes.position, v = new THREE.Vector3(), c = new THREE.Vector3();
      for (let i = 0; i <= seg; i++) {
        const t = i / seg; curve.getPointAt(t, c);
        for (let j = 0; j <= rs; j++) { const k = i * (rs + 1) + j; v.fromBufferAttribute(p, k).sub(c).multiplyScalar(r(t)).add(c); p.setXYZ(k, v.x, v.y, v.z); }
      }
      g.computeVertexNormals();
    }
    return g;
  };
  // Cylinder (rod) between two points a, b with radius r (r2 = other end radius); returns a Mesh.
  F.rod = function (a, b, r, mat, r2, rseg) {
    const A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), len = A.distanceTo(B);
    const m = new THREE.Mesh(new THREE.CylinderGeometry(r2 == null ? r : r2, r, len, rseg || 16), mat);
    m.position.copy(A).add(B).multiplyScalar(0.5);
    m.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), B.clone().sub(A).normalize());
    return m;
  };
  // Displace any geometry: fn(v: Vector3, i) mutates v. Needs enough segments.
  F.deform = function (g, fn) {
    const p = g.attributes.position, v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i); fn(v, i); p.setXYZ(i, v.x, v.y, v.z); }
    g.computeVertexNormals(); return g;
  };
  // Organic blob: sphere scaled to (sx,sy,sz) with noise bumps of amplitude amp.
  F.blob = function (sx, sy, sz, amp, seed, seg) {
    const g = new THREE.SphereGeometry(1, seg || 48, Math.round((seg || 48) * 0.75));
    return F.deform(g, (v) => { const n = 1 + (amp || 0) * (fbm(v.x * 2 + 5, v.y * 2 + v.z * 1.3, seed || 1, 3) - 0.5); v.set(v.x * sx * n, v.y * sy * n, v.z * sz * n); });
  };
  // Surface-of-sections: loft through cross-sections. sections = [{y, w, d, r}] rounded rectangles stacked along Y.
  F.loft = function (sections, n) {
    n = n || 48; const rows = sections.length, pos = [], uv = [], idx = [];
    sections.forEach((s, j) => {
      const pts = F.rrectPts(s.w, s.d, s.r == null ? Math.min(s.w, s.d) * 0.25 : s.r, 8), L = pts.length;
      for (let i = 0; i <= n; i++) { const q = pts[Math.floor(i / n * L) % L]; pos.push(q[0] + (s.x || 0), s.y, -q[1] + (s.z || 0)); uv.push(i / n, j / (rows - 1)); }
    });
    for (let j = 0; j < rows - 1; j++) for (let i = 0; i < n; i++) { const a = j * (n + 1) + i, b = a + n + 1; idx.push(a, b, a + 1, b, b + 1, a + 1); }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx); g.computeVertexNormals(); return g;
  };

  // ---------- placement ----------
  // F.add(parent, geometry, material, [x,y,z], [rx,ry,rz], [sx,sy,sz]) -> mesh
  F.add = function (parent, g, m, p, r, s) {
    const mesh = g.isObject3D ? g : new THREE.Mesh(g, m);
    if (p) mesh.position.set(p[0], p[1], p[2]);
    if (r) mesh.rotation.set(r[0], r[1], r[2]);
    if (s) typeof s === 'number' ? mesh.scale.setScalar(s) : mesh.scale.set(s[0], s[1], s[2]);
    parent.add(mesh); return mesh;
  };
  // Repeat one geometry n times as an InstancedMesh: place(i, dummy:Object3D) sets dummy.position/rotation/scale.
  F.repeat = function (parent, g, m, n, place) {
    const im = new THREE.InstancedMesh(g, m, n), d = new THREE.Object3D();
    for (let i = 0; i < n; i++) { d.position.set(0, 0, 0); d.rotation.set(0, 0, 0); d.scale.set(1, 1, 1); place(i, d); d.updateMatrix(); im.setMatrixAt(i, d.matrix); }
    im.instanceMatrix.needsUpdate = true; parent.add(im); return im;
  };
  // n copies around the Y axis at radius rad (phase a0), each facing outward.
  F.ring = function (parent, g, m, n, rad, y, a0) {
    return F.repeat(parent, g, m, n, (i, d) => { const a = (a0 || 0) + i / n * Math.PI * 2; d.position.set(Math.sin(a) * rad, y || 0, Math.cos(a) * rad); d.rotation.y = a; });
  };
  F.group = function (parent, p, r) { const g = new THREE.Group(); if (p) g.position.set(...p); if (r) g.rotation.set(...r); if (parent) parent.add(g); return g; };
  // Thin dark seam / groove line along a path of points (for panel gaps, stitches, edges).
  F.seam = function (parent, points, width, color) { return F.add(parent, F.tube(points, width || 0.004, { rseg: 6 }), F.mat(color == null ? 0x2a2a2a : color, { rough: 0.8 })); };
  return F;
}
