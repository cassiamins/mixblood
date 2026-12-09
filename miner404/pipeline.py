from __future__ import annotations

import difflib
import hashlib
import io
import json
import math
import random
import re
import subprocess
import time
import traceback
from pathlib import Path
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from typing import Any, Protocol, Unpack, cast

import numpy as np
from PIL import Image
from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response, ResponseInputParam
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

from . import match as photo_match
from . import patch, photo, prompts
from .stretch import stretches_by_edits, stretches_whole_object
from .powfix import fix_unary_pow
from .budget import CREDIT_LIMIT, PRICING, SAFETY, Budget, worst_case
from .fallback import fallback_module
from .images import (
    data_url, detail_sheet, detail_zooms, lost_detail, object_closeup, object_share, png_data_url, texture, to_jpeg,
    view_sheet, zoomed_views,
)

SOL = "gpt-6.1-sol"
SOL6 = "gpt-6-sol"
ASTRA = "gpt-6-astra"
SELECT_EFFORT = "low"
GATE_EFFORT = "medium"  # the step gate's effort; a short structured call, kept below the rewrite effort
GATE_MAX_OUTPUT = 16384
GENERATE_MAX_OUTPUT = 32768
SELECT_MAX_OUTPUT = 8192
GARBAGE_PENALTY = 2.0
ASTRA_MAX_OUTPUT = 22000
EFFORT_MAX_OUTPUT = {"xhigh": 44000, "max": 64000}
GRID_WEIGHT = 0.25
PARENT_MARGIN = 0.25
JOIN_ATTEMPTS = 6
RENDER_WAITS = (5, 10, 20, 40, 60, 60)
RENDER_TIMEOUT_RETRIES = 2
RENDER_THROTTLE_RETRIES = 60  # HTTP 429 from a busy renderer: wait 2-10 s and send the same render again, up to ~10 min
CHAIN_ROOM = 24
OPTIONAL_ROOM = 12
DRAFT_ID = 1
REDRAFT_ID = 50
REWRITE_BASE = 100
REPAIR_OFFSET = 5000
SELECT_ID = 9000
FINAL_SELECT_ID = 9800
TEXT_READ_ID = 9985  # the text read-out before the drafts
CHECKLIST_ID = 9983  # one reading of the photo into a part list
DETAIL_FROM = 3  # from the detail rewrite, a kept change that lost fine detail is shown to the next rewrite
PARTS_STEPS = 3  # the playbook rewrite still leads with parts; a shape, materials, or details focus is the whole call
ZOOM_FROM, ZOOM_UNTIL = 3, 11  # the details rewrite and the detail patch also see the photo's busiest areas, enlarged
STAND_PITCH = 45
STAND_LEAD = 0.04
STAND_KEY = (255, 0, 255)
TEXT_CHECK_ID = 9984  # a second, independent text read; only items both reads agree on are passed on
CHECK_ID = 9950
ISSUE_ID = 9700  # ending rounds: 9700+ reads the one issue, 9710+ fixes it
CRITIQUE_ID = 9400
# soft and organic objects (upholstery, fabric, fur, foliage, fruit, cream): many such words in the draft critique mark the prompt
SOFT_WORDS = re.compile(r"\b(upholster\w*|velvet\w*|fabric\w*|cushion\w*|tuft\w*|leather\w*|pillow\w*|plush\w*|fur\b|furry|fuzz\w*|fluff\w*"
                        r"|bristle\w*|fleece|felt\b|wool\w*|knit\w*|leaf|leaves|foliage|rosette|petal\w*|succulent\w*|stem\b|soil\b"
                        r"|berr(?:y|ies)|strawberr\w*|blueberr\w*|fruit\w*|cream\w*|frosting|mousse|cake|sponge\w*)")
SOFT_MIN = 20
JUDGE_DRAW = 0.7
GATE_MATCH_W = 1.0  # weight of the pixel photo-match lift in the gate (penalty points per match unit)
GATE_T = 0.0  # with a photo-match, the child stays if gap + GATE_MATCH_W * lift >= -GATE_T
CHECK_SEVERITY = 5

FRONT_JUDGE = RenderOptions(thetas=(30, 330, 0, 0), phis=(0, 0, 15, -30), img_size=1024, gap=0, bg_color="ffffff",
                            lighting="neutral")
GRID_VIEW = RenderOptions(lighting="neutral")
LOW_VIEW = RenderOptions(thetas=(0.0, 90.0), phis=(0.0, 0.0), img_size=128, gap=0, bg_color="ff00ff", lighting="neutral")
PHOTO_VIEW = RenderOptions(thetas=(0.0,), phis=(0.0,), img_size=256, gap=0, bg_color="ff00ff", lighting="neutral")
# The eight white cameras the best-view voter searches, in the judge's order. Front cameras are the ones later steps can repair.
BEST_CAMERAS = (
    ("front-left at 30 degrees", True),
    ("front-right at 30 degrees", True),
    ("front from slightly below", True),
    ("front from 30 degrees above", True),
    ("the right side", False),
    ("the back", False),
    ("the left side", False),
    ("the top", False),
)
BEST_VIEW = RenderOptions(thetas=(30, 330, 0, 0, 90, 180, 270, 0), phis=(0, 0, 15, -30, 0, 0, 0, -90),
                          img_size=256, gap=0, bg_color="ff00ff", lighting="neutral")

WRAPPER = """
function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) mesh.parent.remove(mesh);
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  for (let pass = 0; pass < 8; pass++) {
    const found = __textures404(root);
    let total = 0;
    let largest = null;
    for (const texture of found.keys()) {
      total += texture.image.data.byteLength;
      if (!largest || texture.image.data.byteLength > largest.image.data.byteLength) largest = texture;
    }
    if (total <= limit || !largest || largest.image.width < 16 || largest.image.height < 16) return;
    const width = largest.image.width;
    const height = largest.image.height;
    const data = largest.image.data;
    const channels = Math.round(data.length / (width * height));
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const size = halfWidth * halfHeight * channels;
    const out = data instanceof Float32Array ? new Float32Array(size)
      : data instanceof Uint16Array ? new Uint16Array(size) : new Uint8Array(size);
    for (let y = 0; y < halfHeight; y++) {
      for (let x = 0; x < halfWidth; x++) {
        for (let c = 0; c < channels; c++) {
          const a = ((2 * y) * width + 2 * x) * channels + c;
          const b = a + channels;
          const d = a + width * channels;
          out[(y * halfWidth + x) * channels + c] = (data[a] + data[b] + data[d] + data[d + channels]) / 4;
        }
      }
    }
    const smaller = new THREE.DataTexture(out, halfWidth, halfHeight, largest.format, largest.type);
    smaller.wrapS = largest.wrapS;
    smaller.wrapT = largest.wrapT;
    smaller.magFilter = largest.magFilter;
    smaller.minFilter = largest.minFilter;
    smaller.generateMipmaps = largest.generateMipmaps;
    smaller.colorSpace = largest.colorSpace;
    smaller.flipY = largest.flipY;
    smaller.repeat.copy(largest.repeat);
    smaller.offset.copy(largest.offset);
    smaller.needsUpdate = true;
    for (const [material, key] of found.get(largest)) material[key] = smaller;
  }
}

export default function generate(THREE) {
  const root = new THREE.Group();
  root.add(__asset404(THREE));
  if (__drawCalls404(root) > 200) __mergeByMaterial404(THREE, root);
  __shrinkTextures404(THREE, root, 4100000);
  const box = new THREE.Box3().setFromObject(root);
  const size = box.getSize(new THREE.Vector3());
  const extent = Math.max(size.x, size.y, size.z);
  if (extent > 0 && Number.isFinite(extent)) {
    const center = box.getCenter(new THREE.Vector3());
    const scale = 0.95 / extent;
    root.scale.setScalar(scale);
    root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);
  }
  return root;
}
"""
_FIT = "  const box = new THREE.Box3().setFromObject(root);\n"
_TILT = """  const __low = new THREE.Box3().setFromObject(root, true).getSize(new THREE.Vector3());
  if (__low.y < 0.5 * Math.max(__low.x, __low.z)) root.rotation.x = 15 * Math.PI / 180;
"""


_EXPORT_LINE = "export default function generate(THREE) {\n"
_OUTLINE_FUNCTION = """
function __bake404(THREE, root) {
  root.updateMatrixWorld(true);
  let vertices = 0;
  root.traverse(function (node) {
    if (node.geometry && node.geometry.attributes.position && !node.isInstancedMesh) vertices += node.geometry.attributes.position.count;
  });
  if (vertices > 200000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    places.set(node, place);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (node.matrixWorld.determinant() < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && node.matrixWorld.determinant() < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
  });
  root.updateMatrixWorld(true);
}
"""
_BAKE_RESET = "    node.scale.set(1, 1, 1);\n  });\n  root.updateMatrixWorld(true);\n}\n"
_BAKE_RESET_FIXED = "    node.scale.set(1, 1, 1);\n    node.updateMatrix();\n  });\n  root.updateMatrixWorld(true);\n}\n"


def chain_wrapper(fill: float, outline_fit: bool = False) -> str:
    wrapper = WRAPPER.replace(_FIT, _TILT + _FIT, 1).replace("0.95 / extent", f"{fill} / extent", 1)
    if outline_fit:
        bake = _OUTLINE_FUNCTION.replace(_BAKE_RESET, _BAKE_RESET_FIXED, 1)
        wrapper = wrapper.replace(_FIT, "  __bake404(THREE, root);\n" + _FIT, 1).replace(_EXPORT_LINE, bake + "\n" + _EXPORT_LINE, 1)
    return wrapper


FACTORY_JS = Path(__file__).with_name("factory.js").read_text(encoding="utf-8")


def stood_up(source: str, pitch: int) -> str:
    """Turn the asset about X before the fit, so a face that points up turns toward the front."""
    call = "root.add(__asset404(THREE));"
    turned = (f"const __stand404 = new THREE.Group(); __stand404.rotation.x = {pitch} * Math.PI / 180; "
              "__stand404.add(__asset404(THREE)); root.add(__stand404);")
    return source.replace(call, turned, 1)


def keyed(png: bytes) -> np.ndarray:
    grid = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.float32)
    return np.sqrt(((grid - np.array(STAND_KEY, dtype=np.float32)) ** 2).sum(axis=2)) > 60.0


def is_low(source: str, renderer: Renderer) -> bool:
    """True when the object's height is under half its width or depth."""
    mask = keyed(renderer.render(source, LOW_VIEW))
    front, side = mask[:, :128], mask[:, 128:]
    if not front.any() or not side.any():
        return False
    height = np.ptp(np.flatnonzero(front.any(axis=1))) + 1
    width = np.ptp(np.flatnonzero(front.any(axis=0))) + 1
    depth = np.ptp(np.flatnonzero(side.any(axis=0))) + 1
    return bool(height < 0.5 * max(width, depth))


def outline(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(ys):
        return None
    crop = Image.fromarray((mask[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1] * 255).astype(np.uint8))
    scale = 200 / max(crop.size)
    crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (256, 256), 0)
    canvas.paste(crop, ((256 - crop.width) // 2, (256 - crop.height) // 2))
    return np.asarray(canvas) > 127


def photo_outline(image: bytes) -> np.ndarray | None:
    photo = Image.open(io.BytesIO(image)).convert("RGB")
    small = np.asarray(photo.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    mask = np.sqrt(((small - np.median(border, axis=0)) ** 2).sum(axis=2)) > 30.0
    if not 0.002 < mask.mean() < 0.9:
        return None
    return outline(mask)


def overlap(first: np.ndarray, second: np.ndarray) -> float:
    return float((first & second).sum() / max(1, (first | second).sum()))


def grid_tiles(sheet: bytes, count: int, size: int, columns: int) -> list[bytes]:
    """The first `count` tiles of a gap-free render grid, row by row."""
    image = Image.open(io.BytesIO(sheet)).convert("RGB")
    tiles = []
    for index in range(count):
        column, row = index % columns, index // columns
        buffer = io.BytesIO()
        image.crop((column * size, row * size, (column + 1) * size, (row + 1) * size)).save(buffer, "PNG")
        tiles.append(buffer.getvalue())
    return tiles


_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")


# A whole-object non-uniform scale in the model's module: stretches_whole_object and stretches_by_edits (stretch.py).
_WS_ARG = r"([^,()]+(?:\([^()]*\))?[^,()]*)"


def _stretched(raw: str) -> bool:
    """A non-uniform scale on the whole object, or the same stretch applied through every part's geometry."""
    return stretches_whole_object(raw) or stretches_by_edits(raw)


def _nonuniform_scales(raw: str) -> int:
    """Calls that scale an object or a geometry by different values along different axes (scale.set, .scale(...), scale.x/y/z)."""
    n = 0
    for m in re.finditer(r"\.scale(?:\.set)?\(\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*,\s*" + _WS_ARG + r"\s*\)", raw or ""):
        n += len({x.strip() for x in m.group(1, 2, 3)}) > 1
    n += len(re.findall(r"\.scale\.[xyz]\s*\*?=", raw or ""))
    return n


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    """Single-view renders laid out as the renderer lays out a multi-view request (render-service-js render-pool.js):
    ceil(sqrt(n)) columns, row by row, views at (col * (size + gap), row * (size + gap)) on a black canvas."""
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


class PatientRenderer:
    def __init__(self, renderer: Renderer) -> None:
        self._renderer = renderer
        self.gateway_codes: tuple[int, ...] = (500, 502, 504)
        self.cap = 0
        self.room = 0
        self.rendered: set[str] = set()
        self.refused = 0

    def render(self, source: str, options: RenderOptions, room: int = 0) -> bytes:
        return self._counted(source, options, room)

    def over(self, room: int) -> bool:
        return self.cap > 0 and len(self.rendered) >= self.cap - room

    @contextmanager
    def reserving(self, room: int) -> Iterator[None]:
        saved = self.room
        self.room = max(saved, room)
        try:
            yield
        finally:
            self.room = saved

    def _counted(self, source: str, options: RenderOptions, room: int) -> bytes:
        key = hashlib.sha256(json.dumps([options.query(), source], sort_keys=True).encode()).hexdigest()
        if key not in self.rendered and self.over(max(room, self.room)):
            self.refused += 1
            raise _render_capped()
        image = self._tiled(source, options)
        self.rendered.add(key)
        return image

    def _tiled(self, source: str, options: RenderOptions) -> bytes:
        try:
            return self._patient(source, options)
        except RenderRejected as rejection:
            if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                raise
        # A heavy module can miss the deadline of a multi-view preview and still render each view in time: the same views,
        # one request each (a single view that also misses its deadline is the rejection), laid out as the renderer does.
        tiles = [self._patient(source, replace(options, thetas=(theta,), phis=(phi,)))
                 for theta, phi in zip(options.thetas, options.phis, strict=True)]
        return grid_of(tiles, options)

    def _patient(self, source: str, options: RenderOptions) -> bytes:
        waits = iter(RENDER_WAITS)
        timeouts = 0
        throttled = 0
        busy = 2
        while True:
            try:
                return self._renderer.render(source, options)
            except RenderRejected as rejection:
                timeouts += 1
                if "TIMEOUT_EXCEEDED" not in rejection.detail_json or timeouts > RENDER_TIMEOUT_RETRIES:
                    raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                if getattr(response, "status_code", None) in self.gateway_codes:
                    timeouts += 1
                    if timeouts > RENDER_TIMEOUT_RETRIES:
                        raise _render_timeout() from error
                if getattr(response, "status_code", None) == 503:
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if getattr(response, "status_code", None) == 429:  # rate limited: the same render later, never a rejection
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except (RuntimeError, subprocess.CalledProcessError) as error:
                # A broken module fails its own preview. A slow one is left to finish; time is not a reason to drop the draft.
                message = " ".join(str(error).split())[:500] or "pose render failed"
                raise RenderRejected(json.dumps({"error": message})) from error
            except Exception as error:  # a gateway that gave up on a slow preview render (HTTP 500, 502 or 504 from the Pod)
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status == 429:  # rate limited: the same render later, never a rejection
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in self.gateway_codes:
                    raise
                timeouts += 1
                if timeouts > RENDER_TIMEOUT_RETRIES:
                    raise _render_timeout() from error
                time.sleep(next(waits, 60))


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


OVERLOAD_WAITS = (5, 15, 30, 60)
OVERLOADED = ("Unusable provider response", "currently overloaded", "server_is_overloaded", "HTTP 429")
CREDENTIAL_SIGNS = ("credential", "subscription")
STREAM_GAVE_UP = ("streaming error", "inference was not retried")


class CallFailed(Exception):
    pass


@dataclass
class Candidate:
    name: str
    source: str
    front: bytes
    sides: bytes
    raw: str = ""
    views: list[bytes] = field(default_factory=list)
    parent: Candidate | None = None
    fixes: list[str] = field(default_factory=list)
    notes: str = ""
    shots: list[bytes] = field(default_factory=list)
    gate_match: float | None = None  # pixel photo-match of the four judge views
    texture: tuple[float, float] = ()  # luminance spread and edge density of the front views
    restore: tuple[str, str, bytes] | None = None  # line, caption, sheet: fine detail this keep erased


@dataclass
class Judgement:
    score: float
    fixes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Draft:
    start: str
    model: str
    effort: str


@dataclass(frozen=True)
class Step:
    rewrites: tuple[tuple[str, str], ...] = ()
    focus: tuple[str, ...] = ()
    fallback: tuple[str, str] | None = None
    patch: bool = False
    info: tuple[str, ...] = ()
    nudge: str = ""  # appended to the rewrite request (metal / colour steps)
    gate: tuple[str, str] = (SOL6, "medium")  # model and effort of the two keep-or-reject asks


@dataclass(frozen=True)
class StagePlan:
    drafts: tuple[Draft, ...]
    steps: tuple[Step, ...]
    draft_keep: int = 0
    fill: float = 0.99
    keep_dark: bool = False
    merge_call: tuple[str, str] = (SOL, "medium")
    text_read: tuple[str, str] = (SOL6, "medium")
    text_check: tuple[str, str] = (SOL6, "low")
    checklist_call: tuple[str, str] = (SOL6, "high")
    critique_call: tuple[str, str] = (SOL, "low")
    notes_call: tuple[str, str] = (SOL6, "medium")
    repair_call: tuple[str, str] = (SOL, "low")
    merge_others: int = 2
    merge_rounds: int = 1
    render_cap: int = 0
    merge_stack: bool = False  # the draft merge in two draws and a merge of the two (merged_stack)
    issue_rounds: int = 3
    # (read model, read effort, fix model, fix effort). The same issue again uses the next rung.
    issue_ladder: tuple[tuple[str, str, str, str], ...] = (
        (SOL6, "low", SOL, "medium"),
        (SOL, "high", SOL, "high"),
        (SOL, "high", SOL, "high"),
    )


@dataclass
class Call:
    request_id: int
    model: str
    instructions: str
    content: list[dict[str, Any]]
    effort: str
    max_output_tokens: int
    text: dict[str, Any] | None = None
    estimate: float = 0.0


def extract_source(text: str) -> str | None:
    text = text.strip()
    blocks = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", text) if _EXPORT.search(b)]
    if blocks:
        text = blocks[-1].strip()
    return text if _EXPORT.search(text) else None


_EXP_OPERAND = r"(?:\d+(?:\.\d+)?|[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*|\[[^\[\]\n]*\])*(?:\([^()\n]*\))?|\([^()\n]*\))"
_UNARY_POW = re.compile(r"-\s*(" + _EXP_OPERAND + r")\s*\*\*\s*(-?\s*" + _EXP_OPERAND + r")")
_PREFIX_WORDS = ("return", "typeof", "case", "yield", "void", "in", "of", "else", "do")


def exponent_safe(source: str) -> str:
    """-x ** 2 is a syntax error in JavaScript (the models write it as in Python): wrap it as -(x ** 2). Only a minus that is unary
    (after an operator, an opening bracket, a comma, a keyword or the line start) is touched, so valid code never changes."""
    out, last = [], 0
    for m in _UNARY_POW.finditer(source):
        before = source[:m.start()].rstrip()
        prev = before[-1:] if before else ""
        word = re.search(r"[A-Za-z_$][\w$]*$", before)
        if prev and (prev.isalnum() or prev in "_$)]}\"'`") and not (word and word.group(0) in _PREFIX_WORDS):
            continue
        out += [source[last:m.start()], f"-({m.group(1)} ** {m.group(2)})"]
        last = m.end()
    return "".join(out) + source[last:] if out else source

def pow_safe(source: str) -> str:
    """exponent_safe, then the token-level fix for the `-x ** y` forms the regex misses; the source as before on any error."""
    source = exponent_safe(source)
    try:
        return fix_unary_pow(source)
    except Exception:  # noqa: BLE001  the fix only inserts parentheses; never let it cost a module
        return source


def normalize(source: str, wrapper: str = WRAPPER) -> str:
    source = pow_safe(source)
    match = _EXPORT.search(source)
    if match is None:
        return source
    inner = source[: match.start()] + "function __asset404(" + source[match.end():]
    return inner + "\n" + wrapper



def debiased_pick(base: str, first: str, rreply: Any, rmap: dict[str, str], notes: dict[str, dict]) -> str:
    """Debiased critique: combine the original critique's pick (base, in original labels; 'first' = the label shown first there) with the
    reversed-order critique's pick (rreply; its labels map to original labels through rmap). Agreement keeps the pick. A
    split is broken by content: the candidate with more strengths over both critiques; then the one that was not shown
    first in the critique that picked it; then the original pick. Any failure of the reversed reply keeps the original."""
    try:
        rcrit = json.loads(rreply.output_text) if rreply is not None else None
        rbase = rmap.get(rcrit["base"]) if isinstance(rcrit, dict) else None
        rnotes = {rmap[e["label"]]: e for e in rcrit["candidates"] if e.get("label") in rmap}
    except (ValueError, TypeError, KeyError, AttributeError):
        return base
    if rbase is None or rbase == base:
        return base
    count = lambda label: len(notes.get(label, {}).get("strengths", [])) + len(rnotes.get(label, {}).get("strengths", []))
    if count(rbase) != count(base):
        return rbase if count(rbase) > count(base) else base
    rfirst = next((orig for shown, orig in rmap.items() if shown == "A"), None)
    base_was_first, rbase_was_first = base == first, rbase == rfirst
    if base_was_first and not rbase_was_first:
        return rbase
    return base

class Pipeline:
    def __init__(self, image: bytes, seed: int, calls: ModelCalls, renderer: Renderer) -> None:
        self.image = image
        self.seed = seed
        self.history: list[tuple[int, str, bool]] = []
        self.changes: list[tuple[int, str, bool]] = []
        self.calls = calls
        self.renderer = PatientRenderer(renderer)
        self.budget = Budget()
        self.target = {"type": "input_image", "image_url": png_data_url(image), "detail": "high"}
        try:
            self._gate_photo = photo_match.photo_appearance(image)  # the photo's appearance, for the gate only (no calls)
        except Exception:
            self._gate_photo = None
        self.digest = hashlib.sha256(image).hexdigest()
        self.best_so_far: str | None = None
        self.wrapper = WRAPPER
        self.closeup: list[dict[str, Any]] = []
        self.instructions = prompts.GENERATE_CHAIN
        try:
            if photo.slanted_long_object(image):  # a long thin object slanting across the photo keeps that slant (no calls)
                self.instructions += prompts.SLANT_FACT
        except Exception:  # noqa: BLE001  the photo check only picks the system text; never let it cost a module
            pass
        self.astra_cap = ASTRA_MAX_OUTPUT
        self.patch_ratios: list[float] = []
        self.end_reserve = 0.0
        self.gate_notes = ""
        self.soft = False
        self.checklist = ""
        self.zooms: list[dict[str, Any]] | None = None
        self.stood_early = False
        self._photo_outline: np.ndarray | None = None
        self._outline_ready = False
        self._view_scores: dict[str, list[tuple[str, float, bool]] | None] = {}
        self.plan = StagePlan(drafts=(), steps=())
        self.salt = 0

    def wrap(self, raw: str, wrapper: str | None = None) -> str:
        return FACTORY_JS + "\n" + normalize(raw, self.wrapper if wrapper is None else wrapper)

    def merge_call(self, request_id: int, parent: Candidate, child: Candidate) -> Call:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        return self.module_call(request_id, SOL, "high", [
            {"type": "input_text", "text": "CURRENT version: close-ups from the judge's four front cameras (30 degrees left, 30 degrees right, from slightly below, from above), then its grid:"},
            *[image(v) for v in parent.views], image(parent.sides),
            {"type": "input_text", "text": "NEW version (its latest rewrite): the same views:"},
            *[image(v) for v in child.views], image(child.sides),
            {"type": "input_text", "text": prompts.MERGE_ROUND.format(current=parent.raw, new=child.raw)}])

    def checked(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        if not winner.raw or not winner.views:
            return winner
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in winner.views]
        call = Call(CHECK_ID, SOL, prompts.CHECK_SYSTEM, [self.target, *views, {"type": "input_text", "text": prompts.CHECK_USER}],
                    SELECT_EFFORT, SELECT_MAX_OUTPUT, text=prompts.check_schema())
        reply = self.run_stage(pool, [call])[0]
        try:
            found = json.loads(reply.output_text) if reply is not None else {}
            faults, severity = [str(f) for f in found.get("faults", [])][:6], int(found.get("severity", 0))
        except (ValueError, TypeError, AttributeError):
            return winner
        if not faults or severity < CHECK_SEVERITY:
            return winner
        note = prompts.CHECK_NOTE.format(faults="\n".join(f"- {fault}" for fault in faults))
        child = self.modules(pool, [self.rewrite_call(CHECK_ID + 10, SOL, "high", winner, "", note)], ["checked"])[0]
        if child is None:
            return winner
        return self.select(pool, [child, winner], {winner.name}, 1, CHECK_ID + 20)[0]

    def read_issue(self, pool: ThreadPoolExecutor, winner: Candidate, request_id: int, model: str, effort: str) -> dict | None:
        """The one most damaging issue. None when the budget is spent. An empty dict when the reply cannot be read."""
        if len(winner.views) < 4:
            return None
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in winner.views[:4]]
        call = Call(request_id, model, prompts.ISSUE_SYSTEM,
                    [self.target, *views, {"type": "input_text", "text": prompts.ISSUE_USER}],
                    effort, SELECT_MAX_OUTPUT, text=prompts.issue_schema())
        if not self.fits(call):
            return None
        reply = self.run_stage(pool, [call])[0]
        try:
            found = json.loads(reply.output_text) if reply is not None else None
            part, fault, change = (str(found["part"]).strip()[:80], str(found["fault"]).strip()[:40],
                                   str(found["change"]).strip()[:400])
            severity = int(found["severity"])
        except (ValueError, TypeError, KeyError, AttributeError):
            return {}
        return {"part": part, "fault": fault, "change": change, "severity": severity, "key": _issue_key(part, fault, change)}

    def issue_rounds(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        """Up to three ending rounds. Each names the one worst issue and edits the module to fix it.

        The same issue again steps up the ladder: a higher fix effort, then a stronger read. A fix that shrinks the
        object, loses fine detail, or stretches the whole object is dropped, and the next round tries again.
        """
        ladder = self.plan.issue_ladder
        if not winner.raw or not ladder or self.plan.issue_rounds <= 0:
            return winner
        previous, rung = "", 0
        for attempt in range(self.plan.issue_rounds):
            if self.renderer.over(OPTIONAL_ROOM):
                break
            read_model, read_effort, _, _ = ladder[min(rung, len(ladder) - 1)]
            found = self.read_issue(pool, winner, ISSUE_ID + attempt, read_model, read_effort)
            if found is None:
                break
            if not found:
                continue  # the read did not parse: this round is spent, the module stays
            if found["severity"] < CHECK_SEVERITY or not found["change"]:
                break
            rung = min(rung + 1, len(ladder) - 1) if found["key"] and found["key"] == previous else 0
            previous = found["key"]
            _, _, fix_model, fix_effort = ladder[rung]
            note = prompts.ISSUE_FIX.format(part=found["part"], fault=found["fault"], change=found["change"])
            if rung:
                note += prompts.ISSUE_AGAIN
            call = self.rewrite_call(ISSUE_ID + 10 + attempt, fix_model, fix_effort, winner, "", note, True)
            if not self.fits(call):
                break
            print(f"issue {attempt + 1}: {found['part']} — {found['fault']} ({found['severity']}), "
                  f"fix {fix_model} {fix_effort}", flush=True)
            saved = self.best_so_far
            child = self.modules(pool, [call], [f"is{attempt}"], {0: winner.raw})[0]
            if not self._issue_ok(winner, child):
                self.best_so_far = saved
                print(f"issue {attempt + 1} fix dropped", flush=True)
                continue
            child.parent = winner
            winner = child
            self.best_so_far = child.source
        return winner

    def _issue_ok(self, parent: Candidate, child: Candidate | None) -> bool:
        """A fix stays when it renders, keeps the object's size and detail, and does not stretch the whole object."""
        if child is None or not child.raw or len(child.shots) < 2:
            return False
        if _stretched(child.raw) and not _stretched(parent.raw):
            return False
        if parent.texture and child.texture and lost_detail(parent.texture, child.texture):
            return False
        return not self.shrunk(parent, child)

    def merged_pick(self, pool: ThreadPoolExecutor, drafts: list[Candidate], picked: Candidate, offset: int = 0) -> Candidate:
        if len(drafts) < 2:
            return picked
        labels = [chr(65 + i) for i in range(len(drafts))]
        by = dict(zip(labels, drafts, strict=True))
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for label, draft in by.items():
            content += [{"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"}, image(draft.front),
                        {"type": "input_text", "text": f"CANDIDATE {label} GRID:"}, image(draft.sides)]
        content.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        critique_model, critique_effort = self.plan.critique_call
        reply = self.run_stage(pool, [
            Call(CRITIQUE_ID + offset, critique_model, prompts.CRITIQUE_SYSTEM, content, critique_effort, 16384, text=prompts.critique_schema(labels))])[0]
        try:
            critique = json.loads(reply.output_text) if reply is not None else None
            notes = {entry["label"]: entry for entry in critique["candidates"] if entry.get("label") in by}
            base = critique["base"] if critique.get("base") in by else labels[drafts.index(picked)]
        except (ValueError, TypeError, KeyError, AttributeError):
            return self.drafts_kept(pool, drafts, self.plan)[0] if self.plan.draft_keep == 1 else picked
        if not offset:
            try:
                self.soft = len(SOFT_WORDS.findall(reply.output_text.lower())) >= SOFT_MIN
            except Exception:  # noqa: BLE001  the count reads the reply only; on any failure the history stays on
                self.soft = False
        others = sorted((label for label in labels if label != base),
                        key=lambda label: -len(notes.get(label, {}).get("strengths", [])))[:self.plan.merge_others]

        def block(label: str, role: str) -> str:
            note = notes.get(label, {})
            return (f"{role} MODULE (candidate {label})\nStrengths: " + "; ".join(note.get("strengths", [])) + "\nWeaknesses: "
                    + "; ".join(note.get("weaknesses", [])) + f"\n```javascript\n{by[label].raw}\n```")

        text = prompts.MERGE_PICK + "\n\n" + block(base, "BASE") + "".join("\n\n" + block(label, "OTHER") for label in others)
        model, effort = self.plan.merge_call
        cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        views: list[dict[str, Any]] = []
        for label, role in ((base, "BASE"), *((label, "OTHER") for label in others)):
            views += [{"type": "input_text", "text": f"{role} MODULE (candidate {label}) FRONT VIEWS:"}, image(by[label].front),
                      {"type": "input_text", "text": f"{role} MODULE (candidate {label}) GRID:"}, image(by[label].sides)]
        call = Call(CRITIQUE_ID + 10 + offset, model, self.instructions,
                    [{"type": "input_text", "text": text}, self.target, *self.closeup, *views], effort, cap)
        if self.plan.merge_stack and not offset:
            return self.merged_stack(pool, call, by[base])
        merged = self.modules(pool, [call], ["dm" if not offset else f"dm{offset // 20 + 1}"])[0]
        return merged if merged is not None else by[base]

    def merged_stack(self, pool: ThreadPoolExecutor, call: Call, picked: Candidate) -> Candidate:
        """Stack2: the draft merge in two independent draws; a Sol-high critique of the two merges and one merge of them,
        shown their code, notes and renders. Falls back to one draw, then to the pick."""
        twin = Call(CRITIQUE_ID + 15, call.model, call.instructions, list(call.content), call.effort, call.max_output_tokens)
        a, b = self.modules(pool, [call, twin], ["dm", "dmb"])
        if a is None or b is None:
            return a or b or picked
        pair = {"A": a, "B": b}
        image = lambda shot: {"type": "input_image", "image_url": data_url(shot), "detail": "high"}
        content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for label, d in pair.items():
            content += [{"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"}, image(d.front),
                        {"type": "input_text", "text": f"CANDIDATE {label} GRID:"}, image(d.sides)]
        content.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        # Debiased critique: the same critique with the two merges shown in reversed order (B first, relabelled A), request id CRITIQUE_ID + 45
        rmap = {"A": "B", "B": "A"}
        rcontent: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
        for rl in ("A", "B"):
            d = pair[rmap[rl]]
            rcontent += [{"type": "input_text", "text": f"CANDIDATE {rl} FRONT VIEWS:"}, image(d.front),
                         {"type": "input_text", "text": f"CANDIDATE {rl} GRID:"}, image(d.sides)]
        rcontent.append({"type": "input_text", "text": prompts.CRITIQUE_USER})
        reply, rreply = self.run_stage(pool, [
            Call(CRITIQUE_ID + 40, SOL, prompts.CRITIQUE_SYSTEM, content, "high", 16384, text=prompts.critique_schema(list(pair))),
            Call(CRITIQUE_ID + 45, SOL, prompts.CRITIQUE_SYSTEM, rcontent, "high", 16384, text=prompts.critique_schema(["A", "B"]))])
        try:
            critique = json.loads(reply.output_text) if reply is not None else None
            notes = {entry["label"]: entry for entry in critique["candidates"] if entry.get("label") in pair}
            base = critique["base"] if critique.get("base") in pair else "A"
        except (ValueError, TypeError, KeyError, AttributeError):
            return a
        base = debiased_pick(base, "A", rreply, rmap, notes)
        other = "B" if base == "A" else "A"

        def block(label: str, role: str) -> str:
            note = notes.get(label, {})
            return (f"{role} MODULE (candidate {label})\nStrengths: " + "; ".join(note.get("strengths", [])) + "\nWeaknesses: "
                    + "; ".join(note.get("weaknesses", [])) + f"\n```javascript\n{pair[label].raw}\n```")

        shown: list[dict[str, Any]] = []
        for label, role in ((base, "BASE"), (other, "OTHER")):
            shown += [{"type": "input_text", "text": f"{role} MODULE (candidate {label}) FRONT VIEWS:"}, image(pair[label].front),
                      {"type": "input_text", "text": f"{role} MODULE (candidate {label}) GRID:"}, image(pair[label].sides)]
        text = prompts.MERGE_PICK + "\n\n" + block(base, "BASE") + "\n\n" + block(other, "OTHER")
        final = Call(CRITIQUE_ID + 50, call.model, self.instructions,
                     [{"type": "input_text", "text": text}, self.target, *self.closeup, *shown], call.effort, call.max_output_tokens)
        merged = self.modules(pool, [final], ["dms"])[0]
        return merged if merged is not None else pair[base]

    def fit_rest(self, base: list[Step], index: int, module: Candidate) -> list[Step]:
        rest = list(base[index:])
        chars = len(module.raw) * (1 + (MODULE_GROWTH - 1) * len(rest) / 9)
        size = chars / MODULE_CHARS_PER_TOKEN
        ratio = min(1.0, max(PATCH_FLOOR, sum(self.patch_ratios) / len(self.patch_ratios))) if self.patch_ratios else PATCH_PRIOR
        usable = CREDIT_LIMIT * (1 - SAFETY) - self.end_reserve
        text = int(len(self.instructions) + chars + len(prompts.REWRITE_PATCH) + 400)
        judge = worst_case(SOL, 4000, 9, SELECT_MAX_OUTPUT)

        def rewrite_cost(step: Step) -> float:
            model, effort = step.rewrites[0]
            reasoning, other = ROUND_COST.get((model, effort), ROUND_COST[(SOL, "xhigh")])
            weights = PRICING["models"][model]
            one = (weights["input_credits_per_token"] * (other + size)
                   + weights["output_credits_per_token"] * (reasoning + size * (ratio if step.patch else 1.0)))
            return one * len(step.rewrites)


        def fits() -> bool:
            spent = self.budget.credits
            for step in rest:
                if not step.rewrites:
                    continue
                model, effort = step.rewrites[0]
                cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
                if spent + worst_case(model, text, 7, cap) > usable:
                    return False
                spent += rewrite_cost(step)
                gate_calls = 2 * max(1, len(step.rewrites))
                if spent + gate_calls * judge > usable:
                    return False
                spent += gate_calls * SELECT_CALL_CREDITS
            return True

        # A second candidate is the first thing to drop when the rest of the plan does not fit.
        for i in range(len(rest) - 1, -1, -1):
            if fits():
                break
            if len(rest[i].rewrites) > 1:
                rest[i] = replace(rest[i], rewrites=rest[i].rewrites[:1])
        xhigh = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0] == (SOL, "xhigh")]
        astra = [i for i in range(len(rest) - 1, -1, -1) if rest[i].rewrites and rest[i].rewrites[0][0] == ASTRA]
        lowered = len(xhigh) // 2
        moves = ([("high", i) for i in xhigh[:lowered]]
                 + [("xhigh", i) for i in astra] + [("high", i) for i in xhigh[lowered:]])
        for kind, i in moves:
            if fits():
                break
            rest[i] = replace(rest[i], rewrites=((SOL, kind),))
        return rest

    def draft_notes_each(self, pool: ThreadPoolExecutor, by: dict[str, Candidate], chosen: list[str], offset: int) -> dict[str, dict]:
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        notes_model, notes_effort = self.plan.notes_call
        calls = [Call(CRITIQUE_ID + offset + 1 + k, notes_model, prompts.DRAFT_NOTES_SYSTEM,
                      [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup,
                       {"type": "input_text", "text": "CANDIDATE FRONT VIEWS:"}, image(by[label].front),
                       {"type": "input_text", "text": "CANDIDATE GRID:"}, image(by[label].sides),
                       {"type": "input_text", "text": prompts.DRAFT_NOTES_USER}],
                      notes_effort, SELECT_MAX_OUTPUT, text=prompts.DRAFT_NOTES_SCHEMA)
                 for k, label in enumerate(chosen)]
        found = {}
        for label, reply in zip(chosen, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                found[label] = {"label": label, "strengths": [str(x) for x in answer["strengths"]][:6],
                                "weaknesses": [str(x) for x in answer["weaknesses"]][:6]}
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
        return found

    def judge_pick(self, pool: ThreadPoolExecutor, parent: Candidate, child: Candidate, request_id: int, index: int = 0,
                   model: str = SOL6, effort: str = "medium") -> tuple[bool, float]:
        """Keep the child only when both gate asks answer and the child is not clearly worse.

        A free pixel photo-match can save a close call. A child that lost contrast, edge detail, or a large share of
        the object's area is dropped without asking the judge. The score is the mean penalty gap plus the match lift,
        so two children of one step can be ranked.
        """
        if len(parent.shots) < 4 or len(child.shots) < 4:
            return False, -999.0
        if parent.texture and child.texture and lost_detail(parent.texture, child.texture):
            self.gate_notes = (self.gate_notes.replace(prompts.GATE_VETO_NOTE, "") + prompts.GATE_VETO_NOTE)
            return False, -999.0
        if self.shrunk(parent, child):
            self.gate_notes = (self.gate_notes.replace(prompts.SHRINK_NOTE, "") + prompts.SHRINK_NOTE)
            return False, -999.0
        image = lambda b: {"type": "input_image", "image_url": data_url(b), "detail": "high"}
        asks = ((parent.shots[0], child.shots[0], "slightly left of the front", True),
                (child.shots[3], parent.shots[3], "the front, from slightly above", False))  # the judge's above view, not right
        calls = [Call(request_id + offset, model, prompts.JUDGE_SYSTEM, [
            {"type": "input_text", "text": "Reference image (target object):"}, self.target,
            {"type": "input_text", "text": "3D model 1:"}, image(first),
            {"type": "input_text", "text": "3D model 2:"}, image(second),
            {"type": "input_text", "text": prompts.JUDGE_USER.format(angle_desc=angle)}], effort, GATE_MAX_OUTPUT,
            text=prompts.judge_schema()) for offset, (first, second, angle, _) in enumerate(asks)]
        gaps = []
        notes = []
        for (_, _, angle, parent_first), reply in zip(asks, self.run_stage(pool, calls), strict=True):
            try:
                answer = json.loads(reply.output_text) if reply is not None else None
                one, two = float(answer["penalty_1"]), float(answer["penalty_2"])
            except (ValueError, TypeError, KeyError, AttributeError):
                continue
            gaps.append(one - two if parent_first else two - one)
            raw_issues = answer.get("issues", "")
            if isinstance(raw_issues, list):
                raw_issues = "\n".join(str(item).strip() for item in raw_issues if str(item).strip())
            notes.append((f"from {angle}", parent_first, str(raw_issues)))
        # One answered ask never keeps a child: both views have to return a verdict.
        if len(gaps) < len(asks):
            self.gate_notes = gate_notes(notes, False)
            return False, -999.0
        mean = sum(gaps) / len(gaps)
        if self._gate_photo is None:
            score = mean
            kept = score >= -JUDGE_DRAW
        else:
            score = mean + GATE_MATCH_W * (self._gate_match(child) - self._gate_match(parent))
            kept = score >= -GATE_T
        self.gate_notes = gate_notes(notes, kept)
        return kept, score

    @staticmethod
    def shrunk(parent: Candidate, child: Candidate) -> bool:
        """True when the child fills far less of both front shots than its parent: parts were lost."""
        if len(parent.shots) < 2 or len(child.shots) < 2:
            return False
        try:
            ratios = []
            for before, after in zip(parent.shots[:2], child.shots[:2], strict=True):
                one = object_share(before)
                if one <= 0.0:
                    return False
                ratios.append(object_share(after) / one)
        except (OSError, ValueError):
            return False
        return max(ratios) < 0.6

    def _gate_match(self, candidate: Candidate) -> float:
        """Mean pixel photo-match of the candidate's four judge views (0 when unavailable)."""
        if self._gate_photo is None or len(candidate.shots) < 4:
            return 0.0
        if candidate.gate_match is None:
            tiles = [Image.open(io.BytesIO(b)).convert("RGB") for b in candidate.shots[:4]]
            w, h = tiles[0].size
            sheet = Image.new("RGB", (2 * w, 2 * h), "white")
            for k, t in enumerate(tiles):
                sheet.paste(t, ((k % 2) * w, (k // 2) * h))
            buffer = io.BytesIO()
            sheet.save(buffer, "PNG")
            candidate.gate_match = photo_match.grid_score(buffer.getvalue(), self._gate_photo)
        return candidate.gate_match

    def fits(self, call: Call) -> bool:
        text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
        images = sum(1 for c in call.content if c["type"] == "input_image")
        return self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)])

    def run_stage(self, pool: ThreadPoolExecutor, calls: list[Call]) -> list[Response | None]:
        admitted: list[Call | None] = []
        for call in calls:
            text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
            images = sum(1 for c in call.content if c["type"] == "input_image")
            call.estimate = worst_case(call.model, text_chars, images, call.max_output_tokens)
            admitted.append(call if self.budget.reserve(call.estimate) else None)
        futures = [pool.submit(self._dispatch, call) if call is not None else None for call in admitted]
        return [future.result() if future is not None else None for future in futures]

    def _dispatch(self, call: Call) -> Response | None:
        usage = None
        params: dict[str, Any] = {
            "model": call.model,
            "store": False,
            "service_tier": "default",
            "reasoning": {"effort": call.effort},
            "max_output_tokens": call.max_output_tokens,
            "instructions": call.instructions,
            "input": cast(ResponseInputParam, [{"role": "user", "content": call.content}]),
        }
        if call.text is not None:
            params["text"] = call.text
        try:
            result = self._create(call.request_id, params)
            usage = result.usage
            if usage is None:
                raise CallFailed(f"call {call.request_id}: reply without usage")
            return result if result.status == "completed" else None
        except APIConnectionError as error:
            raise
        except WitnessError as error:
            # Local Codex already retried the stream. A dead gate or rewrite is a missed call: the gate keeps the
            # parent, and a missed rewrite leaves the current module. A witness failure with another message still stops the run.
            if not any(sign in str(error).lower() for sign in STREAM_GAVE_UP):
                raise
            print(f"call {call.request_id} dropped: provider stream failed", flush=True)
            return None
        except APIError as error:
            raise CallFailed(f"call {call.request_id}: {error}") from error
        except ValueError as error:
            if not any(sign in str(error).lower() for sign in CREDENTIAL_SIGNS):
                raise
            raise CallFailed(f"call {call.request_id}: {error}") from error
        finally:
            self.budget.settle(call.estimate, call.model, usage)

    def _create(self, request_id: int, params: dict[str, Any]) -> Response:
        waits = iter(OVERLOAD_WAITS)
        for attempt in range(JOIN_ATTEMPTS + len(OVERLOAD_WAITS)):
            try:
                return self.calls.create(request_id=request_id + self.salt, **params)
            except APITimeoutError:
                if attempt == JOIN_ATTEMPTS - 1:
                    raise
            except APIError as error:
                wait = next(waits, None)
                if wait is None or not any(sign in str(error) for sign in OVERLOADED):
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def module_call(self, request_id: int, model: str, effort: str, extra: list[dict[str, Any]],
                    start: str = "plain") -> Call:
        target = {
            "inventory": prompts.TARGET_INVENTORY,
            "proportions": prompts.TARGET_PROPORTIONS,
            "silhouette": prompts.TARGET_SILHOUETTE,
            "layout": prompts.TARGET_LAYOUT,
        }.get(start, prompts.TARGET)
        content = [{"type": "input_text", "text": target}, self.target, *self.closeup, *extra]
        cap = self.astra_cap if model == ASTRA else EFFORT_MAX_OUTPUT.get(effort, GENERATE_MAX_OUTPUT)
        return Call(request_id, model, self.instructions, content, effort, cap)

    def rewrite_call(self, request_id: int, model: str, effort: str, parent: Candidate, focus: str = "", extra: str = "",
                     patch_edit: bool = False, restore: tuple[str, str, bytes] | None = None,
                     zooms: list[dict[str, Any]] | None = None) -> Call:
        views = [{"type": "input_image", "image_url": data_url(view), "detail": "high"} for view in parent.views]
        sheet = [{"type": "input_text", "text": restore[1]},
                 {"type": "input_image", "image_url": data_url(restore[2]), "detail": "high"}] if restore else []
        call = self.module_call(request_id, model, effort, [
            {"type": "input_text", "text": "Current module, in order: 30 degrees left, 30 degrees right, from slightly below, from above; then the second-stage grid."},
            *views,
            {"type": "input_image", "image_url": data_url(parent.sides), "detail": "high"},
            *(zooms or []),
            {"type": "input_text", "text": prompts.rewrite_template("patch" if patch_edit else "full", self.plan.keep_dark).format(
                source=parent.raw, focus=prompts.REWRITE_FOCUS[focus] + extra)},
            *sheet,
        ])
        if patch_edit:
            call.instructions = prompts.patch_instructions(self.instructions)
        return call

    def render_module(self, name: str, source: str, raw: str = "") -> Candidate | tuple[str, str]:
        try:
            front = self.renderer.render(source, FRONT_JUDGE)
            views = zoomed_views(front)
            grid = to_jpeg(self.renderer.render(source, GRID_VIEW))
        except RenderRejected as rejection:
            print(f"render rejected {name}: {rejection}", flush=True)
            return source, rejection.detail_json
        except Exception as error:
            detail = json.dumps({"error": " ".join(str(error).split())[:500] or "render failed"})
            print(f"render failed {name}: {detail}", flush=True)
            return source, detail
        candidate = Candidate(name, source, view_sheet(views), grid, raw, views)
        candidate.shots = judge_shots(front)  # all four judge views: the gate asks on left and above, the photo-match uses all
        try:
            candidate.texture = texture(front)
        except (OSError, ValueError):
            candidate.texture = ()
        return candidate

    def modules(self, pool: ThreadPoolExecutor, calls: list[Call], names: list[str],
                bases: dict[int, str] | None = None) -> list[Candidate | None]:
        results: list[Candidate | None] = [None] * len(calls)
        rejected: list[tuple[int, str, str]] = []
        for index, reply in enumerate(self.run_stage(pool, calls)):
            if reply is not None and bases is not None and index in bases:
                applied = patch.apply(bases[index], reply.output_text, extract_source)
                raw = applied.code if applied.code is not None and _EXPORT.search(applied.code) else None
                if raw is not None:
                    self.patch_ratios.append(1.0 if applied.full else _visible_tokens(reply) / max(1.0, len(bases[index]) / MODULE_CHARS_PER_TOKEN))
            else:
                raw = extract_source(reply.output_text) if reply is not None else None
            if raw is None:
                continue
            outcome = self.render_module(names[index], self.wrap(raw), raw)
            if isinstance(outcome, Candidate):
                outcome.notes = reply.output_text.split("```")[0].strip()[:2000]
                results[index] = outcome
                self.best_so_far = outcome.source
            else:
                rejected.append((index, raw, outcome[1]))
        if self.renderer.over(CHAIN_ROOM):
            rejected = []
        repairs = [
            self.module_call(calls[index].request_id + REPAIR_OFFSET, SOL, calls[index].effort, [
                {"type": "input_text", "text": prompts.REPAIR.format(errors=errors, source=raw)}])
            for index, raw, errors in rejected
        ]
        for (index, _, _), reply in zip(rejected, self.run_stage(pool, repairs), strict=True):
            raw = extract_source(reply.output_text) if reply is not None else None
            if raw is not None:
                outcome = self.render_module(names[index], self.wrap(raw), raw)
                if isinstance(outcome, Candidate):
                    results[index] = outcome
                    self.best_so_far = outcome.source
        return results

    @staticmethod
    def parse_judgement(labels: dict[str, Candidate], replies: list[Response | None]) -> dict[str, Judgement]:
        scores: dict[str, list[float]] = {}
        fixes: dict[str, list[str]] = {}
        for reply in replies:
            if reply is None:
                continue
            try:
                entries = json.loads(reply.output_text)["candidates"]
            except (ValueError, KeyError, TypeError):
                continue
            seen = set()
            for entry in entries:
                label = entry.get("label")
                if label not in labels or label in seen:
                    continue
                seen.add(label)
                penalties = [entry[k] for k in ("front_left", "front_right", "front_below", "front_above")]
                score = sum(min(10, max(0, int(p))) for p in penalties) / 4
                if int(entry["garbage_sides"]) >= 3:
                    score += GARBAGE_PENALTY
                if "grid" in entry:
                    score += GRID_WEIGHT * min(10, max(0, int(entry["grid"])))
                scores.setdefault(label, []).append(score)
                fixes.setdefault(label, []).extend(str(f) for f in entry.get("fixes", [])[:6])
        return {
            labels[label].name: Judgement(sum(values) / len(values), list(dict.fromkeys(fixes[label]))[:8])
            for label, values in scores.items()
        }

    def scores(self, pool: ThreadPoolExecutor, candidates: list[Candidate], request_id: int,
               instructions: str = prompts.SELECT_CLOSE) -> dict[str, Judgement]:
        ordered = candidates.copy()
        random.Random(f"{self.seed}:{self.digest}:{request_id}").shuffle(ordered)
        labels = {chr(65 + i): candidate for i, candidate in enumerate(ordered)}
        maps = [labels, labels]
        sequences = [list(labels), list(reversed(labels))]
        calls = []
        for offset, (labels, order) in enumerate(zip(maps, sequences, strict=True)):
            content: list[dict[str, Any]] = [{"type": "input_text", "text": "TARGET:"}, self.target, *self.closeup]
            for label in order:
                content += [
                    {"type": "input_text", "text": f"CANDIDATE {label} FRONT VIEWS:"},
                    {"type": "input_image", "image_url": data_url(labels[label].front), "detail": "high"},
                    {"type": "input_text", "text": f"CANDIDATE {label} GRID:"},
                    {"type": "input_image", "image_url": data_url(labels[label].sides), "detail": "high"},
                ]
            calls.append(Call(request_id + offset, SOL, instructions, content, SELECT_EFFORT, SELECT_MAX_OUTPUT,
                              text=prompts.select_close_schema(list(labels))))
        replies = self.run_stage(pool, calls)
        judgements = self.parse_judgement(maps[0], replies)
        for candidate in candidates:
            if candidate.name in judgements:
                candidate.fixes = judgements[candidate.name].fixes
        return judgements

    def select(self, pool: ThreadPoolExecutor, candidates: list[Candidate], parents: set[str], keep: int,
               request_id: int) -> list[Candidate]:
        if len(candidates) <= keep:
            return candidates
        judgements = self.scores(pool, candidates, request_id)
        if not judgements and parents:
            return ([c for c in candidates if c.name in parents] + [c for c in candidates if c.name not in parents])[:keep]

        def rank(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            score = judgement.score if judgement else 99.0
            return (score + (PARENT_MARGIN if candidate.name in parents else 0.0), index)

        return [candidate for _, candidate in sorted(enumerate(candidates), key=rank)[:keep]]


    def read_text(self, pool: ThreadPoolExecutor) -> str:
        """Text read-out: one Sol call that transcribes the photo's visible text; the block appended to the module-writing
        system text, or "" when there is none or the reply cannot be read."""
        content = [{"type": "input_text", "text": prompts.TR_USER}, self.target, *self.closeup]
        read_model, read_effort = self.plan.text_read
        call = Call(TEXT_READ_ID, read_model, prompts.TR_SYSTEM, content, read_effort, 16384, text=prompts.tr_schema())
        try:
            reply = self.run_stage(pool, [call])[0]
            items = json.loads(reply.output_text)["texts"] if reply is not None else []
        except (ValueError, TypeError, KeyError, AttributeError):
            return ""
        agreed = None  # no second read (nothing legible, or the read failed): the first read is kept as is
        if any(readable(item.get("text", "")) for item in items[:12]):
            check_model, check_effort = self.plan.text_check
            check = Call(TEXT_CHECK_ID, check_model, prompts.TR_SYSTEM, content, check_effort, 16384, text=prompts.tr_schema())
            try:
                second = self.run_stage(pool, [check])[0]
                agreed = {text_key(c.get("text", "")) for c in json.loads(second.output_text)["texts"]} if second is not None else None
            except (ValueError, TypeError, KeyError, AttributeError):
                agreed = None
        lines = []
        for item in items[:12]:
            text = str(item.get("text", "")).strip()
            if agreed is not None and text_key(text) not in agreed:
                continue  # the two reads differ: leave this text to the module writer's own reading of the photo
            if readable(text):
                lines.append(f'- "{text}" on {item.get("where", "")}; colour: {item.get("colour", "")}; style: '
                             f'{item.get("style", "")}; size: {item.get("size", "")}')
        if not lines:
            return ""
        return ("\n\nVISIBLE TEXT IN THE PHOTO (read once from the photo, letter by letter): reproduce every item below exactly as "
                "written here, letter by letter (keep unusual spellings), in the same place, colour, style and size, and keep all "
                "of it in every version of the module; never drop text that another version had.\n" + "\n".join(lines))

    def run_stages(self, plan: StagePlan) -> str:
        self.plan = plan
        self.renderer.cap = plan.render_cap
        self.wrapper = chain_wrapper(plan.fill)
        self.end_reserve = 2 * worst_case(SOL, 4000, 11, SELECT_MAX_OUTPUT)
        closeup = object_closeup(self.image)
        if closeup is not None:
            self.closeup = [{"type": "input_image", "image_url": data_url(closeup), "detail": "high"}]
        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="miner404") as pool:
            block = self.read_text(pool)  # every module-writing call gets the photo's text, letter by letter
            if block:
                self.instructions = self.instructions + block
            self.checklist = self.read_checklist(pool)
            if self.checklist:
                self.instructions = self.instructions + prompts.CHECKLIST_BLOCK.format(checklist=self.checklist)
            self.instructions = self.instructions + prompts.FAC_DOC
            routed = list(plan.steps)
            calls = [self.module_call(DRAFT_ID + i, draft.model, draft.effort, [], draft.start)
                     for i, draft in enumerate(plan.drafts)]
            names = [f"d{i}" for i in range(len(calls))]
            survivors = [c for c in self.modules(pool, calls, names) if c is not None]
            if not survivors:
                calls = [self.module_call(REDRAFT_ID + i, SOL, "medium", [], draft.start)
                         for i, draft in enumerate(plan.drafts[:3])]
                survivors = [c for c in self.modules(pool, calls, [f"e{i}" for i in range(len(calls))]) if c is not None]
            if not survivors:
                return fallback_module(self.image)
            self.best_so_far = survivors[0].source
            drafts = survivors
            if plan.draft_keep == 1 and len(drafts) > 1:
                survivors = [drafts[0]]  # the critique picks the merge base; the select is only run if the critique fails
            else:
                survivors = self.drafts_kept(pool, survivors, plan)
            kept = list(survivors)  # the draft picks, for the shipped-module check if the winner still stretches
            survivors = [self.merged_pick(pool, drafts, survivors[0]), *survivors[1:]]
            for round_index in range(1, plan.merge_rounds):
                merged = survivors[0]
                survivors[0] = self.merged_pick(pool, [merged, *drafts], merged, 20 * round_index)
            self.stood_early = self.stand_early(survivors)
            if self.stood_early:
                refreshed = []
                for survivor in survivors:
                    outcome = self.render_module(survivor.name, self.wrap(survivor.raw), survivor.raw)
                    refreshed.append(outcome if isinstance(outcome, Candidate) else survivor)
                survivors = refreshed
            self.best_so_far = survivors[0].source
            steps = list(routed)
            survivors = self.run_steps(pool, survivors, routed, steps, 0, len(steps))
            winner = self.select(pool, survivors, set(), 1, FINAL_SELECT_ID)[0]
            winner = self.unstretched(pool, winner)  # no non-uniform scale on the whole object in what is shipped
            shipped = self.unflagged(winner, [*survivors, *kept, *drafts])  # reject-only: never ship a flagged module
            if shipped is None:
                return fallback_module(self.image)
            winner = self.issue_rounds(pool, shipped)  # three reads of the one worst issue, each followed by a fix
            winner = self.unstretched(pool, winner)
            shipped = self.unflagged(winner, [shipped, *survivors, *kept, *drafts])
            if shipped is None:
                return fallback_module(self.image)
            winner = shipped
            self.best_so_far = winner.source
            with self.renderer.reserving(OPTIONAL_ROOM):
                source = self.fitted_last(winner, plan)
                if self.stood_early:
                    source = stood_up(source, STAND_PITCH)
            return source

    def run_steps(self, pool: ThreadPoolExecutor, survivors: list[Candidate], routed: list[Step], steps: list[Step],
                  start: int, stop: int) -> list[Candidate]:
        plan = self.plan
        for index in range(start, stop):
            if self.renderer.over(CHAIN_ROOM):
                break
            if index:
                steps[index:] = self.fit_rest(list(routed), index, survivors[0])
            step = steps[index]
            survivors = self.advance(pool, survivors, step, index)
            self.best_so_far = survivors[0].source
        return survivors

    def unstretched(self, pool: ThreadPoolExecutor, winner: Candidate) -> Candidate:
        """The chosen module without a non-uniform scale on the whole object, its look unchanged: up to two rewrites that move
        the proportions into the numbers defining the parts, else the latest module of its lineage without one."""
        if not stretches_whole_object(winner.raw):
            return winner
        for request_id, text in ((9790, 'In this step change only how the proportions are made. The module scales the whole object, or the group that holds it, by different amounts along different axes. Remove that scale and build the same proportions into the parts by changing the numbers that define them: the size arguments of each geometry (widths, heights, depths, radii, lengths), the points of profiles, shapes and paths, and the positions of the parts. Do not move the stretch into another scale: no scale.set, scale.x, scale.y, scale.z or geometry.scale with different values along different axes for this. Keep every other part, color and material as it is.'), (9791, "This step has one job. The module stretches the whole object, or the group that holds all of it, with a scale that differs between the axes (a scale.set with unequal values, or a scale.x, scale.y or scale.z set on that object). Remove that scale and give the object the same final proportions through the parts themselves:\n1. Work out the factor the stretch applies along X, along Y and along Z.\n2. Change every part's own size parameters by those factors: widths, heights and depths, radii and lengths, profile and path points, extrusion depths.\n3. Move every part by the same factors: multiply each position along X, Y and Z, nested groups and instances included.\n4. For a rotated part, apply the factors along the object's axes, not along the part's own axes.\n5. Use no scale call with different values along different axes for this, on any object or geometry.\nThen check the renders against the target: the overall width, height and depth must match it as before. Keep every color, material, texture, count and detail, and the structure of the code, exactly as they are; change only the numbers this needs.")):
            call = self.rewrite_call(request_id, *self.plan.repair_call, winner, "", " " + text)
            text_chars = len(call.instructions) + sum(len(c.get("text", "")) for c in call.content)
            images = sum(1 for c in call.content if c["type"] == "input_image")
            if not self.budget.allows([worst_case(call.model, text_chars, images, call.max_output_tokens)], keep_calls=2):
                break  # the end reserve is released for these calls, 2 calls kept
            fixed = self.modules(pool, [call], [f"fx{request_id}"])[0]
            if fixed is not None and not _stretched(fixed.raw) and _nonuniform_scales(fixed.raw) <= _nonuniform_scales(winner.raw):
                fixed.parent = winner.parent
                return fixed  # a rewrite that moves the stretch into the parts' geometry is no fix
        clean = winner.parent
        while clean is not None and _stretched(clean.raw):
            clean = clean.parent
        return clean if clean is not None else winner

    @staticmethod
    def unflagged(winner: Candidate, others: list[Candidate]) -> Candidate | None:
        """The winner unless it still scales its whole object non-uniformly, else the newest module of its lineage
        without that, then the other survivors and the drafts. None when every one of them has it."""
        seen: set[int] = set()
        for start in (winner, *others):
            node = start
            while node is not None and id(node) not in seen:
                seen.add(id(node))
                if not _stretched(node.raw):
                    return node
                node = node.parent
        return None

    def fitted_last(self, winner: Candidate, plan: StagePlan) -> str:
        if not winner.raw:
            return winner.source
        wrapper = chain_wrapper(plan.fill, True)
        source = self.wrap(winner.raw, wrapper)
        try:
            self.renderer.render(source, FRONT_JUDGE)
        except RenderRejected:
            return winner.source
        return source

    def drafts_kept(self, pool: ThreadPoolExecutor, drafts: list[Candidate], plan: StagePlan) -> list[Candidate]:
        ordered = self.select(pool, drafts, set(), len(drafts) - 1 if len(drafts) > plan.draft_keep else plan.draft_keep, SELECT_ID)
        if len(drafts) <= plan.draft_keep:
            return ordered
        kept, starts = [], set()
        for draft in ordered:
            start = plan.drafts[int(draft.name[1:])].start
            if start not in starts:
                starts.add(start)
                kept.append(draft)
        kept += [draft for draft in ordered if draft not in kept]
        return kept[:plan.draft_keep]

    def advance(self, pool: ThreadPoolExecutor, survivors: list[Candidate], step: Step, index: int) -> list[Candidate]:
        select_id = SELECT_ID + 10 * (index + 1)
        calls, names, owners = [], [], []
        bases: dict[int, str] = {}
        for position, parent in enumerate(survivors):
            focus = step.focus[position % len(step.focus)] if step.focus else ""
            # One survivor always takes the first focus, so each step names the single job it owns.
            # A named focus is the whole call: the parts-first and late color lines would push it aside.
            if focus in ("shape", "materials", "details", "parts"):
                focus_extra = ""
            elif index < PARTS_STEPS:
                focus_extra = prompts.PARTS_EARLY
            else:
                focus_extra = prompts.PARTS_LATE
            for number, (model, effort) in enumerate(step.rewrites):
                request_id = REWRITE_BASE * (index + 1) + 10 * position + number
                extra = self.best_view_extra(parent.raw, focus, step)
                extra += (self.gate_notes if "gate" in step.info else "") + step.nudge + focus_extra
                extra += "" if self.soft else round_history(self.history)  # round history, off on soft prompts
                if parent.restore is not None:
                    extra += parent.restore[0]
                zooms = self.photo_zooms() if model in (SOL, SOL6) and ZOOM_FROM <= index < ZOOM_UNTIL else []
                call = self.rewrite_call(request_id, model, effort, parent, focus, extra, step.patch, parent.restore, zooms)
                if step.fallback and not self.fits(call):
                    call = self.rewrite_call(request_id, *step.fallback, parent, focus, extra, step.patch, parent.restore, zooms)
                if step.patch:
                    bases[len(calls)] = parent.raw
                calls.append(call)
                names.append(f"r{index}.{position}.{number}")
                owners.append(position)
        children = self.modules(pool, calls, names, bases if step.patch else None)
        for owner, child in zip(owners, children, strict=True):
            if child is not None:
                child.parent = survivors[owner]
        # Several children of one parent: keep the one the gate scores highest. A rejected child leaves the parent.
        best_score: dict[int, float] = {}
        kept = list(survivors)
        kept_notes, rejected_notes = "", ""
        for nth, (owner, child) in enumerate(zip(owners, children, strict=True)):
            if child is None:
                continue
            accepted, score = self.judge_pick(pool, survivors[owner], child, select_id + 2 * nth, index, *step.gate)
            chosen = accepted and score >= best_score.get(owner, -998.0)
            if chosen:
                best_score[owner] = score
                kept[owner] = child
                kept_notes = self.gate_notes
                if index >= DETAIL_FROM:
                    child.restore = self.restore_note(survivors[owner], child)
            else:
                rejected_notes = self.gate_notes
            self.history.append((index, child.notes, kept[owner] is child))
            self.changes.append((index, code_changes(survivors[owner].raw, child.raw), kept[owner] is child))
        self.gate_notes = kept_notes or rejected_notes
        return kept

    def read_checklist(self, pool: ThreadPoolExecutor) -> str:
        """One reading of the photo into pose, parts, sizes, openings, and colors. Every later call sees the same list."""
        list_model, list_effort = self.plan.checklist_call
        call = Call(CHECKLIST_ID, list_model, prompts.CHECKLIST_SYSTEM, [
            {"type": "input_text", "text": prompts.CHECKLIST_USER}, self.target, *self.closeup], list_effort, GATE_MAX_OUTPUT,
            text=prompts.checklist_schema())
        reply = self.run_stage(pool, [call])[0]
        try:
            answer = json.loads(reply.output_text) if reply is not None else None
            lines = [f"Object: {str(answer['object'])[:120]}", f"How it stands: {str(answer['stance'])[:200]}",
                     f"Pose: {str(answer['pose'])[:240]}"]
            for part in answer["parts"][:24]:
                lines.append(
                    f"- {str(part['name'])[:60]} x{int(part['count'])} ({part['certainty']}): {str(part['where'])[:80]}; "
                    f"faces {str(part['facing'])[:60]}; {str(part['shape'])[:100]}; size {str(part['size'])[:80]}; "
                    f"openings {str(part['openings'])[:80]}; {str(part['color'])[:40]}; mid-tone {str(part['body'])[:16]}; "
                    f"highlight {str(part['flash'])[:16]}; roughness {str(part['roughness'])[:40]}")
            for detail in answer.get("details", [])[:8]:
                lines.append(f"- detail: {str(detail)[:160]}")
        except (ValueError, TypeError, KeyError, AttributeError):
            return ""
        return "\n".join(lines) if len(lines) > 3 else ""

    def photo_zooms(self) -> list[dict[str, Any]]:
        """The photo's most detailed areas, enlarged, computed once per prompt."""
        if self.zooms is None:
            try:
                found = detail_zooms(self.image)
            except Exception:  # noqa: BLE001  an extra input only: without it the rewrite goes out as before
                found = []
            self.zooms = ([{"type": "input_text", "text": prompts.zooms_line([where for _, where in found])},
                           *({"type": "input_image", "image_url": data_url(tile), "detail": "high"} for tile, _ in found)]
                          if found else [])
        return self.zooms

    def restore_note(self, parent: Candidate, child: Candidate) -> tuple[str, str, bytes] | None:
        """When a kept child lost fine detail, the line, caption and sheet for the next rewrite."""
        if len(parent.shots) < 4 or len(child.shots) < 4:
            return None
        try:
            found = detail_sheet(parent.shots[:4], child.shots[:4])
        except Exception:  # noqa: BLE001  a measurement must never cost the chain
            return None
        if found is None:
            return None
        sheet, rows, mapped = found
        cameras = " and ".join(prompts.DETAIL_CAMERAS[view] for view, _ in rows)
        losses = " and ".join(f"{percent}% less {prompts.DETAIL_CAMERAS[view]}" for view, percent in rows)
        caption = (prompts.DETAIL_SHEET if mapped else prompts.DETAIL_SHEET_PAIR).format(cameras=cameras)
        return prompts.DETAIL_CHECK.format(losses=losses), caption, sheet

    def view_scores(self, raw: str) -> list[tuple[str, float, bool]] | None:
        """Outline overlap of the eight best-view cameras against the photo. None when it cannot be measured."""
        key = hashlib.sha256(raw.encode()).hexdigest()
        if key in self._view_scores:
            return self._view_scores[key]
        if not self._outline_ready:
            self._photo_outline = photo_outline(self.image)
            self._outline_ready = True
        target = self._photo_outline
        if target is None or not raw:
            self._view_scores[key] = None
            return None
        try:
            sheet = self.renderer.render(self.wrap(raw), BEST_VIEW)
            columns = math.ceil(math.sqrt(len(BEST_CAMERAS)))
            rows = math.ceil(len(BEST_CAMERAS) / columns)
            with Image.open(io.BytesIO(sheet)) as image:
                if image.size != (columns * BEST_VIEW.img_size, rows * BEST_VIEW.img_size):
                    raise ValueError(f"s2 camera sheet is {image.size[0]}x{image.size[1]}")
            tiles = grid_tiles(sheet, len(BEST_CAMERAS), BEST_VIEW.img_size, columns)
            scores = []
            for (name, front), tile in zip(BEST_CAMERAS, tiles, strict=True):
                mask = outline(keyed(tile))
                scores.append((name, overlap(mask, target) if mask is not None else 0.0, front))
        except Exception as error:  # noqa: BLE001  a camera check must never cost the rewrite
            print(f"s2 cameras skipped: {error}", flush=True)
            self._view_scores[key] = None
            return None
        self._view_scores[key] = scores
        name, score, front = max(scores, key=lambda item: item[1])
        print(f"s2 cameras: closest {name} {score:.2f}" + ("" if front else " (not a front camera)"), flush=True)
        return scores

    def view_sentence(self, raw: str, hold: bool) -> str:
        """The measured closest camera, or "" when the eight views could not be scored.

        A step that must not turn the object gets the camera names without an order to spin it.
        """
        scores = self.view_scores(raw)
        if not scores or max(item[1] for item in scores) <= 0.0:
            return ""
        name, score, front = max(scores, key=lambda item: item[1])
        front_name, front_score, _ = max((item for item in scores if item[2]), key=lambda item: item[1])
        if front:
            return (f" Measured on this module, the closest camera is already a front camera: {name} "
                    f"(outline overlap {score:.2f}). Keep that face toward the front cameras.")
        if hold:
            return (f" Measured on this module, the closest camera is {name} (outline overlap {score:.2f}). "
                    f"The best front camera is {front_name} at {front_score:.2f}.")
        return (f" Measured on this module, the closest camera is {name} (outline overlap {score:.2f}), "
                f"which is not a front camera. The best front camera is {front_name} at {front_score:.2f}.")

    def best_view_extra(self, raw: str, focus: str, step: Step) -> str:
        """The best-view instruction for the steps that can change the picture the judge scores."""
        if focus == "shape":
            template = prompts.S2_SHAPE_STOOD if self.stood_early else prompts.S2_SHAPE
            hold = self.stood_early
        elif focus in ("materials", "details") or step.patch:
            template = prompts.S2_HOLD
            hold = True
        elif step.nudge == prompts.PLAYBOOK:
            template = prompts.S2_PLAY_STOOD if self.stood_early else prompts.S2_PLAY
            hold = self.stood_early
        else:
            return ""
        return template.format(measured=self.view_sentence(raw, hold))

    def stand_early(self, survivors: list[Candidate]) -> bool:
        """If a low object photographed from above matches the photo better stood at 45 degrees, later renders use that."""
        if not survivors or not survivors[0].raw:
            return False
        source = self.wrap(survivors[0].raw)
        if self.stood(survivors[0], source) == source:
            return False
        self.wrapper = stood_up(self.wrapper, STAND_PITCH)
        self.instructions += (
            "\n\nThis object is lying low and the photo shows it from above, so it is shown stood up 45 degrees about "
            "its left-right axis automatically. If it is still low after that, the 15 degree tilt is added. Build it "
            "lying as before; do not rotate it yourself and do not correct either rotation."
        )
        return True

    def stood(self, winner: Candidate, source: str) -> str:
        """Ship the 45 degree stand only when its front outline overlaps the photo by STAND_LEAD more."""
        target = photo_outline(self.image)
        offered = stood_up(source, STAND_PITCH)
        if target is None or offered == source or not winner.raw:
            return source
        level = WRAPPER.replace("0.95 / extent", f"{self.plan.fill} / extent", 1)
        try:
            if not is_low(self.wrap(winner.raw, level), self.renderer):
                return source
            shipped = outline(keyed(self.renderer.render(source, PHOTO_VIEW)))
            standing = outline(keyed(self.renderer.render(offered, PHOTO_VIEW)))
        except RenderRejected:
            return source
        if shipped is None or standing is None or overlap(standing, target) < overlap(shipped, target) + STAND_LEAD:
            return source
        return offered

    @staticmethod
    def best(candidates: list[Candidate], judgements: dict[str, Judgement]) -> Candidate:
        def key(item: tuple[int, Candidate]) -> tuple[float, int]:
            index, candidate = item
            judgement = judgements.get(candidate.name)
            return (judgement.score if judgement else 99.0, index)

        return min(enumerate(candidates), key=key)[1]


def run(image: bytes, seed: int, calls: ModelCalls, renderer: Renderer, plan: StagePlan) -> str | None:
    pipeline = Pipeline(image, seed, calls, renderer)
    try:
        return pipeline.run_stages(plan)
    except (APIConnectionError, CallFailed, WitnessError, ExchangePending, RenderUnavailable):
        raise
    except Exception:
        traceback.print_exc()
        shipped = pipeline.best_so_far  # a module that stretches its whole object is not shipped
        if shipped and not stretches_whole_object(shipped) and not stretches_by_edits(shipped):
            return shipped
        return fallback_module(image)


ROUND_COST = {("gpt-6-astra", "high"): (494, 10313), ("gpt-6.1-sol", "xhigh"): (10712, 9125), ("gpt-6.1-sol", "high"): (748, 9575)}
SELECT_CALL_CREDITS = 15731
MODULE_GROWTH = 1.15


MODULE_CHARS_PER_TOKEN = 2.85
PATCH_FLOOR = 0.4
PATCH_PRIOR = 0.6


def readable(text: object) -> bool:
    """A read text the block would pass on (the shipped filter: not empty, not marked illegible, not a [bracketed] note)."""
    text = str(text).strip()
    return bool(text) and "illegible" not in text.lower() and not (text.startswith("[") and text.endswith("]"))


def text_key(text: object) -> str:
    """Case- and spacing-insensitive form of a read text, for comparing two reads."""
    return "".join(str(text).split()).casefold()


def judge_shots(front: bytes) -> list[bytes]:
    image = Image.open(io.BytesIO(front)).convert("RGB")
    width, height = image.size
    shots = []
    for x, y in ((0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2)):
        buffer = io.BytesIO()
        image.crop((x, y, x + width // 2, y + height // 2)).save(buffer, "PNG")
        shots.append(buffer.getvalue())
    return shots


def round_history(history: list[tuple[int, str, bool]], last: int = 4) -> str:
    """The last rounds' own explanations and whether the judge kept them, so a rejected change is not repeated."""
    lines = []
    for index, notes, kept in history[-last:]:
        text = " ".join(str(notes or "").split())[:280] or "(no explanation)"
        lines.append(f"- round {index + 1}: {text} -> {'KEPT by the judge' if kept else 'REJECTED by the judge (the module went back to the version before it)'}")
    if not lines:
        return ""
    return ("\n\nEarlier rounds, most recent last:\n" + "\n".join(lines)
            + "\nDo not repeat a rejected change the same way; if that part still needs work, change it another way.")


def _issue_key(part: str, fault: str, change: str) -> str:
    """A stable name for one issue, so the same problem on the next read steps the ladder."""
    text = f"{part} {fault}".strip() or change
    words = [word for word in re.sub(r"[^a-z0-9]+", " ", text.casefold()).split() if word not in {"the", "a", "an"}]
    return " ".join(words)


def gate_notes(asks: list[tuple[str, bool, str]], kept_child: bool) -> str:
    other = "the version before it" if kept_child else "a rewrite the judge rejected"
    lines = []
    for where, parent_first, issues in asks:
        issues = issues.strip()
        if not issues:
            continue
        current = 1 if parent_first != kept_child else 2
        lines.append(f"- {where}: Model {current} is the current module, Model {3 - current} is {other}.\n{issues[:4000]}")
    return prompts.GATE_NOTES.format(notes="\n".join(lines)) if lines else ""


def _visible_tokens(reply: object) -> int:
    usage = getattr(reply, "usage", None)
    if usage is None:
        return 0
    get = (lambda obj, key: obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None))
    out = get(usage, "output_tokens") or 0
    details = get(usage, "output_tokens_details")
    reasoning = (get(details, "reasoning_tokens") or 0) if details is not None else 0
    return max(0, int(out) - int(reasoning))


def code_changes(old: str, new: str, limit: int = 10) -> str:
    lines = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
             if line[:1] in "+-" and not line.startswith(("+++", "---")) and line[1:].strip()]
    shown = [f"  {line[0]} {line[1:].strip()[:110]}" for line in lines[:limit]]
    if len(lines) > limit:
        shown.append(f"  ... and {len(lines) - limit} more changed lines")
    return "\n".join(shown) if shown else "  (no code change)"
