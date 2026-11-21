/**
 * stl.js —— 极简二进制 STL 解析器（纯浏览器/Node 通用，无依赖）。
 *
 * 官方 Lite3 网格是二进制 STL（header + uint32 三角形数 + 每三角形 50 字节）。
 * 仅解析顶点与法线，返回可直接交给 three.js BufferGeometry 的 Float32Array。
 *
 * 用法：
 *   const buf = await (await fetch(url)).arrayBuffer();
 *   const mesh = parseSTL(buf);      // {positions, normals, count}
 *   const geo = new THREE.BufferGeometry();
 *   geo.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
 *   geo.setAttribute('normal', new THREE.BufferAttribute(mesh.normals, 3));
 */

/** 判断是否二进制 STL（比 "solid" 前缀更可靠）。 */
export function isBinarySTL(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength < 84) return false;
  const view = new DataView(buffer);
  const tri = view.getUint32(80, true);
  if (84 + tri * 50 === bytes.byteLength) return true;
  // 头部以 solid 开头且长度不匹配时可能是 ASCII
  const head = String.fromCharCode.apply(null, bytes.subarray(0, 5)).toLowerCase();
  return head === 'solid' && 84 + tri * 50 !== bytes.byteLength ? false : true;
}

/** 解析二进制 STL。 */
export function parseBinarySTL(buffer) {
  const view = new DataView(buffer);
  const count = view.getUint32(80, true);
  const expected = 84 + count * 50;
  if (expected !== buffer.byteLength) {
    throw new Error(`STL 长度不匹配: 期望 ${expected}，实际 ${buffer.byteLength}`);
  }
  const positions = new Float32Array(count * 9);
  const normals = new Float32Array(count * 9);
  let o = 84;
  for (let i = 0; i < count; i++) {
    const nx = view.getFloat32(o, true);
    const ny = view.getFloat32(o + 4, true);
    const nz = view.getFloat32(o + 8, true);
    const base = i * 9;
    for (let v = 0; v < 3; v++) {
      const p = o + 12 + v * 12;
      const idx = base + v * 3;
      positions[idx] = view.getFloat32(p, true);
      positions[idx + 1] = view.getFloat32(p + 4, true);
      positions[idx + 2] = view.getFloat32(p + 8, true);
      normals[idx] = nx;
      normals[idx + 1] = ny;
      normals[idx + 2] = nz;
    }
    o += 50;
  }
  return { positions, normals, count };
}

/** 解析 ASCII STL（容错用；官方模型不出现）。 */
export function parseASCIISTL(text) {
  const positions = [];
  const normals = [];
  const vre = /vertex\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)/g;
  const nre = /facet\s+normal\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)\s+([-0-9.eE+]+)/g;
  const nmatches = [...text.matchAll(nre)];
  const verts = [...text.matchAll(vre)];
  for (let i = 0; i < verts.length; i += 3) {
    const n = nmatches[Math.floor(i / 3)] || [0, 0, 1];
    for (let k = 0; k < 3; k++) {
      positions.push(Number(verts[i + k][1]), Number(verts[i + k][2]), Number(verts[i + k][3]));
      normals.push(Number(n[1]), Number(n[2]), Number(n[3]));
    }
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals), count: positions.length / 9 };
}

/** 二进制/ASCII 自动识别解析。 */
export function parseSTL(buffer) {
  if (typeof buffer === 'string') return parseASCIISTL(buffer);
  const bytes = new Uint8Array(buffer);
  const head = String.fromCharCode.apply(null, bytes.subarray(0, 5)).toLowerCase();
  if (head === 'solid') {
    try {
      const text = new TextDecoder('utf-8').decode(bytes);
      if (text.includes('vertex')) return parseASCIISTL(text);
    } catch (e) { /* fallthrough */ }
  }
  return parseBinarySTL(buffer);
}

/** 网格包围盒（用于自检/相机适配）。 */
export function meshBounds(positions) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const v = positions[i + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
  return { min, max, size: [max[0] - min[0], max[1] - min[1], max[2] - min[2]] };
}

export default { parseSTL, parseBinarySTL, parseASCIISTL, isBinarySTL, meshBounds };
