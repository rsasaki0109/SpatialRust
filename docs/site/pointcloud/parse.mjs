// Local, dependency-free parsers for small ASCII point files.
// Returns interleaved x, y, z as a Float32Array; nothing leaves the browser.

export const MAX_POINTS = 400_000;

function finish(values, total) {
  const count = values.length / 3;
  if (count === 0) throw new Error("no x y z rows found");
  let note = "";
  let positions = Float32Array.from(values);
  if (count > MAX_POINTS) {
    // Deterministic stride subsample keeps the playground interactive.
    const stride = count / MAX_POINTS;
    const out = new Float32Array(MAX_POINTS * 3);
    for (let i = 0; i < MAX_POINTS; i++) {
      const src = Math.floor(i * stride) * 3;
      out[3 * i] = positions[src];
      out[3 * i + 1] = positions[src + 1];
      out[3 * i + 2] = positions[src + 2];
    }
    positions = out;
    note = `subsampled ${total.toLocaleString()} → ${MAX_POINTS.toLocaleString()} points`;
  }
  return { positions, note };
}

function pushRow(values, tokens, ix, iy, iz) {
  const x = Number(tokens[ix]);
  const y = Number(tokens[iy]);
  const z = Number(tokens[iz]);
  if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) values.push(x, y, z);
}

function parsePcd(lines) {
  let fields = null;
  let i = 0;
  for (; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith("#")) continue;
    const [key, ...rest] = line.split(/\s+/);
    if (key === "FIELDS") fields = rest;
    if (key === "DATA") {
      if (rest[0] !== "ascii") throw new Error(`PCD DATA ${rest[0]} is not supported; save as ascii`);
      i++;
      break;
    }
  }
  if (!fields) throw new Error("PCD header has no FIELDS line");
  const [ix, iy, iz] = ["x", "y", "z"].map((name) => fields.indexOf(name));
  if (ix < 0 || iy < 0 || iz < 0) throw new Error("PCD has no x y z fields");
  const values = [];
  for (; i < lines.length; i++) pushRow(values, lines[i].trim().split(/\s+/), ix, iy, iz);
  return finish(values, values.length / 3);
}

function parsePly(lines) {
  let vertexCount = 0;
  let inVertex = false;
  const props = [];
  let i = 1;
  for (; i < lines.length; i++) {
    const tokens = lines[i].trim().split(/\s+/);
    if (tokens[0] === "format" && tokens[1] !== "ascii") {
      throw new Error(`PLY ${tokens[1]} is not supported; save as ascii`);
    }
    if (tokens[0] === "element") {
      inVertex = tokens[1] === "vertex";
      if (inVertex) vertexCount = Number(tokens[2]);
    } else if (tokens[0] === "property" && inVertex) {
      props.push(tokens[tokens.length - 1]);
    } else if (tokens[0] === "end_header") {
      i++;
      break;
    }
  }
  const [ix, iy, iz] = ["x", "y", "z"].map((name) => props.indexOf(name));
  if (ix < 0 || iy < 0 || iz < 0) throw new Error("PLY vertex element has no x y z");
  const values = [];
  const end = Math.min(lines.length, i + vertexCount);
  for (; i < end; i++) pushRow(values, lines[i].trim().split(/\s+/), ix, iy, iz);
  return finish(values, values.length / 3);
}

function parseXyz(lines) {
  const values = [];
  for (const line of lines) {
    const tokens = line.trim().split(/[\s,;]+/);
    if (tokens.length >= 3) pushRow(values, tokens, 0, 1, 2);
  }
  return finish(values, values.length / 3);
}

/** Parses ASCII PCD, ASCII PLY, or whitespace/comma separated XYZ rows. */
export function parsePointFile(buffer) {
  const text = new TextDecoder("utf-8", { fatal: false }).decode(buffer);
  const lines = text.split(/\r?\n/);
  const head = text.slice(0, 64).trimStart();
  if (head.startsWith("ply")) return parsePly(lines);
  if (/^(#.*\n)*\s*(VERSION|FIELDS)/m.test(text.slice(0, 512))) return parsePcd(lines);
  return parseXyz(lines);
}
