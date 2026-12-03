// Minimal 16-bit RGB PNG writer/reader for the grade-kit light maps.
// PNG stores 16-bit samples big-endian; this avoids sharp's 16-bit raw quirks.
import { deflateSync, inflateSync } from "node:zlib";
import { readFileSync, writeFileSync } from "node:fs";

const SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buffer) {
  let c = 0xffffffff;
  for (let i = 0; i < buffer.length; i++) c = CRC_TABLE[(c ^ buffer[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function chunk(type, data) {
  const t = Buffer.from(type, "ascii");
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([t, data])), 0);
  return Buffer.concat([len, t, data, crc]);
}

export function writePng16(file, width, height, samples) {
  const channels = 3;
  const stride = width * channels * 2;
  const bpp = channels * 2;
  const raw = Buffer.alloc((stride + 1) * height);
  const row = Buffer.alloc(stride);
  let o = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) for (let c = 0; c < channels; c++) {
      row.writeUInt16BE(samples[(y * width + x) * channels + c], (x * channels + c) * 2);
    }
    raw[o++] = 1;
    for (let i = 0; i < stride; i++) {
      const left = i >= bpp ? row[i - bpp] : 0;
      raw[o++] = (row[i] - left) & 0xff;
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 16;
  ihdr[9] = 2;
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const png = Buffer.concat([
    SIGNATURE,
    chunk("IHDR", ihdr),
    chunk("IDAT", deflateSync(raw, { level: 9 })),
    chunk("IEND", Buffer.alloc(0)),
  ]);
  writeFileSync(file, png);
  return png.length;
}

export function readPng16(file) {
  const buf = readFileSync(file);
  if (!buf.subarray(0, 8).equals(SIGNATURE)) throw new Error(`not a PNG: ${file}`);
  let off = 8, width = 0, height = 0, bitDepth = 0, colourType = 0;
  const idat = [];
  while (off < buf.length) {
    const len = buf.readUInt32BE(off);
    const type = buf.toString("ascii", off + 4, off + 8);
    const data = buf.subarray(off + 8, off + 8 + len);
    off += 12 + len;
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colourType = data[9];
    } else if (type === "IDAT") idat.push(data);
    else if (type === "IEND") break;
  }
  if (bitDepth !== 16 || colourType !== 2) throw new Error(`expected 16-bit RGB PNG: ${file}`);
  const raw = inflateSync(Buffer.concat(idat));
  const channels = 3;
  const stride = width * channels * 2;
  const out = new Uint16Array(width * height * channels);
  const bpp = channels * 2;
  const row = Buffer.alloc(stride);
  let o = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[o++];
    if (filter === 0) {
      raw.copy(row, 0, o, o + stride);
      o += stride;
    } else if (filter === 1) {
      for (let i = 0; i < stride; i++) {
        const left = i >= bpp ? row[i - bpp] : 0;
        row[i] = (raw[o + i] + left) & 0xff;
      }
      o += stride;
    } else {
      throw new Error(`unsupported PNG filter ${filter}: ${file}`);
    }
    for (let x = 0; x < width; x++) for (let c = 0; c < channels; c++) {
      out[(y * width + x) * channels + c] = row.readUInt16BE((x * channels + c) * 2);
    }
  }
  return { width, height, channels, data: out };
}
