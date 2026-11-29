import sharp from 'sharp';
import fs from 'fs';
const dir = 'C:\\MyProjects\\_follow_photos';
for (const f of fs.readdirSync(dir).sort()) {
  const p = `${dir}/${f}`;
  const meta = await sharp(p).metadata();
  console.log(f, meta.width, 'x', meta.height, Math.round(meta.width / meta.height * 1000) / 1000);
}
