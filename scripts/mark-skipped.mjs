import fs from 'node:fs';
const p = 'C:\\MyProjects\\petmotion\\tools\\pet-benchmark\\out\\follow-demo\\state.json';
const s = JSON.parse(fs.readFileSync(p, 'utf8'));
let n = 0;
for (const j of s.jobs) {
  if (j.photoId === 'file-00000000b82881f4920564827bf088ba-pn') {
    j.status = 'skipped';
    j.error = null;
    j.updatedAt = new Date().toISOString();
    n++;
  }
}
fs.writeFileSync(p, JSON.stringify(s, null, 2));
console.log(`marked ${n} snow cat jobs skipped`);
s.jobs.forEach((j) => console.log(j.photoId.slice(0,12) + '/' + j.direction, j.status));
