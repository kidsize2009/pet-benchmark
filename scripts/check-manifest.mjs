import fs from 'node:fs';
const m = JSON.parse(fs.readFileSync('C:\\MyProjects\\petmotion\\tools\\pet-benchmark\\out\\follow-demo\\assets\\n46yfixophpcf5fhncwn3a-png\\manifest.json','utf8'));
console.log('frameCount', m.frameCount, 'centreIndex', m.centreIndex, 'fps', m.fps);
console.log('first3:', m.frames.slice(0,3).map(f=>`{i:${f.index} src:${f.source} cf:${f.clipFrame} sp:${f.signedProgress}}`).join(' '));
console.log('centre:', JSON.stringify(m.frames[m.centreIndex]));
console.log('last3:', m.frames.slice(-3).map(f=>`{i:${f.index} src:${f.source} cf:${f.clipFrame} sp:${f.signedProgress}}`).join(' '));
// verify monotonic signedProgress
let mono=true;
for(let i=1;i<m.frames.length;i++) if(m.frames[i].signedProgress < m.frames[i-1].signedProgress) mono=false;
console.log('monotonic signedProgress:', mono);
