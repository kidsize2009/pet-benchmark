import dotenv from 'dotenv';
dotenv.config({ path: 'C:\\MyProjects\\petmotion\\tools\\pet-benchmark\\.env' });

const token = process.env.REPLICATE_API_TOKEN;
if (!token) { console.error('NO REPLICATE_API_TOKEN'); process.exit(1); }

const res = await fetch('https://api.replicate.com/v1/models/bytedance/seedance-2.0', {
  headers: { Authorization: `Bearer ${token}` },
});
console.log('status', res.status);
const text = await res.text();
console.log(text.slice(0, 20000));
