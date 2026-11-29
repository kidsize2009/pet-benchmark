import dotenv from 'dotenv';
dotenv.config({ path: 'C:\\MyProjects\\petmotion\\tools\\pet-benchmark\\.env' });
const id = process.argv[2] || 'brx7rycdsnrmw0d1t4y8hajwam';
const token = process.env.REPLICATE_API_TOKEN;
const res = await fetch(`https://api.replicate.com/v1/predictions/${id}`, { headers: { Authorization: `Bearer ${token}` } });
const p = await res.json();
console.log(JSON.stringify({ status: p.status, output: p.output, error: p.error, metrics: p.metrics, created_at: p.created_at, completed_at: p.completed_at }, null, 2));
