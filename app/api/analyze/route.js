// app/api/analyze/route.js
// Thin proxy to the Python ML service (ml/), which does all the analysis.
//
// The browser gzip-compresses the upload (Content-Encoding: gzip) because raw terminal logs easily
// exceed Vercel's 4.5 MB request limit; the compressed bytes are forwarded untouched and the ML
// service decompresses them. Plain JSON in the older {age, gender, weight, leftCsvData, ...} shape
// is still accepted.
import { mlFetch, relayJson, serviceUnavailable } from "../../../lib/mlClient";

const CLINICAL_KEYS = [
  "height_cm", "diabetes_years", "hba1c", "neuropathy", "pad", "deformity", "prior_ulcer", "prior_amputation",
];

export async function POST(request) {
  const gzipped = (request.headers.get("content-encoding") || "").toLowerCase() === "gzip";
  let body;
  if (gzipped) {
    body = Buffer.from(await request.arrayBuffer());
  } else {
    let payload;
    try {
      payload = await request.json();
    } catch {
      return Response.json({ error: "Invalid JSON body." }, { status: 400 });
    }
    if (payload.left_csv && payload.right_csv) {
      body = JSON.stringify(payload);
    } else {
      const { age, gender, weight, leftCsvData, rightCsvData, clinical = {} } = payload;
      if (!leftCsvData || !rightCsvData) {
        return Response.json({ error: "Both left and right shoe logs are required." }, { status: 400 });
      }
      const meta = { age, sex: gender, weight_kg: weight };
      for (const k of CLINICAL_KEYS) if (clinical[k] !== undefined && clinical[k] !== "") meta[k] = clinical[k];
      body = JSON.stringify({ meta, left_csv: leftCsvData, right_csv: rightCsvData });
    }
  }

  try {
    const res = await mlFetch("/predict", {
      timeoutMs: 290000, // the AI analysis may try several models
      method: "POST",
      headers: { "Content-Type": "application/json", ...(gzipped ? { "Content-Encoding": "gzip" } : {}) },
      body,
    });
    return relayJson(res);
  } catch (err) {
    return serviceUnavailable(err);
  }
}

export const dynamic = "force-dynamic";
export const maxDuration = 300; // seconds: AI analysis can take a while when it falls back across models
