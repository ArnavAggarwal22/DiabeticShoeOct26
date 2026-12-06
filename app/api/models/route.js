// app/api/models/route.js — the models a prediction can run (names come from the ML service).
import { mlFetch, relayJson, serviceUnavailable } from "../../../lib/mlClient";

export async function GET() {
  try {
    return relayJson(await mlFetch("/models", { timeoutMs: 60000 }));
  } catch (err) {
    return serviceUnavailable(err);
  }
}

export const dynamic = "force-dynamic";
