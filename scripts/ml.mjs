// Cross-platform runner for the Python ML service: `node scripts/ml.mjs <setup|dev|start|test|build-starter>`.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, watch } from "node:fs";
import path from "node:path";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")), "..");
const mlDir = path.join(root, "ml");
const win = process.platform === "win32";
const venvPy = path.join(mlDir, ".venv", win ? "Scripts" : "bin", win ? "python.exe" : "python");
const run = (cmd, args, cwd = mlDir) => {
  const r = spawnSync(cmd, args, { cwd, stdio: "inherit" });
  if (r.status !== 0) process.exit(r.status ?? 1);
};
const serverArgs = ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", process.env.ML_PORT || "8000"];

// Dev mode restarts the server when code or the calibration file changes. uvicorn's own --reload is
// not used: on Windows it stops the old server with a console-wide Ctrl+C, which also kills the
// reloader and this script, so the service silently disappeared after the first edit.
function devServer() {
  let child = null;
  let timer = null;
  let stopping = false;
  const start = () => {
    child = spawn(venvPy, serverArgs, { cwd: mlDir, stdio: "inherit" });
    child.on("exit", (code) => {
      if (!stopping && code !== null && code !== 0) console.log(`\n[ml] server exited (code ${code}); fix the error and save a file to restart.`);
    });
  };
  const restart = (file) => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      console.log(`\n[ml] ${file} changed - restarting...`);
      const old = child;
      if (!old || old.exitCode !== null || old.signalCode !== null) return start();
      stopping = true;
      old.once("exit", () => { stopping = false; start(); });
      old.kill();  // TerminateProcess on Windows: no console-wide Ctrl+C
    }, 400);
  };
  for (const dir of ["app", "models"]) {
    watch(path.join(mlDir, dir), { recursive: true }, (_event, file) => {
      if (file && /\.(py|json|joblib)$/.test(file) && !file.includes("__pycache__")) restart(`${dir}/${file}`);
    });
  }
  const shutdown = () => { stopping = true; child?.kill(); process.exit(0); };
  process.on("SIGINT", shutdown);
  process.on("SIGTERM", shutdown);
  console.log("[ml] dev server with auto-restart (watching ml/app and ml/models)");
  start();
}

const task = process.argv[2] || "dev";
if (task === "setup") {
  if (!existsSync(venvPy)) run(win ? "python" : "python3", ["-m", "venv", ".venv"]);
  run(venvPy, ["-m", "pip", "install", "-r", "requirements-dev.txt"]);
} else {
  if (!existsSync(venvPy)) {
    console.error("ML virtualenv not found. Run `npm run ml:setup` first.");
    process.exit(1);
  }
  if (task === "test") run(venvPy, ["-m", "pytest", "-q"]);
  else if (task === "build-starter") run(venvPy, ["build_starter.py"]);
  else if (task === "dev") devServer();
  else run(venvPy, serverArgs);
}
