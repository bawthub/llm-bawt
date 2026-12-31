// Shared playwright-mcp launcher (TASK-3644). Bots' browser renders on
// aurora's GPU when it is up and falls back to a local software-rendered
// browser when it isn't, per new MCP session, with no bot action.
//
//   playwright-mcp  --remoteEndpoint-->  127.0.0.1:3013 (this relay)
//     relay, per connection: aurora GPU server (PLAYWRIGHT_GPU_ENDPOINT, e.g.
//     aurora:3011/mcp, Chromium on the RTX 3080) if it accepts a TCP connect
//     within 1.5 s, else the local SwiftShader browser on 127.0.0.1:3012.
//
// The remote server's playwright-core must match this image's version.
// Arguments are passed through to the MCP CLI unchanged.
import net from "node:net";
import { spawn } from "node:child_process";

const require_ = (await import("node:module")).createRequire("/app/");
const { chromium } = require_("playwright-core");
const LOCAL_PORT = 3012, RELAY_PORT = 3013, WS_PATH = "/mcp";
const gpu = process.env.PLAYWRIGHT_GPU_ENDPOINT ? new URL(process.env.PLAYWRIGHT_GPU_ENDPOINT) : null;

const local = await chromium.launchServer({
  headless: true, channel: "chromium", host: "127.0.0.1", port: LOCAL_PORT, wsPath: WS_PATH,
  chromiumSandbox: false,
  // The dead-end address stops Chrome sending each page's form fields to Google's
  // autofill service. An empty value doesn't: Chrome then uses the default.
  args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
    "--autofill-server-url=http://127.0.0.1:9/"],
});
local.process().once("exit", () => { console.error("local browser exited"); process.exit(1); });

function dial(host, port, ms) {
  return new Promise((resolve) => {
    const s = net.connect({ host, port });
    const t = setTimeout(() => { s.destroy(); resolve(null); }, ms);
    s.once("connect", () => { clearTimeout(t); resolve(s); });
    s.once("error", () => { clearTimeout(t); resolve(null); });
  });
}

net.createServer(async (client) => {
  client.pause();
  let up = gpu && (await dial(gpu.hostname, Number(gpu.port), 1500));
  // The GPU server serves its own path; rewrite the request line if it differs.
  let rewrite = up && gpu.pathname !== WS_PATH;
  if (!up) up = await dial("127.0.0.1", LOCAL_PORT, 1500);
  if (!up) return client.destroy();
  console.error(`browser session -> ${up.remotePort === LOCAL_PORT ? "local CPU" : `GPU ${gpu.host}`}`);
  if (rewrite) {
    client.once("data", (buf) => {
      up.write(buf.toString("latin1").replace(` ${WS_PATH} `, ` ${gpu.pathname} `), "latin1");
      client.pipe(up);
    });
  } else client.pipe(up);
  up.pipe(client);
  client.resume();
  const end = () => { client.destroy(); up.destroy(); };
  client.once("close", end); up.once("close", end);
  client.on("error", end); up.on("error", end);
}).listen(RELAY_PORT, "127.0.0.1");

const mcp = spawn(process.execPath, ["/app/cli.js", ...process.argv.slice(2), "--endpoint", `ws://127.0.0.1:${RELAY_PORT}${WS_PATH}`], { stdio: "inherit" });
mcp.once("exit", (code) => process.exit(code ?? 1));
for (const sig of ["SIGTERM", "SIGINT"]) process.on(sig, () => mcp.kill(sig));
