// TASK-3162: close each MCP session's browser context when the session ends.
//
// With --isolated, playwright-mcp shares one browser between sessions and gives
// each session its own context. Its factory.disposed() returned early while
// other clients were connected, so it never closed that session's context:
// every page any session opened (even after browser_close) kept rendering
// until the last client disconnected, which on a busy bridge is never. Those
// leaked pages pegged the host CPU in Chrome's GPU process.
//
// Build fails if the upstream code changes shape, so a base bump re-checks it.
const fs = require("fs");

const file = "/app/node_modules/playwright-core/lib/coreBundle.js";
const before = `        clientCount--;
        if (sharedBrowserPromise && clientCount > 0)
          return;`;
const after = `        clientCount--;
        if (sharedBrowserPromise && clientCount > 0) {
          await backend.browserContext.close().catch(() => {
          });
          return;
        }`;

const source = fs.readFileSync(file, "utf8");
const count = source.split(before).length - 1;
if (count !== 1) {
  console.error(`patch-playwright-mcp: expected 1 match, found ${count}`);
  process.exit(1);
}
fs.writeFileSync(file, source.replace(before, after));
console.log("patch-playwright-mcp: session contexts now close on dispose");
