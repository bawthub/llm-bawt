// Patches the shared-browser session factory in playwright-mcp (--isolated).
//
// With --isolated, playwright-mcp shares one browser between sessions and gives
// each session its own context.
//
// TASK-3162: its factory.disposed() returned early while other clients were
// connected, so it never closed that session's context: every page any session
// opened (even after browser_close) kept rendering until the last client
// disconnected, which on a busy bridge is never. Those leaked pages pegged the
// host CPU in Chrome's GPU process. Each session's context now closes when the
// session ends.
//
// TASK-3361: the factory kept the shared browser promise after Chrome died
// (crash, OOM kill, GPU loss), so every later session failed with "Target
// page, context or browser has been closed" until the container restarted. A
// session whose create() failed also leaked its client count. Now a dead
// shared browser is dropped (on "disconnected", or when a new context can't be
// opened on it) and the next session relaunches it, and failed creates give
// their count back. Disconnects are logged to stderr (docker logs).
//
// TASK-4661: a session closing twice at once (browser_close as its turn ends,
// or two calls together) was disposed twice, because it was forgotten only
// after the awaits. The count then stayed one too low until a restart, and the
// next session to end closed the browser under everyone else's pages. A
// session is now forgotten first, so it is disposed once. A close that finishes
// late also no longer drops the page its session has opened since.
//
// Build fails if the upstream code changes shape, so a base bump re-checks it.
const fs = require("fs");

const file = "/app/node_modules/playwright-core/lib/coreBundle.js";
const before = `      create: async (clientInfo) => {
        if (useSharedBrowser && !sharedBrowserPromise) {
          sharedBrowserPromise = (async () => {
            const { browser: browser2, canBind: canBind2 } = await createBrowserWithInfo(config, clientInfo, options);
            if (canBind2)
              await browser2.bind(clientInfo.clientName, { workspaceDir: clientInfo.cwd });
            return browser2;
          })().catch((error) => {
            sharedBrowserPromise = void 0;
            throw error;
          });
        }
        clientCount++;
        const { browser, canBind } = sharedBrowserPromise ? { browser: await sharedBrowserPromise, canBind: false } : await createBrowserWithInfo(config, clientInfo, options);
        if (canBind) {
          const count = (clientNameCounters.get(clientInfo.clientName) ?? 0) + 1;
          clientNameCounters.set(clientInfo.clientName, count);
          const sessionName = count > 1 ? \`\${clientInfo.clientName} (\${count})\` : clientInfo.clientName;
          await browser.bind(sessionName, { workspaceDir: clientInfo.cwd });
        }
        const browserContext = config.browser.isolated ? await browser.newContext(config.browser.contextOptions) : browser.contexts()[0];
        return new BrowserBackend(config, browserContext, tools);
      },
      disposed: async (backend) => {
        clientCount--;
        if (sharedBrowserPromise && clientCount > 0)
          return;
        testDebug2("close browser");
        sharedBrowserPromise = void 0;
        const browserContext = backend.browserContext;
        await browserContext.close().catch(() => {
        });
        await browserContext.browser().close().catch(() => {
        });
      }`;
const after = `      create: async (clientInfo) => {
        if (!useSharedBrowser) {
          const { browser, canBind } = await createBrowserWithInfo(config, clientInfo, options);
          if (canBind) {
            const count = (clientNameCounters.get(clientInfo.clientName) ?? 0) + 1;
            clientNameCounters.set(clientInfo.clientName, count);
            const sessionName = count > 1 ? \`\${clientInfo.clientName} (\${count})\` : clientInfo.clientName;
            await browser.bind(sessionName, { workspaceDir: clientInfo.cwd });
          }
          const browserContext = config.browser.isolated ? await browser.newContext(config.browser.contextOptions) : browser.contexts()[0];
          return new BrowserBackend(config, browserContext, tools);
        }
        const dropSharedBrowser = (promise, browser, reason) => {
          if (sharedBrowserPromise !== promise)
            return;
          console.error(\`playwright-mcp: shared browser \${reason}; the next session relaunches it\`);
          sharedBrowserPromise = void 0;
          browser?.close().catch(() => {
          });
        };
        clientCount++;
        try {
          for (let attempt = 0; ; attempt++) {
            if (!sharedBrowserPromise) {
              const promise2 = (async () => {
                const { browser: browser2, canBind: canBind2 } = await createBrowserWithInfo(config, clientInfo, options);
                if (canBind2)
                  await browser2.bind(clientInfo.clientName, { workspaceDir: clientInfo.cwd });
                browser2.once("disconnected", () => dropSharedBrowser(promise2, void 0, "disconnected"));
                return browser2;
              })();
              promise2.catch(() => {
                if (sharedBrowserPromise === promise2)
                  sharedBrowserPromise = void 0;
              });
              sharedBrowserPromise = promise2;
            }
            const promise = sharedBrowserPromise;
            const browser = await promise;
            const retry = attempt === 0;
            if (!browser.isConnected()) {
              dropSharedBrowser(promise, browser, "was already closed");
              if (retry)
                continue;
              throw new Error("playwright-mcp: relaunched shared browser closed before use");
            }
            try {
              const browserContext = config.browser.isolated ? await browser.newContext(config.browser.contextOptions) : browser.contexts()[0];
              return new BrowserBackend(config, browserContext, tools);
            } catch (error) {
              if (retry && (!browser.isConnected() || /has been closed/.test(String(error)))) {
                dropSharedBrowser(promise, browser, \`refused a new context (\${String(error).split("\\n")[0]})\`);
                continue;
              }
              throw error;
            }
          }
        } catch (error) {
          clientCount--;
          throw error;
        }
      },
      disposed: async (backend) => {
        clientCount--;
        if (useSharedBrowser && clientCount > 0) {
          await backend.browserContext.close().catch(() => {
          });
          return;
        }
        testDebug2("close browser");
        const sharedPromise = sharedBrowserPromise;
        sharedBrowserPromise = void 0;
        const browserContext = backend.browserContext;
        await browserContext.close().catch(() => {
        });
        await browserContext.browser().close().catch(() => {
        });
        await sharedPromise?.then((browser) => browser.close()).catch(() => {
        });
      }`;

const disposeBefore = `        await backend.dispose?.();
        await factory.disposed(backend).catch(serverDebug);
        this._backends.delete(backend);`;
const disposeAfter = `        this._backends.delete(backend);
        await backend.dispose?.();
        await factory.disposed(backend).catch(serverDebug);`;
const closeBefore = `      const backend = await backendPromise;
      const toolResult = await backend.callTool(request2.params.name, request2.params.arguments || {}, extra.signal);
      if (toolResult.isClose) {
        await backendManager.disposeBackend(backend).catch(serverDebug);
        backendPromise = void 0;`;
const closeAfter = `      const current = backendPromise;
      const backend = await current;
      const toolResult = await backend.callTool(request2.params.name, request2.params.arguments || {}, extra.signal);
      if (toolResult.isClose) {
        await backendManager.disposeBackend(backend).catch(serverDebug);
        if (backendPromise === current)
          backendPromise = void 0;`;

let source = fs.readFileSync(file, "utf8");
for (const [from, to] of [[before, after], [disposeBefore, disposeAfter], [closeBefore, closeAfter]]) {
  const count = source.split(from).length - 1;
  if (count !== 1) {
    console.error(`patch-playwright-mcp: expected 1 match, found ${count}, for:\n${from}`);
    process.exit(1);
  }
  source = source.replace(from, () => to);
}
fs.writeFileSync(file, source);
console.log("patch-playwright-mcp: sessions close once, with their context; a dead shared browser relaunches");
