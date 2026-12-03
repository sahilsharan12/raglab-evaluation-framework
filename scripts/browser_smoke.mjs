/* Verify the locally running dashboard with Chromium's DevTools protocol. */
import { spawn } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";

const output = process.env.RAGLAB_SCREENSHOTS || "runs/task009-screenshots";
const validationRun = process.env.RAGLAB_VALIDATION_RUN;
const heldOutRun = process.env.RAGLAB_HELD_OUT_RUN;
const readOnly = process.env.RAGLAB_READ_ONLY === "1";
const port = 9227;
const base = "http://127.0.0.1:8501";
const profile = await mkdtemp(join(tmpdir(), "raglab-browser-"));
await mkdir(output, { recursive: true });
const browser = spawn(process.env.CHROME_BIN || "google-chrome", [
  "--headless=new", "--no-sandbox", "--disable-dev-shm-usage",
  "--disable-background-networking", "--disable-component-update", "--disable-sync",
  "--no-first-run", "--no-default-browser-check", "--disable-default-apps",
  "--proxy-server=http://127.0.0.1:9", "--proxy-bypass-list=127.0.0.1;localhost",
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, base,
], { stdio: "ignore" });
let socket;

async function until(callback, description, timeout = 18000) {
  const end = Date.now() + timeout;
  let previous;
  while (Date.now() < end) {
    try {
      const value = await callback();
      if (value) return value;
    } catch (error) {
      previous = error;
    }
    await delay(220);
  }
  throw new Error(`Timed out waiting for ${description}${previous ? `: ${previous.message}` : ""}`);
}

try {
  const tab = await until(async () => {
    const response = await fetch(`http://127.0.0.1:${port}/json/list`);
    return (await response.json()).find(item => item.type === "page");
  }, "Chrome DevTools");
  socket = new WebSocket(tab.webSocketDebuggerUrl);
  const pending = new Map();
  let sequence = 0;
  socket.addEventListener("message", ({ data }) => {
    const message = JSON.parse(data);
    const promise = pending.get(message.id);
    if (!promise) return;
    pending.delete(message.id);
    if (message.error) promise.reject(new Error(message.error.message));
    else promise.resolve(message.result);
  });
  await new Promise((resolve, reject) => {
    socket.addEventListener("open", resolve, { once: true });
    socket.addEventListener("error", reject, { once: true });
  });
  function send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = ++sequence;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
  }
  async function evaluate(expression) {
    const response = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
    if (response.exceptionDetails) throw new Error(response.exceptionDetails.text);
    return response.result.value;
  }
  async function page(path, title) {
    await send("Page.navigate", { url: base + path });
    await until(
      () => evaluate(`[...document.querySelectorAll("h1")].some(node => node.textContent.trim() === ${JSON.stringify(title)})`),
      title,
    );
    if (await evaluate('!!document.querySelector("[data-testid=stException]")')) {
      throw new Error(`Streamlit rendered a Python exception on ${title}`);
    }
  }
  async function click(label) {
    const expression = `(() => {
      const button = [...document.querySelectorAll("button")].find(node => !node.disabled && node.textContent.trim() === ${JSON.stringify(label)});
      if (!button) return false;
      button.click();
      return true;
    })()`;
    await until(() => evaluate(expression), label);
  }
  async function has(text, timeout) {
    await until(() => evaluate(`document.body.innerText.includes(${JSON.stringify(text)})`), text, timeout);
  }
  async function clickElement(selector, description) {
    const point = await until(() => evaluate(`(() => {
      const node = ${selector};
      if (!node) return null;
      node.scrollIntoView({ block: "nearest" });
      const { x, y, width, height } = node.getBoundingClientRect();
      return width && height ? { x: x + width / 2, y: y + height / 2 } : null;
    })()`), description);
    for (const type of ["mousePressed", "mouseReleased"]) {
      await send("Input.dispatchMouseEvent", { type, ...point, button: "left", clickCount: 1 });
    }
  }
  async function screenshot(name) {
    const image = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: false });
    await writeFile(join(output, `${name}.png`), Buffer.from(image.data, "base64"));
  }
  await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1440, height: 1080, deviceScaleFactor: 1, mobile: false });

  async function selectOption(index, label) {
    await clickElement(`document.querySelectorAll('[data-testid="stSelectbox"] [role="combobox"]')[${index}]`, label);
    if (heldOutRun) await send("Input.insertText", { text: heldOutRun });
    await clickElement(`[...document.querySelectorAll('[role="option"]')]
      .find(node => node.textContent.trim() === ${JSON.stringify(label)})`, label);
    if (!heldOutRun) await has(label);
  }

  async function evaluationScreenshot() {
    await page("/evaluation", "Evaluation");
    if (validationRun || heldOutRun) {
      await selectOption(0, heldOutRun ? heldOutRun + " · held-out" : validationRun + " · validation");
      await until(() => evaluate(`[...document.querySelectorAll('[data-testid="stPlotlyChart"] .js-plotly-plot')]
        .some(node => node.offsetHeight > 0 && node.data?.some(series => series.x?.includes("agentic · geoai"))
          && node.querySelectorAll('.barlayer .point path').length ${heldOutRun ? "=== 8" : ">= 15"})`), "rendered comparison bars", 45000);
    } else {
      await until(() => evaluate('!!document.querySelector("[data-testid=stPlotlyChart] .main-svg")'), "evaluation chart");
    }
    await evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))");
    await screenshot("evaluation");
  }

  if (process.env.RAGLAB_EVALUATION_ONLY === "1") {
    await evaluationScreenshot();
    console.log(JSON.stringify({ evaluation: heldOutRun || validationRun, screenshots: output }));
  } else {
    await page("/", "Overview");
    await has("Measured retrieval");
    await until(() => evaluate('!!document.querySelector("[data-testid=stPlotlyChart] .main-svg")'), "overview chart");
    await screenshot("overview");

    await page("/playground", "RAG Playground");
    if (!readOnly) {
      await click("Run query");
      await has("10 metres", 75000);
      await has("Citations");
      await has("[1] Sentinel-2");
      await screenshot("playground-cited-answer");
    }

    await page("/architectures", "Architecture Lab");
    if (!readOnly) {
      await click("Run comparison");
      await has("An ad hoc question has no reference-based score.", 90000);
      const citedAnswers = await evaluate('[...document.querySelectorAll("[data-testid=stText]")].filter(node => node.textContent.includes("10 metres")).length');
      if (citedAnswers < 2) throw new Error("Expected two measured answers");
      await screenshot("architecture-comparison");
    }

    await evaluationScreenshot();
    for (const [path, title] of [
      ["/models", "Model Lab"], ["/experiments", "Experiments"],
      ["/optimization", "Optimization"], ["/datasets", "Datasets"], ["/system", "System Monitor"],
    ]) {
      await page(path, title);
    }
    console.log(JSON.stringify({ pages: 9, ...(readOnly ? {} : { query: "cited 10 metres", comparison: "two measured answers" }), screenshots: output }));
  }
} finally {
  socket?.close();
  browser.kill();
  await delay(500);
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
