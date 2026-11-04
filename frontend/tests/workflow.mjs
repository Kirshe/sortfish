// Run against a local server: npm run test:e2e
import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { chromium } from "playwright";

const baseURL = process.env.EASY_CLASSIFIERS_URL || "http://127.0.0.1:8000";
const browser = await chromium.launch({
  headless: true,
  ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE
    ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE }
    : {}),
});
await mkdir("test-results", { recursive: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1050 },
  });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  await page.goto(baseURL);
  await page.getByRole("button", { name: /Support tickets/ }).click();
  await page.getByText("Validated and ready to train").waitFor();
  await page.screenshot({
    path: "test-results/dataset-desktop.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Continue to training" }).click();
  await page.getByRole("radio", { name: /TF-IDF/ }).check();
  await page.getByRole("button", { name: "Train classifier" }).click();
  await page.getByText("Ready for predictions").waitFor({ timeout: 60000 });
  await page.locator("#prediction-text").fill("Please send my invoice.");
  await page
    .getByRole("button", { name: "Classify text", exact: true })
    .click();
  await page.locator(".prediction-result").waitFor();
  assert.equal(await page.locator(".score-row").count(), 3);
  await page.screenshot({
    path: "test-results/results-desktop.png",
    fullPage: true,
  });
  const downloaded = page.waitForEvent("download");
  await page.getByRole("link", { name: "Model JSON" }).click();
  const download = await downloaded;
  const artifact = JSON.parse(await readFile(await download.path(), "utf8"));
  assert.deepEqual(artifact.labels, ["billing", "shipping", "technical"]);
  await page.reload();
  await page.getByRole("button", { name: /Your classifiers/ }).click();
  await page
    .locator(".model-card")
    .filter({ hasText: "Support ticket routing" })
    .first()
    .click();
  await page.getByText("Ready for predictions").waitFor();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({
    path: "test-results/results-mobile.png",
    fullPage: true,
  });
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    ),
    false,
    "Mobile page overflows horizontally",
  );
  await page
    .getByRole("button", { name: "New classifier", exact: true })
    .click();
  await page.screenshot({
    path: "test-results/dataset-mobile.png",
    fullPage: true,
  });
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth > innerWidth,
    ),
    false,
  );
  assert.deepEqual(errors, [], "Browser reported JavaScript errors");
  console.log(
    "Passed: train, evaluate, predict, export, reload, and mobile layout.",
  );
} finally {
  await browser.close();
}
