// Run against a local server: npm run test:e2e
import assert from "node:assert/strict";
import { mkdir } from "node:fs/promises";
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
  await page.getByRole("heading", { name: /Your examples/, level: 1 }).waitFor();
  await page.getByRole("button", { name: "Try shipping example", exact: true }).click();
  assert.match(await page.locator(".home-example-result strong").textContent(), /Shipping/);
  assert.equal(await page.locator(".home-price-card").count(), 3);
  await page.screenshot({ path: "test-results/homepage-desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "test-results/homepage-mobile.png", fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, "Homepage overflows on mobile");
  await page.setViewportSize({ width: 1440, height: 1050 });
  await page.getByRole("link", { name: "Build your first classifier" }).click();
  await page.waitForURL("**/studio");
  await page.locator('input[type="file"]').setInputFiles({
    name: "twenty-one-samples.csv", mimeType: "text/csv",
    buffer: Buffer.from(["text,label", ...Array.from({ length: 21 }, (_, i) => `Example ${i},${i % 2 ? "billing" : "shipping"}`)].join("\n")),
  });
  await page.getByRole("alert").filter({ hasText: "21 samples" }).waitFor();
  assert.equal(await page.locator(".mapping-grid").count(), 0);
  await page.getByRole("button", { name: /Support tickets/ }).click();
  await page.getByText("Validated and ready to train").waitFor();
  await page.screenshot({
    path: "test-results/dataset-desktop.png",
    fullPage: true,
  });
  await page.getByRole("button", { name: "Continue to training" }).click();
  await page.getByRole("button", { name: "Train classifier" }).click();
  await page.getByText("Ready for predictions").waitFor({ timeout: 60000 });
  await page.locator("#prediction-text").fill("Please send my invoice.");
  await page
    .getByRole("button", { name: "Classify text", exact: true })
    .click();
  await page.locator(".prediction-result").waitFor({ timeout: 90000 });
  assert.equal(await page.locator(".score-row").count(), 3);
  await page.screenshot({
    path: "test-results/results-desktop.png",
    fullPage: true,
  });
  const downloaded = page.waitForEvent("download", { timeout: 180000 });
  await page.getByRole("link", { name: "Download Python bundle" }).click();
  const download = await downloaded;
  assert.match(download.suggestedFilename(), /-python\.zip$/);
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
