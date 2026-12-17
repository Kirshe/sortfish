// Run against a local server: npm run test:e2e
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { resolve } from "node:path";
import { mkdir } from "node:fs/promises";
import { chromium } from "playwright";
import { createBrowserAccount } from "./accounts.mjs";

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
  await page.getByRole("heading", { name: /Text and image classifiers/, level: 1 }).waitFor();
  assert.match(await page.title(), /sortfish/);
  await page.getByRole("button", { name: "Try shipping example", exact: true }).click();
  assert.match(await page.locator(".home-example-result strong").textContent(), /Shipping/);
  assert.equal(await page.locator('.home-example-photo').count(), 0);
  assert.equal(await page.locator(".home-price-card").count(), 3);
  await page.screenshot({ path: "test-results/homepage-desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "test-results/homepage-mobile.png", fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, "Homepage overflows on mobile");
  await page.getByRole("button", { name: /Sort photos by what they show/ }).press("Enter");
  assert.equal(await page.getByRole("button", { name: "Fish photos", exact: true }).evaluate(button => button === document.activeElement), true);
  await page.getByRole("button", { name: "Try clownfish example", exact: true }).click();
  await page.getByRole("img", { name: "A striped clownfish", exact: true }).evaluate(image => image.decode());
  assert.match(await page.locator(".home-example-result strong").textContent(), /Clownfish/);
  assert.equal(await page.getByRole("link", { name: "CC BY-SA 3.0", exact: true }).getAttribute("href"), "https://creativecommons.org/licenses/by-sa/3.0/");
  await page.screenshot({ path: "test-results/homepage-image-demo-mobile.png", fullPage: true });
  await page.setViewportSize({ width: 1440, height: 1050 });
  await page.getByRole("link", { name: "Build your first classifier" }).click();
  await page.waitForURL("**/studio");
  const account = await createBrowserAccount(page);
  // The tutorial creates a dataset and trains a new classifier through the normal flow.
  const startingRuns = (await (await page.request.get(`${baseURL}/api/workspace`)).json()).runs.length;
  await page.locator('.tutorial-welcome').waitFor();
  await page.screenshot({ path: 'test-results/tutorial-welcome-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: 'test-results/tutorial-welcome-mobile.png', fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, 'Tutorial welcome overflows on mobile');
  await page.setViewportSize({ width: 1440, height: 1050 });
  for (const type of ['image', 'text']) {
    if (type === 'text') await page.getByRole('button', { name: 'Training tutorial', exact: true }).click();
    await page.getByRole('button', { name: type === 'image' ? 'Start image tutorial' : 'Start text tutorial' }).click();
    await page.getByRole('heading', { name: 'Review and validate your examples.', exact: true }).waitFor();
    const beforeTraining = (await (await page.request.get(`${baseURL}/api/workspace`)).json()).runs;
    assert.equal(beforeTraining.length, startingRuns + (type === 'text' ? 1 : 0));
    if (type === 'image') assert.equal(await page.locator('.image-example img[src^="/api/"]').count(), 16);
    await page.getByRole('button', { name: 'Validate example dataset', exact: true }).click();
    await page.getByText('Validated and ready to train').waitFor();
    await page.getByRole('button', { name: 'Continue tutorial', exact: false }).click();
    await page.getByRole('button', { name: 'Train classifier', exact: true }).click();
    await page.getByRole('heading', { name: 'Check how well it learned.', exact: true }).waitFor({ timeout: 120000 });
    const trainedId = await page.locator('.developer-panel input[readonly]').inputValue();
    assert.ok(!['fish-images', 'fish-text', 'example-classifier'].includes(trainedId));
    await page.getByRole('button', { name: 'Try your classifier', exact: false }).click();
    if (type === 'image') {
      await page.getByRole('button', { name: 'Use clownfish sample', exact: true }).click();
      await page.getByText('Selected: clownfish-sample.jpg', { exact: true }).waitFor();
      await page.getByRole('button', { name: 'Classify images', exact: true }).click();
    } else {
      await page.getByRole('button', { name: 'Use sample text', exact: true }).click();
      await page.getByRole('button', { name: 'Classify text', exact: true }).click();
    }
    await page.locator('.prediction-result').waitFor({ timeout: 90000 });
    assert.equal(await page.locator('.prediction-label strong').textContent(), type === 'image' ? 'clownfish' : 'feeding');
    await page.getByRole('heading', { name: 'You trained and tried your first classifier.', exact: true }).waitFor();
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: `test-results/tutorial-${type}-mobile.png`, fullPage: true });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, 'Tutorial results overflow on mobile');
    await page.setViewportSize({ width: 1440, height: 1050 });
    await page.getByRole('button', { name: 'Build with your own data', exact: true }).click();
    assert.equal(await page.locator('.tutorial-guide').count(), 0);
    assert.equal(await page.locator('#project-name').inputValue(), '');
    assert.equal(await page.locator('.tutorial-welcome').count(), 0);
  }
  await page.getByRole('button', { name: /Your classifiers/ }).click();
  assert.equal(await page.locator('.model-card').filter({ hasText: 'Fish types' }).count(), 1);
  assert.equal(await page.locator('.model-card').filter({ hasText: 'Fish care messages' }).count(), 1);
  await page.getByRole('button', { name: 'New classifier', exact: true }).click();

  await page.getByRole("button", { name: "Import file", exact: true }).click();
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
  await page.setViewportSize({ width: 1440, height: 1050 });
  await page.getByRole("button", { name: "Image classification", exact: true }).click();
  await page.locator(".image-dataset-panel").waitFor();
  await page.locator("#project-name").fill("Browser image sorting");
  await page.getByRole("textbox", { name: "Label 1 name", exact: true }).fill("Red");
  await page.getByRole("textbox", { name: "Label 2 name", exact: true }).fill("Blue");
  const pictures = await page.evaluate(() => Array.from({ length: 10 }, (_, i) => {
    const canvas = document.createElement("canvas"); canvas.width = 280 + i; canvas.height = 240;
    const context = canvas.getContext("2d"); context.fillStyle = i < 5 ? `rgb(${190+i},30,20)` : `rgb(20,30,${190+i})`;
    context.fillRect(0, 0, canvas.width, canvas.height); context.fillStyle = "#10cc30"; context.fillRect(30+i,40,50,50);
    return canvas.toDataURL("image/png").split(",")[1];
  }));
  for (let label = 0; label < 2; label++) {
    await page.locator('.image-label-card input[type="file"]').nth(label).setInputFiles(pictures.slice(label*5,label*5+5).map((data, i) => ({ name: `photo-${label}-${i}.png`, mimeType: "image/png", buffer: Buffer.from(data, "base64") })));
  }
  await page.getByRole("button", { name: "Validate image dataset", exact: true }).click();
  await page.getByText("Validated and ready to train").waitFor();
  await page.locator('.image-example img[src^="/api/"]').first().waitFor();
  assert.equal(await page.locator('.image-example img[src^="/api/"]').count(), 10);
  await page.screenshot({ path: "test-results/images-desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "test-results/images-mobile.png", fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, "Image uploads overflow on mobile");
  await page.getByRole("button", { name: "Continue to training", exact: true }).click();
  await page.getByRole("button", { name: "Train classifier", exact: true }).click();
  await page.getByRole("region", { name: "Image playground", exact: true }).waitFor({ timeout: 120000 });
  await page.locator('.playground-panel input[type="file"]').setInputFiles({ name: "new.png", mimeType: "image/png", buffer: Buffer.from(pictures[0], "base64") });
  await page.getByRole("button", { name: "Classify images", exact: true }).click();
  await page.locator(".prediction-result").waitFor({ timeout: 60000 });
  assert.equal(await page.locator("#prediction-text").count(), 0);
  assert.match(await page.locator(".developer-panel").textContent(), /images=@image.jpg/);
  await page.screenshot({ path: "test-results/image-results-mobile.png", fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, "Image results overflow on mobile");
  await page.getByRole("button", { name: "ONNX bundle", exact: true }).click();
  const imageDownload = page.waitForEvent("download", { timeout: 180000 });
  await page.getByRole("link", { name: "Download ONNX bundle", exact: true }).click();
  assert.match((await imageDownload).suggestedFilename(), /-onnx.zip$/);

  // Both input types now expose the same manual/import choices.
  await page.getByRole("button", { name: "New classifier", exact: true }).click();
  await page.setViewportSize({ width: 1440, height: 1050 });
  assert.equal(await page.locator(".class-card").count(), 2);
  assert.equal(await page.locator(".text-example").count(), 0, "New classifier retained old drafts");
  await page.locator("#project-name").fill("Browser manual text");
  await page.getByRole("textbox", { name: "Label 1 name", exact: true }).fill("billing");
  await page.getByRole("textbox", { name: "Label 2 name", exact: true }).fill("shipping");
  const manual = [
    ["billing", "Please send an invoice for my purchase."], ["billing", "The invoice has the wrong billing address."],
    ["billing", "Why was my payment charged twice?"], ["billing", "I need a receipt for this payment."],
    ["shipping", "Where is my parcel being shipped?"], ["shipping", "My delivery has not arrived yet."],
    ["shipping", "Can I change the delivery address?"], ["shipping", "Please share the parcel tracking number."],
  ];
  for (const [index, [label, text]] of manual.entries()) {
    await page.getByRole("button", { name: `Add text sample for ${label}`, exact: true }).click();
    await page.getByRole("textbox", { name: `Text sample ${index + 1}`, exact: true }).fill(text);
  }
  await page.getByRole("button", { name: "Validate text dataset", exact: true }).click();
  await page.getByText("Validated and ready to train").waitFor();
  assert.equal(await page.locator(".mapping-grid").count(), 0);
  await page.screenshot({ path: "test-results/manual-text-desktop.png", fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: "test-results/manual-text-mobile.png", fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, "Manual text overflows on mobile");
  await page.getByRole("button", { name: "Continue to training", exact: true }).click();
  await page.locator(".training-summary").waitFor();
  await page.locator(".steps .step").nth(0).click();
  assert.equal(await page.getByRole("textbox", { name: "Text sample 1", exact: true }).inputValue(), manual[0][1], "Returning from training lost the draft");
  await page.getByRole("button", { name: "Continue to training", exact: true }).click();
  await page.getByRole("button", { name: "Train classifier", exact: true }).click();
  await page.getByText("Ready for predictions").waitFor({ timeout: 120000 });
  await page.locator("#prediction-text").fill("Please send an invoice.");
  await page.getByRole("button", { name: "Classify text", exact: true }).click();
  await page.locator(".prediction-result").waitFor();
  assert.equal(await page.locator(".score-row").count(), 2);

  await page.getByRole("button", { name: "New classifier", exact: true }).click();
  await page.getByRole("button", { name: "Image classification", exact: true }).click();
  await page.getByRole("button", { name: "Import file", exact: true }).click();
  await page.locator("#project-name").fill("Browser ZIP images");
  await page.getByLabel("Upload ZIP file", { exact: true }).setInputFiles({ name: "broken.zip", mimeType: "application/zip", buffer: Buffer.from("not an archive") });
  await page.getByRole("button", { name: "Validate ZIP dataset", exact: true }).click();
  await page.getByRole("alert").filter({ hasText: "corrupt" }).waitFor();
  const zipProgram = `import base64,csv,io,json,sys,zipfile
images=json.loads(sys.argv[1]); output=io.BytesIO(); manifest=io.StringIO(); writer=csv.writer(manifest); writer.writerow(['filename','label'])
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
 for i,image in enumerate(images):
  filename='images/photo-'+str(i)+'.png'; archive.writestr('photos/'+filename,base64.b64decode(image)); writer.writerow([filename,'Red' if i<5 else 'Blue'])
 archive.writestr('photos/labels.csv',manifest.getvalue())
print(base64.b64encode(output.getvalue()).decode())`;
  const zipped = spawnSync(process.env.EASY_CLASSIFIERS_PYTHON || resolve("../.venv/bin/python"), ["-c", zipProgram, JSON.stringify(pictures)], { encoding: "utf8" });
  assert.equal(zipped.status, 0, zipped.stderr);
  await page.getByLabel("Upload ZIP file", { exact: true }).setInputFiles({ name: "photos.zip", mimeType: "application/zip", buffer: Buffer.from(zipped.stdout.trim(), "base64") });
  await page.getByRole("button", { name: "Validate ZIP dataset", exact: true }).click();
  await page.getByText("Validated and ready to train").waitFor();
  assert.equal(await page.locator('.image-example img[src^="/api/"]').count(), 10);
  await page.screenshot({ path: "test-results/zip-images-mobile.png", fullPage: true });
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false, "ZIP import overflows on mobile");
  await page.setViewportSize({ width: 1440, height: 1050 });
  await page.screenshot({ path: "test-results/zip-images-desktop.png", fullPage: true });
  await page.getByRole("button", { name: "Continue to training", exact: true }).click();
  await page.getByRole("button", { name: "Train classifier", exact: true }).click();
  await page.getByRole("region", { name: "Image playground", exact: true }).waitFor({ timeout: 120000 });
  await page.locator('.playground-panel input[type="file"]').setInputFiles({ name: "new.png", mimeType: "image/png", buffer: Buffer.from(pictures[0], "base64") });
  await page.getByRole("button", { name: "Classify images", exact: true }).click();
  await page.locator(".prediction-result").waitFor({ timeout: 60000 });
  assert.equal(await page.locator(".score-row").count(), 2);

  await page.getByRole("button", { name: "Sign out", exact: true }).click();
  await page.getByRole("heading", { name: "Welcome back.", exact: true }).waitFor();
  await page.getByLabel("Email", { exact: true }).fill(account.email);
  await page.getByLabel("Password", { exact: true }).fill(account.password);
  await page.getByRole("button", { name: "Sign in", exact: true }).click();
  await page.locator(".text-dataset-panel").waitFor();
  await page.getByRole("button", { name: /Your classifiers/ }).click();
  await page.locator(".model-card").filter({ hasText: "Support ticket routing" }).first().waitFor();

  assert.deepEqual(errors, [], "Browser reported JavaScript errors");
  console.log(
    "Passed: account signup, sign out and sign in, optional image/text training tutorials, manual text and images, CSV and ZIP imports, validation retries, draft retention, training, prediction, exports, and mobile layout.",
  );
} finally {
  await browser.close();
}
