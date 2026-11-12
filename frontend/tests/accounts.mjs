import { randomBytes, randomUUID } from "node:crypto";

// Use a fresh disposable account when running a browser workflow locally.
export async function createBrowserAccount(page) {
  const email = `browser-${randomUUID()}@example.com`;
  const password = randomBytes(24).toString("base64url");
  await page.getByRole("button", { name: "Create an account", exact: true }).click();
  await page.getByLabel("Email", { exact: true }).fill(email);
  await page.getByLabel("Password", { exact: true }).fill(password);
  await page.getByRole("button", { name: "Create account", exact: true }).click();
  await page.locator(".text-dataset-panel").waitFor();
  return { email, password };
}
