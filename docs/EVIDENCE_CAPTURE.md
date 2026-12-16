# Support Ticket Copilot: evidence capture checklist

Capture these before deleting Azure resources. Screenshots are intended to show the app and
deployment working; they are not a substitute for the README or evaluation reports. Save sanitized
images under `docs/evidence/` using the filenames below. Do not capture Azure secret values, API
keys, `.env` contents, personal customer data, or credential forms.

## Screenshots to save

| Filename | Where to go | What the image should show |
|---|---|---|
| `01-copilot-home.png` | Open the Azure Container Apps URL from the README. | The Support Ticket Copilot page loaded, with its title and ticket form visible. |
| `02-copilot-triage-and-reply.png` | On the same page, submit the safe sample ticket below. | The result panel shows category, urgency, language, suggested reply, and at least one KB citation. Keep the whole result visible. |
| `03-live-health.png` | Open the app URL followed by `/health`. | The JSON health response showing the service is healthy and the configured model backend. |
| `04-api-docs.png` | Open the app URL followed by `/docs`. | The interactive API documentation with the `/triage` and `/reply` endpoints visible. |
| `05-github-ci-success.png` | GitHub repository → **Actions** → latest successful CI workflow run. | Green success status, workflow name, branch, and commit SHA. |
| `06-github-cd-success.png` | GitHub repository → **Actions** → latest successful Azure deployment workflow run. | Green success status and completed deployment/smoke-check steps, plus branch and commit SHA. |
| `07-azure-container-app-overview.png` | Azure Portal → **Container Apps** → `support-ticket-copilot` → **Overview**. | App name, Running status, region, and public application URL. Do not open the Secrets or Environment variables view. |
| `08-azure-resource-inventory.png` | Azure Portal → **All resources**, filtered to the subscription; include every relevant resource group if needed. | The resource names, types, resource groups, and regions for the cleanup review. This is an inventory only—do not delete from this screen. |

Use this synthetic sample in the UI for screenshot 02:

- Subject: `Invoice PDF missing`
- Message: `I paid for my subscription but cannot download the invoice PDF. How can I find it?`
- Customer plan: `Standard`

The exact generated wording may vary. The important evidence is that triage is returned, the reply
is grounded with a KB article citation, and the page does not show customer PII. If the live service
escalates this example or reports a provider/configuration error, capture that honestly and note it
instead of retrying with real customer data.

## How to capture on macOS

1. Open one target page at a time and resize the browser so the important content is readable.
2. Hide unrelated tabs and notifications. For app screenshots, use the browser page only; for Azure
   and GitHub, keep the resource/run name and status visible.
3. Press **Command-Shift-4** and drag around the relevant browser content, or use **Command-Shift-5**
   to select a window or area. Save the PNG in `docs/evidence/` with the filename from the table.
4. Open each saved image once and check that text is legible and no secret, key, tenant detail, or
   personal data is exposed. Crop or blur unrelated identifiers before sharing.
5. Add only sanitized, necessary screenshots to the handoff. Do not commit screenshots of Azure
   secrets, deployment environment-variable values, or credentials.

## Resource deletion review

Screenshot 08 is evidence for a review, not approval to delete resources. Before cleanup, record the
exact resource name, type, resource group, region, dependencies, and whether either project still
needs it. Include the ACR, both Container Apps, Azure AI Search, Azure OpenAI resource/deployments,
and Databricks resources where present. Verify each candidate in Azure Portal first; a shared Azure
OpenAI resource or search service may still be used by another project. Retain the inventory and
project files after deleting only the resources approved for removal.

## HR Policy Assistant

This repository contains the Support Ticket Copilot only. Capture the HR Policy Assistant screens
from that project's own deployed URL and GitHub/Azure resources, and document them in its own README;
do not reuse Support Ticket Copilot URLs or screenshots as evidence for the HR app.
