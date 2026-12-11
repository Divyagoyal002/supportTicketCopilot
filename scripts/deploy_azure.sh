#!/usr/bin/env bash
set -euo pipefail

if ! command -v az >/dev/null 2>&1; then
  echo "Azure CLI is required. Install it and run 'az login' first." >&2
  exit 1
fi

if ! az account show --output none; then
  echo "No active Azure login. Run 'az login' and select the intended subscription." >&2
  exit 1
fi

app_name="${AZURE_CONTAINER_APP_NAME:-support-ticket-copilot}"
resource_group="${AZURE_RESOURCE_GROUP:-rg-support-ticket-copilot}"
location="${AZURE_LOCATION:-centralindia}"
environment="${AZURE_CONTAINER_APPS_ENVIRONMENT:-support-ticket-copilot-env}"

az extension add --name containerapp --upgrade --only-show-errors
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait

az containerapp up \
  --name "$app_name" \
  --resource-group "$resource_group" \
  --location "$location" \
  --environment "$environment" \
  --source . \
  --ingress external

hostname="$(az containerapp show \
  --name "$app_name" \
  --resource-group "$resource_group" \
  --query properties.configuration.ingress.fqdn \
  --output tsv)"
registry_server="$(az containerapp show \
  --name "$app_name" \
  --resource-group "$resource_group" \
  --query 'properties.configuration.registries[0].server' \
  --output tsv)"

printf 'Azure Container App URL: https://%s\n' "$hostname"
if [[ -n "$registry_server" && "$registry_server" != "None" ]]; then
  printf 'GitHub Actions ACR_NAME: %s\n' "${registry_server%%.*}"
else
  printf '%s\n' "Set ACR_NAME to the name of the Azure Container Registry used by this app."
fi
printf '%s\n' \
  "Next, add the Azure OpenAI secrets and deployment settings in the Container App's Environment variables and secrets page."
