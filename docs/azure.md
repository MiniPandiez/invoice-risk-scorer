# Deploying to Microsoft Azure

**Status:** this is a deployment guide. The service is not currently deployed to Azure.
CI does build the same container image and smoke-tests the API on every push.

Azure Container Apps can build the `Dockerfile` in this repository and run it.

```bash
az login
az extension add --name containerapp --upgrade
az containerapp up \
  --name invoice-risk-scorer \
  --resource-group invoice-risk-rg \
  --location canadacentral \
  --source . \
  --ingress external \
  --target-port 8000
```

Delete everything afterwards to avoid charges:

```bash
az group delete --name invoice-risk-rg
```

## Before using this with real data

- Add authentication. `/score` is open to anyone who can reach it.
- Move the database to a managed service such as Azure SQL, with secrets in Key Vault.
- Train in a separate pipeline and version the model, instead of training at image build time.
- Add monitoring for input drift and prediction quality.
