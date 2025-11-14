# Deployment Fix Summary

## Problem
The application was failing to deploy with the error: `/opt/python/3.11.14/bin/python: No module named uvicorn`

This indicated that the Python dependencies were not properly installed in the deployment environment.

## Root Cause
Azure App Service needs to install Python dependencies during deployment, but:
1. The startup command was trying to run `uvicorn` before dependencies were installed
2. The deployment pipeline wasn't configured to run a post-deployment installation script
3. There was no `.deployment` file to trigger the custom deployment script

## Solutions Implemented

### 1. Created `.deployment` file
- Tells Azure App Service to run a custom deployment script (`deploy.sh`)
- Ensures dependencies are installed before the app starts

### 2. Created `deploy.sh` script
- Installs all Python dependencies from `requirements.txt`
- Runs before the startup command executes
- Verifies Python version and pip installation

### 3. Updated Azure Pipeline (`cicd/azure_pipeline.yml`)
- Added `pip list` step to verify packages during build
- Added `PYTHONPATH` environment variable for proper module resolution
- Added `AzureAppServiceManage` task to start the app after configuration

### 4. Updated `requirements.txt`
- Added `pydantic-settings==2.2.1` for Pydantic v2 compatibility
- All packages are now pinned to specific compatible versions

## How It Works During Deployment

1. **Build Stage**: 
   - Code is checked out
   - Python environment is set up
   - `requirements.txt` is installed (for validation)
   - Packages are listed (for debugging)
   - Code is zipped into an artifact

2. **Deploy Stage**:
   - Artifact is downloaded from build
   - Code is deployed to Azure App Service
   - `.deployment` file is detected
   - `deploy.sh` runs automatically:
     - Installs pip
     - Installs all dependencies from `requirements.txt`
   - App Service starts using the STARTUP_COMMAND
   - Environment variables are set (PYTHONPATH, etc.)
   - App is started

## Environment Variables Required

Make sure these are set in your Azure App Service configuration:
- `AZURE_OPENAI_API_KEY`
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_EMBED_DEPLOYMENT`

These can be set via:
- Azure Portal → App Service → Configuration → Application settings
- Or in the pipeline's `AzureAppServiceSettings` task

## Testing Locally

To simulate the deployment locally:

```bash
# Install dependencies
pip install -r requirements.txt

# Run the app
python main.py

# Or with uvicorn directly
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

## Troubleshooting

If you still see "No module named uvicorn":

1. Check Azure App Service → Log stream to see deployment logs
2. SSH into the app and verify: `python -m pip list`
3. Make sure `requirements.txt` is in the root directory
4. Verify `.deployment` and `deploy.sh` are committed to git
5. Force a redeploy: Deployment Center → Redeploy

## Files Modified

- `requirements.txt` - Added pydantic-settings
- `.deployment` - New file, triggers deploy.sh
- `deploy.sh` - New file, installs dependencies
- `cicd/azure_pipeline.yml` - Updated with deploy steps
- `src/adapters/vector_client.py` - Lazy initialization
- `src/core/config.py` - Optional environment variables, lazy validation
- `src/adapters/azure_openai.py` - Lazy client initialization
