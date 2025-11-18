# Manual deployment script for ReadRover Chat Service
Write-Host "Creating deployment package..." -ForegroundColor Cyan

# Create temp directory
$deployDir = "manual_deploy_temp"
if (Test-Path $deployDir) { Remove-Item -Recurse -Force $deployDir }
New-Item -ItemType Directory -Path $deployDir | Out-Null

# Copy essential files
Write-Host "Copying application files..." -ForegroundColor Yellow
Copy-Item "main.py" $deployDir
Copy-Item "app.py" $deployDir
Copy-Item "requirements-deployment.txt" $deployDir
Copy-Item "websocket_test.html" $deployDir -ErrorAction SilentlyContinue

# Copy source directory
Copy-Item -Recurse "src" $deployDir

# Create ZIP
Write-Host "Creating ZIP file..." -ForegroundColor Yellow
$zipPath = "readrover-manual-deploy.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath }
Compress-Archive -Path "$deployDir\*" -DestinationPath $zipPath

# Clean up temp directory
Remove-Item -Recurse -Force $deployDir

Write-Host "Package created: $zipPath" -ForegroundColor Green
Write-Host ""
Write-Host "Deploying to Azure..." -ForegroundColor Cyan

# Deploy using Azure CLI
az webapp deployment source config-zip `
    --resource-group "BookReservationAi_rg" `
    --name "app-readrover-chatbot-hsc7bqb5eka7audx" `
    --src $zipPath

Write-Host ""
Write-Host "Restarting app..." -ForegroundColor Cyan
az webapp restart `
    --resource-group "BookReservationAi_rg" `
    --name "app-readrover-chatbot-hsc7bqb5eka7audx"

Write-Host ""
Write-Host "Deployment complete!" -ForegroundColor Green
Write-Host "App URL: https://app-readrover-chatbot-hsc7bqb5eka7audx.centralindia-01.azurewebsites.net" -ForegroundColor Cyan

# Clean up
Remove-Item $zipPath
