#!/bin/bash

# Deploy script for Azure App Service

echo "Python version:"
python --version

echo "Installing requirements..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo "Requirements installed successfully!"
echo "Starting application..."
