# Startup Script for RAG Application
# ====================================
# This script helps you start both FastAPI and Streamlit servers

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*69) -ForegroundColor Cyan
Write-Host "  RAG Application Startup" -ForegroundColor Green
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*69) -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment is activated
if ($env:VIRTUAL_ENV) {
    Write-Host "✓ Virtual environment is activated" -ForegroundColor Green
} else {
    Write-Host "⚠ Activating virtual environment..." -ForegroundColor Yellow
    & .\venv\Scripts\Activate.ps1
}

Write-Host ""

# Check if .env file exists and has API key
if (Test-Path ".env") {
    $envContent = Get-Content ".env" -Raw
    if ($envContent -match "GEMINI_API_KEY=your_gemini_api_key_here" -or $envContent -notmatch "GEMINI_API_KEY=") {
        Write-Host "⚠ WARNING: Gemini API key not configured!" -ForegroundColor Red
        Write-Host "  Please edit .env file and add your API key" -ForegroundColor Yellow
        Write-Host ""
    } else {
        Write-Host "✓ API key configured" -ForegroundColor Green
        Write-Host ""
    }
} else {
    Write-Host "⚠ WARNING: .env file not found!" -ForegroundColor Red
    Write-Host "  Creating from template..." -ForegroundColor Yellow
    Copy-Item ".env.example" ".env"
    Write-Host "  Please edit .env file and add your API key" -ForegroundColor Yellow
    Write-Host ""
}

Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*69) -ForegroundColor Cyan
Write-Host "  Choose an option:" -ForegroundColor Yellow
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("="*69) -ForegroundColor Cyan
Write-Host ""
Write-Host "  1. Start FastAPI backend only" -ForegroundColor White
Write-Host "  2. Start Streamlit UI only" -ForegroundColor White
Write-Host "  3. Show instructions for running both" -ForegroundColor White
Write-Host "  4. Run example (main.py)" -ForegroundColor White
Write-Host "  5. Exit" -ForegroundColor White
Write-Host ""

$choice = Read-Host "Enter your choice (1-5)"

switch ($choice) {
    "1" {
        Write-Host ""
        Write-Host "Starting FastAPI backend..." -ForegroundColor Green
        Write-Host "API will be available at: http://localhost:8000" -ForegroundColor Cyan
        Write-Host "API Documentation: http://localhost:8000/docs" -ForegroundColor Cyan
        Write-Host ""
        python rag_app/api.py
    }
    "2" {
        Write-Host ""
        Write-Host "Starting Streamlit UI..." -ForegroundColor Green
        Write-Host "Make sure FastAPI is running in another terminal!" -ForegroundColor Yellow
        Write-Host ""
        streamlit run streamlit_app.py
    }
    "3" {
        Write-Host ""
        Write-Host "=" -NoNewline -ForegroundColor Cyan
        Write-Host ("="*69) -ForegroundColor Cyan
        Write-Host "  To run the complete application:" -ForegroundColor Yellow
        Write-Host "=" -NoNewline -ForegroundColor Cyan
        Write-Host ("="*69) -ForegroundColor Cyan
        Write-Host ""
        Write-Host "Terminal 1 (FastAPI Backend):" -ForegroundColor Green
        Write-Host "  cd c:\Users\INNAKV2\GenAI" -ForegroundColor White
        Write-Host "  .\venv\Scripts\Activate.ps1" -ForegroundColor White
        Write-Host "  python rag_app/api.py" -ForegroundColor White
        Write-Host ""
        Write-Host "Terminal 2 (Streamlit UI):" -ForegroundColor Green
        Write-Host "  cd c:\Users\INNAKV2\GenAI" -ForegroundColor White
        Write-Host "  .\venv\Scripts\Activate.ps1" -ForegroundColor White
        Write-Host "  streamlit run streamlit_app.py" -ForegroundColor White
        Write-Host ""
        Write-Host "=" -NoNewline -ForegroundColor Cyan
        Write-Host ("="*69) -ForegroundColor Cyan
        Write-Host ""
    }
    "4" {
        Write-Host ""
        Write-Host "Running example script..." -ForegroundColor Green
        Write-Host ""
        python main.py
    }
    "5" {
        Write-Host ""
        Write-Host "Goodbye!" -ForegroundColor Green
        Write-Host ""
    }
    default {
        Write-Host ""
        Write-Host "Invalid choice. Please run the script again." -ForegroundColor Red
        Write-Host ""
    }
}
