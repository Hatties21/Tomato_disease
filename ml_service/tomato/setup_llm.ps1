# Setup script for LLM-based Dynamic Recommendations (PowerShell)
# This script helps you quickly set up LLM integration on Windows

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "🚀 LLM Recommendations Setup" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# Check if virtual environment is activated
if (-not $env:VIRTUAL_ENV) {
    Write-Host "⚠️  Warning: Virtual environment not activated" -ForegroundColor Yellow
    Write-Host "Please run: venv\Scripts\activate" -ForegroundColor Yellow
    Write-Host ""
}

# Ask user to choose provider
Write-Host "Choose LLM Provider:" -ForegroundColor Green
Write-Host "1) OpenAI GPT-4o (Best quality, `$0.01-0.02/request)"
Write-Host "2) Anthropic Claude 3.5 Sonnet (Excellent reasoning, `$0.015-0.025/request)"
Write-Host "3) Google Gemini 2.0 Flash (Cheapest, FREE tier, `$0.001-0.003/request)"
Write-Host ""
$choice = Read-Host "Enter choice (1-3)"

switch ($choice) {
    "1" {
        $PROVIDER = "openai"
        $PACKAGE = "openai"
        $MODEL = "gpt-4o"
        Write-Host ""
        Write-Host "📦 Installing OpenAI..." -ForegroundColor Yellow
        pip install openai
        Write-Host ""
        $API_KEY = Read-Host "Enter your OpenAI API key (sk-proj-...)"
        $ENV_VAR = "OPENAI_API_KEY"
    }
    "2" {
        $PROVIDER = "anthropic"
        $PACKAGE = "anthropic"
        $MODEL = "claude-3-5-sonnet-20241022"
        Write-Host ""
        Write-Host "📦 Installing Anthropic..." -ForegroundColor Yellow
        pip install anthropic
        Write-Host ""
        $API_KEY = Read-Host "Enter your Anthropic API key (sk-ant-...)"
        $ENV_VAR = "ANTHROPIC_API_KEY"
    }
    "3" {
        $PROVIDER = "google"
        $PACKAGE = "google-generativeai"
        $MODEL = "gemini-2.0-flash-exp"
        Write-Host ""
        Write-Host "📦 Installing Google Generative AI..." -ForegroundColor Yellow
        pip install google-generativeai
        Write-Host ""
        $API_KEY = Read-Host "Enter your Google API key (AIza...)"
        $ENV_VAR = "GOOGLE_API_KEY"
    }
    default {
        Write-Host "❌ Invalid choice" -ForegroundColor Red
        exit 1
    }
}

# Create or update .env file
Write-Host ""
Write-Host "📝 Creating .env file..." -ForegroundColor Yellow

if (Test-Path .env) {
    Write-Host "⚠️  .env file already exists. Backing up to .env.backup" -ForegroundColor Yellow
    Copy-Item .env .env.backup
}

$envContent = @"
# LLM Configuration
USE_LLM_RECOMMENDATIONS=true
LLM_PROVIDER=$PROVIDER
LLM_MODEL=$MODEL
$ENV_VAR=$API_KEY

# ML Service Configuration
ML_SERVICE_HOST=0.0.0.0
ML_SERVICE_PORT=7000
"@

Set-Content -Path .env -Value $envContent

Write-Host "✅ .env file created" -ForegroundColor Green
Write-Host ""

# Test the setup
Write-Host "🧪 Testing LLM connection..." -ForegroundColor Yellow

$testScript = @"
import os
from dotenv import load_dotenv

load_dotenv()

try:
    from llm_recommendation_engine import LLMRecommendationEngine
    
    engine = LLMRecommendationEngine(provider='$PROVIDER')
    print('✅ LLM engine initialized successfully!')
    print(f'   Provider: $PROVIDER')
    print(f'   Model: $MODEL')
    
except Exception as e:
    print(f'❌ Error: {e}')
    print('Please check your API key and try again')
    exit(1)
"@

$testScript | python

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "==========================================" -ForegroundColor Green
    Write-Host "✅ Setup Complete!" -ForegroundColor Green
    Write-Host "==========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Next steps:" -ForegroundColor Cyan
    Write-Host "1. Restart ML service: python server.py"
    Write-Host "2. Test with: cd ../../backend; node test_diagnose.js"
    Write-Host "3. Check for dynamic recommendations in output"
    Write-Host ""
    Write-Host "📊 Estimated cost: `$0.001-0.02 per diagnosis" -ForegroundColor Yellow
    Write-Host "📚 See DYNAMIC_RECOMMENDATIONS_GUIDE.md for details" -ForegroundColor Yellow
} else {
    Write-Host ""
    Write-Host "❌ Setup failed. Please check errors above." -ForegroundColor Red
    exit 1
}
