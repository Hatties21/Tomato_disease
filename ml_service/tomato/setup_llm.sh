#!/bin/bash

# Setup script for LLM-based Dynamic Recommendations
# This script helps you quickly set up LLM integration

echo "=========================================="
echo "🚀 LLM Recommendations Setup"
echo "=========================================="
echo ""

# Check if virtual environment is activated
if [ -z "$VIRTUAL_ENV" ]; then
    echo "⚠️  Warning: Virtual environment not activated"
    echo "Please run: source venv/Scripts/activate (Windows) or source venv/bin/activate (Linux/Mac)"
    echo ""
fi

# Ask user to choose provider
echo "Choose LLM Provider:"
echo "1) OpenAI GPT-4o (Best quality, $0.01-0.02/request)"
echo "2) Anthropic Claude 3.5 Sonnet (Excellent reasoning, $0.015-0.025/request)"
echo "3) Google Gemini 2.0 Flash (Cheapest, FREE tier, $0.001-0.003/request)"
echo ""
read -p "Enter choice (1-3): " choice

case $choice in
    1)
        PROVIDER="openai"
        PACKAGE="openai"
        MODEL="gpt-4o"
        echo ""
        echo "📦 Installing OpenAI..."
        pip install openai
        echo ""
        read -p "Enter your OpenAI API key (sk-proj-...): " API_KEY
        ENV_VAR="OPENAI_API_KEY"
        ;;
    2)
        PROVIDER="anthropic"
        PACKAGE="anthropic"
        MODEL="claude-3-5-sonnet-20241022"
        echo ""
        echo "📦 Installing Anthropic..."
        pip install anthropic
        echo ""
        read -p "Enter your Anthropic API key (sk-ant-...): " API_KEY
        ENV_VAR="ANTHROPIC_API_KEY"
        ;;
    3)
        PROVIDER="google"
        PACKAGE="google-generativeai"
        MODEL="gemini-2.0-flash-exp"
        echo ""
        echo "📦 Installing Google Generative AI..."
        pip install google-generativeai
        echo ""
        read -p "Enter your Google API key (AIza...): " API_KEY
        ENV_VAR="GOOGLE_API_KEY"
        ;;
    *)
        echo "❌ Invalid choice"
        exit 1
        ;;
esac

# Create or update .env file
echo ""
echo "📝 Creating .env file..."

if [ -f .env ]; then
    echo "⚠️  .env file already exists. Backing up to .env.backup"
    cp .env .env.backup
fi

cat > .env << EOF
# LLM Configuration
USE_LLM_RECOMMENDATIONS=true
LLM_PROVIDER=$PROVIDER
LLM_MODEL=$MODEL
$ENV_VAR=$API_KEY

# ML Service Configuration
ML_SERVICE_HOST=0.0.0.0
ML_SERVICE_PORT=7000
EOF

echo "✅ .env file created"
echo ""

# Test the setup
echo "🧪 Testing LLM connection..."
python << PYTHON_TEST
import os
from dotenv import load_dotenv

load_dotenv()

try:
    from llm_recommendation_engine import LLMRecommendationEngine
    
    engine = LLMRecommendationEngine(provider="$PROVIDER")
    print("✅ LLM engine initialized successfully!")
    print(f"   Provider: $PROVIDER")
    print(f"   Model: $MODEL")
    
except Exception as e:
    print(f"❌ Error: {e}")
    print("Please check your API key and try again")
    exit(1)
PYTHON_TEST

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✅ Setup Complete!"
    echo "=========================================="
    echo ""
    echo "Next steps:"
    echo "1. Restart ML service: python server.py"
    echo "2. Test with: cd ../../backend && node test_diagnose.js"
    echo "3. Check for dynamic recommendations in output"
    echo ""
    echo "📊 Estimated cost: \$0.001-0.02 per diagnosis"
    echo "📚 See DYNAMIC_RECOMMENDATIONS_GUIDE.md for details"
else
    echo ""
    echo "❌ Setup failed. Please check errors above."
    exit 1
fi
