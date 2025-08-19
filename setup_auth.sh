#!/bin/bash

echo "🔐 Gemma-2-2b Authentication Setup"
echo "=================================="
echo ""
echo "To use this program, you need:"
echo "1. A Hugging Face account (free)"
echo "2. Accept the Gemma license"
echo "3. Generate an access token"
echo ""
echo "Steps:"
echo "1. Visit: https://huggingface.co/join (if you don't have an account)"
echo "2. Accept the license: https://huggingface.co/google/gemma-2-2b"
echo "3. Generate token: https://huggingface.co/settings/tokens"
echo "4. Export your token:"
echo "   export HF_TOKEN=your_token_here"
echo ""
echo "Then run: cargo run"
echo ""

# Check if token is already set
if [ -z "$HF_TOKEN" ]; then
    echo "❌ HF_TOKEN not found in environment"
    echo "Please set it with: export HF_TOKEN=your_token_here"
else
    echo "✅ HF_TOKEN is set"
    echo "You can now run: cargo run"
fi