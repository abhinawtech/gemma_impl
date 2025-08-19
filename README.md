# Llama Text Generator

A Rust-based text generation application using Meta's Llama models via the Candle ML framework. Supports both CLI and REST API modes for text generation.

## Features

- 🦙 **Llama Model Support**: Works with any Llama model from Hugging Face (Llama-3.2-1B, Llama-2-7B, etc.)
- ⚡ **Incremental Generation**: Efficient KV-cache based token generation
- 🔄 **Dual Modes**: CLI for quick testing, REST API for integration
- 🔐 **HuggingFace Integration**: Automatic model downloading with authentication
- 🧠 **Memory Efficient**: Reset cache per request to prevent memory leaks

## Prerequisites

1. **Rust**: Install from [rustup.rs](https://rustup.rs/)
2. **HuggingFace Token**: Required for Meta Llama models
   - Create account at [huggingface.co](https://huggingface.co/join)
   - Generate token at [settings/tokens](https://huggingface.co/settings/tokens)
   - Accept model license (e.g., [Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B))

## Quick Start

### 1. Clone and Build

```bash
git clone <your-repo>
cd gemma_impl
cargo build --release
```

### 2. Set HuggingFace Token

```bash
export HF_TOKEN="your_token_here"
```

### 3. CLI Mode (Quick Test)

```bash
# Default model (Llama-3.2-1B)
cargo run -- cli -p "The future of AI is" -t 10

# Custom model
cargo run -- cli -m "meta-llama/Llama-2-7b-chat-hf" -p "Hello world" -t 5
```

### 4. Server Mode (REST API)

```bash
# Start server
cargo run -- server -p 3000

# Test API
curl -X POST http://localhost:3000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_tokens": 10}'
```

## Usage

### CLI Mode

```bash
cargo run -- cli [OPTIONS]

Options:
  -p, --prompt <PROMPT>    Text prompt [default: "The future of artificial intelligence is"]
  -t, --tokens <TOKENS>    Number of tokens to generate [default: 10]
  -D, --device <DEVICE>    Device: "cpu" or "cuda" [default: "cpu"]
  -m, --repo <REPO>        HuggingFace model repo [default: "meta-llama/Llama-3.2-1B"]
```

**Examples:**

```bash
# Basic generation
cargo run -- cli -p "Once upon a time" -t 20

# Use different model
cargo run -- cli -m "meta-llama/Llama-3.2-3B" -p "Explain quantum computing" -t 50

# GPU acceleration (if available)
cargo run -- cli -D cuda -p "Hello" -t 5
```

### Server Mode

```bash
cargo run -- server [OPTIONS]

Options:
  -p, --port <PORT>        Port to bind [default: 3000]
  -D, --device <DEVICE>    Device: "cpu" or "cuda" [default: "cpu"]
  -m, --repo <REPO>        HuggingFace model repo [default: "meta-llama/Llama-3.2-1B"]
```

**API Endpoints:**

#### Health Check
```bash
curl http://localhost:3000/health
```

Response:
```json
{
  "status": "healthy",
  "model": "meta-llama/Llama-3.2-1B",
  "device": "Cpu"
}
```

#### Text Generation
```bash
curl -X POST http://localhost:3000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "The future of AI is",
    "max_tokens": 20
  }'
```

Response:
```json
{
  "generated_text": " bright and promising. With advancements in machine learning",
  "prompt": "The future of AI is",
  "tokens_generated": 10
}
```

## Supported Models

Works with any Llama-based model from HuggingFace:

- `meta-llama/Llama-3.2-1B` (default, fastest)
- `meta-llama/Llama-3.2-3B`
- `meta-llama/Llama-3.2-1B-Instruct`
- `meta-llama/Llama-2-7b-chat-hf`
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0`

## Configuration

### Environment Variables

```bash
export HF_TOKEN="your_huggingface_token"
```

### Performance Notes

- **CPU**: Expect 1-2 tokens/second for 1B models
- **GPU**: 10-50x faster with CUDA (if available)
- **Memory**: ~4GB RAM for 1B models, ~8GB for 3B models

## Development

### Project Structure

```
src/
├── main.rs           # Main application logic
├── models/           # Model implementations
└── utils/            # Helper functions

Cargo.toml            # Dependencies
README.md            # This file
```

### Dependencies

- `candle-core`: ML tensor operations
- `candle-transformers`: Pre-built model architectures
- `axum`: Web framework for REST API
- `tokio`: Async runtime
- `hf-hub`: HuggingFace model downloading

### Building

```bash
# Debug build
cargo build

# Release build (faster inference)
cargo build --release

# Run tests
cargo test
```

## Troubleshooting

### Common Issues

1. **Authentication Error**
   ```
   Error: Please set your Hugging Face token
   ```
   **Solution**: Set `HF_TOKEN` environment variable

2. **Model Not Found**
   ```
   Error: Failed to download config.json
   ```
   **Solution**: Check model name and ensure you have access

3. **Out of Memory**
   ```
   Error: Failed to allocate tensor
   ```
   **Solution**: Try smaller model or reduce batch size

4. **Slow Generation**
   - **CPU**: Normal for large models, try smaller models
   - **GPU**: Ensure CUDA is properly installed

### Debug Mode

Add logging for troubleshooting:

```bash
RUST_LOG=debug cargo run -- cli -p "test" -t 5
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make changes and test
4. Submit a pull request

## License

[Your License Here]

## Acknowledgments

- [Candle](https://github.com/huggingface/candle) - Rust ML framework
- [Meta](https://llama.meta.com/) - Llama models
- [HuggingFace](https://huggingface.co/) - Model hosting and transformers