use anyhow::{Error as E, Result};
use axum::{
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{get, post},
    Router,
};
use candle_core::{Device, Tensor, DType, IndexOp};
use candle_nn::VarBuilder;
use serde_json::Value;
// Import only Llama module
use candle_transformers::models::llama as llama_mod;
use llama_mod::{Config as LlamaConfig, Llama, Cache as LlamaCache};
use hf_hub::{api::tokio::{Api, ApiBuilder}, Repo, RepoType};
use serde::{Deserialize, Serialize};
use std::{env, sync::Arc};
use tokio::sync::Mutex;
use tokenizers::Tokenizer;
use tower_http::cors::CorsLayer;
use clap::{Parser, Subcommand};
use std::io::{self, Write};

// Helper to flush stdout so prints appear promptly in async/server contexts
fn flush_stdout() {
    let _ = io::stdout().flush();
}

#[derive(Parser)]
#[command(name = "llama-generator")]
#[command(about = "Generate text using Llama models")]
struct Args {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run in CLI mode (single generation)
    Cli {
        /// The prompt to generate text from
        #[arg(short, long, default_value = "The future of artificial intelligence is")]
        prompt: String,
        
        /// Number of tokens to generate
        #[arg(short, long, default_value = "10")]
        tokens: usize,

        /// Device to run on: "cpu" or "cuda"
        #[arg(short = 'D', long, default_value = "cpu")]
        device: String,

        /// Hugging Face model repo to use (owner/name). Default is meta-llama/Llama-3.2-1B
        #[arg(short = 'm', long, default_value = "meta-llama/Llama-3.2-1B")]
        repo: String,
    },
    /// Run as API server
    Server {
        /// Port to bind to
        #[arg(short, long, default_value = "3000")]
        port: u16,

        /// Device to run on: "cpu" or "cuda"
        #[arg(short = 'D', long, default_value = "cpu")]
        device: String,

        /// Hugging Face model repo to use (owner/name). Default is meta-llama/Llama-3.2-1B
        #[arg(short = 'm', long, default_value = "meta-llama/Llama-3.2-1B")]
        repo: String,
    },
}

// API Request/Response structs
#[derive(Deserialize)]
struct GenerateRequest {
    prompt: String,
    max_tokens: Option<usize>,
}

#[derive(Serialize)]
struct GenerateResponse {
    generated_text: String,
    prompt: String,
    tokens_generated: usize,
}

#[derive(Serialize)]
struct HealthResponse {
    status: String,
    model: String,
    device: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: String,
}

// Application state holds the Llama model and cache
#[derive(Clone)]
struct AppState {
    model: Arc<Mutex<LlamaModel>>,
    tokenizer: Arc<Tokenizer>,
    device: Device,
    model_name: String,
}

// Wrapper for Llama model with its cache
struct LlamaModel {
    model: Llama,
    cache: LlamaCache,
    config: LlamaConfig,
    dtype: DType,
}

impl LlamaModel {
    fn forward(&mut self, input: &Tensor, seq_offset: i64) -> Result<Tensor> {
        self.model.forward(input, seq_offset as usize, &mut self.cache)
            .map_err(|e| anyhow::anyhow!("Llama forward error: {}", e))
    }
    
    fn reset_cache(&mut self, device: &Device) -> Result<()> {
        self.cache = LlamaCache::new(true, self.dtype, &self.config, device)?;
        Ok(())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    
    match args.command {
        Commands::Cli { prompt, tokens, device, repo } => {
            run_cli_mode(prompt, tokens, device, repo).await
        }
        Commands::Server { port, device, repo } => {
            run_server_mode(port, device, repo).await
        }
    }
}

async fn run_cli_mode(prompt: String, tokens: usize, device_str: String, repo: String) -> Result<()> {
    println!("Model text generation - CLI Mode");
    flush_stdout();

    let device = create_device(&device_str)?;
    let (mut model, tokenizer, model_name) = load_model(&device, &repo).await?;
    
    println!("\n🤖 Prompt: \"{}\"", prompt);
    
    println!("🔤 Tokenizing input...");
    flush_stdout();
    let tokens_encoded = tokenizer.encode(prompt.as_str(), true).map_err(E::msg)?;
    let token_ids = tokens_encoded.get_ids().iter().map(|&id| id as u32).collect::<Vec<_>>();
    println!("✅ Input tokenized: {} tokens", token_ids.len());
    flush_stdout();

    println!("🚀 Starting text generation on model: {}...", model_name);
    flush_stdout();
    let generated_text = greedy_decode_incremental(&mut model, &tokenizer, &token_ids, &device, tokens)?;
    
    println!("\n📝 Generated text:");
    println!("==================");
    println!("{}{}", prompt, generated_text);
    println!("==================");
    
    println!("\n🎯 Text generation completed successfully!");
    Ok(())
}

async fn run_server_mode(port: u16, device_str: String, repo: String) -> Result<()> {
    println!("Model text generation - Server Mode");
    flush_stdout();
    
    let device = create_device(&device_str)?;
    let (model, tokenizer, model_name) = load_model(&device, &repo).await?;
    
    let state = AppState {
        model: Arc::new(Mutex::new(model)),
        tokenizer: Arc::new(tokenizer),
        device: device.clone(),
        model_name,
    };
    
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/generate", post(generate_handler))
        .layer(CorsLayer::permissive())
        .with_state(state);
    
    let listener = tokio::net::TcpListener::bind(format!("0.0.0.0:{}", port)).await?;
    println!("🚀 Server running on http://0.0.0.0:{}", port);
    flush_stdout();
    
    axum::serve(listener, app).await?;
    Ok(())
}

// Helper function to create Llama Config from HuggingFace config.json
fn parse_llama_config(config_json: &str) -> Result<LlamaConfig> {
    let config: Value = serde_json::from_str(config_json)?;
    
    // Extract values from the HuggingFace config
    let vocab_size = config["vocab_size"].as_u64().unwrap_or(32000) as usize;
    let hidden_size = config["hidden_size"].as_u64().unwrap_or(2048) as usize;
    let intermediate_size = config["intermediate_size"].as_u64().unwrap_or(5632) as usize;
    let num_hidden_layers = config["num_hidden_layers"].as_u64().unwrap_or(22) as usize;
    let num_attention_heads = config["num_attention_heads"].as_u64().unwrap_or(32) as usize;
    let num_key_value_heads = config.get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(4);
    let rms_norm_eps = config["rms_norm_eps"].as_f64().unwrap_or(1e-5);
    let rope_theta = config.get("rope_theta")
        .and_then(|v| v.as_f64())
        .unwrap_or(10000.0);
    let max_position_embeddings = config.get("max_position_embeddings")
        .and_then(|v| v.as_u64())
        .unwrap_or(2048) as usize;

    Ok(LlamaConfig {
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        rms_norm_eps,
        rope_theta: rope_theta as f32,
        max_position_embeddings,
        bos_token_id: Some(config.get("bos_token_id").and_then(|v| v.as_i64()).unwrap_or(1) as u32),
        eos_token_id: Some(llama_mod::LlamaEosToks::Single(
            config.get("eos_token_id").and_then(|v| v.as_i64()).unwrap_or(2) as u32
        )),
        rope_scaling: None,
        tie_word_embeddings: config.get("tie_word_embeddings").and_then(|v| v.as_bool()).unwrap_or(false),
        use_flash_attn: false,
    })
}

fn create_device(device_str: &str) -> Result<Device> {
    if device_str.to_lowercase() == "cuda" {
        println!("Attempting to use CUDA device...");
        match Device::new_cuda(0) {
            Ok(cuda_device) => {
                println!("✅ Using device: CUDA (device 0)");
                Ok(cuda_device)
            }
            Err(e) => {
                println!("❌ Failed to initialize CUDA: {}, falling back to CPU", e);
                Ok(Device::Cpu)
            }
        }
    } else {
        println!("Using device: CPU");
        Ok(Device::Cpu)
    }
}

async fn load_model(device: &Device, repo_str: &str) -> Result<(LlamaModel, Tokenizer, String)> {
    // Check for HF_TOKEN environment variable
    let _token = env::var("HF_TOKEN").map_err(|_| {
        anyhow::anyhow!(
            "Please set your Hugging Face token as an environment variable:\n\
             export HF_TOKEN=your_token_here\n\n\
             You can get a token from: https://huggingface.co/settings/tokens\n\
             Make sure to accept the model license on Hugging Face"
        )
    })?;

    println!("🔑 Using Hugging Face authentication");
    flush_stdout();

    let api = if let Ok(token) = std::env::var("HF_TOKEN") {
        ApiBuilder::new().with_token(Some(token)).build()?
    } else {
        Api::new()?
    };

    let repo = api.repo(Repo::with_revision(repo_str.to_string(), RepoType::Model, "main".to_string()));

    println!("📥 Downloading tokenizer for {}...", repo_str);
    flush_stdout();
    let tokenizer_filename = repo.get("tokenizer.json").await?;
    let tokenizer = Tokenizer::from_file(tokenizer_filename).map_err(E::msg)?;
    println!("✅ Tokenizer loaded successfully");
    flush_stdout();

    println!("📥 Downloading model config...");
    flush_stdout();
    let config_file = repo.get("config.json").await.map_err(|e| anyhow::anyhow!("Failed to download config.json: {}", e))?;
    let config_content = std::fs::read_to_string(config_file)?;

    // Discover safetensors automatically (all *.safetensors in repo)
    println!("📥 Discovering model weight files for {}...", repo_str);
    flush_stdout();
    let mut safetensors_files = Vec::new();
    // Try common patterns first, but also list files via HF if available
    // Best-effort: try model-*.safetensors and fallback to model.safetensors
    let candidates = vec!["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "model.safetensors"];
    for c in candidates {
        if let Ok(p) = repo.get(c).await {
            safetensors_files.push(p);
        }
    }

    if safetensors_files.is_empty() {
        // If none found above, try fetching a single common filename and fail clearly
        return Err(anyhow::anyhow!("No safetensors weight files found for {}", repo_str));
    }

    // Print sizes for debugging
    for f in &safetensors_files {
        if let Ok(m) = std::fs::metadata(f) {
            println!("📦 {:?} ({} bytes)", f, m.len());
        }
    }
    flush_stdout();

    // Choose dtype
    let chosen_dtype = if matches!(device, Device::Cpu) { DType::F32 } else { DType::F16 };
    println!("⚙️  Using tensor DType: {:?} for device: {:?}", chosen_dtype, device);
    flush_stdout();

    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&safetensors_files, chosen_dtype, device)? };
    println!("✅ VarBuilder created from safetensors");
    flush_stdout();

    // Parse Llama config manually since it doesn't support serde
    let config = parse_llama_config(&config_content)?;
    println!("🔎 Parsed Llama config: vocab_size={}, hidden_size={}, num_layers={}", 
             config.vocab_size, config.hidden_size, config.num_hidden_layers);
    flush_stdout();
    let model = Llama::load(vb, &config)?;
    let cache = LlamaCache::new(true, chosen_dtype, &config, device)?;
    println!("✅ Llama model built successfully");
    flush_stdout();
    Ok((LlamaModel { model, cache, config, dtype: chosen_dtype }, tokenizer, repo_str.to_string()))
}

// API Handlers
async fn health_handler(State(state): State<AppState>) -> Json<HealthResponse> {
    Json(HealthResponse {
        status: "healthy".to_string(),
        model: state.model_name.clone(),
        device: format!("{:?}", state.device),
    })
}

async fn generate_handler(
    State(state): State<AppState>,
    Json(request): Json<GenerateRequest>,
) -> Result<Json<GenerateResponse>, (StatusCode, Json<ErrorResponse>)> {
    let max_tokens = request.max_tokens.unwrap_or(50);
    
    if request.prompt.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse { error: "Prompt cannot be empty".to_string() }),
        ));
    }
    
    if max_tokens > 200 {
        return Err((
            StatusCode::BAD_REQUEST,
            Json(ErrorResponse { error: "max_tokens cannot exceed 200".to_string() }),
        ));
    }
    
    // Tokenize input
    let tokens = state.tokenizer.encode(request.prompt.as_str(), true).map_err(|e| (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(ErrorResponse { error: format!("Tokenization failed: {}", e) }),
    ))?;
    
    let token_ids = tokens.get_ids().iter().map(|&id| id as u32).collect::<Vec<_>>();
    
    // Generate text
    let mut model = state.model.lock().await;
    model.reset_cache(&state.device)
        .map_err(|e| (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse { error: format!("Cache reset failed: {}", e) }),
        ))?;
    
    let generated_text = greedy_decode_incremental(&mut model, &state.tokenizer, &token_ids, &state.device, max_tokens)
        .map_err(|e| (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(ErrorResponse { error: format!("Generation failed: {}", e) }),
        ))?;
    
    Ok(Json(GenerateResponse {
        generated_text: generated_text.clone(),
        prompt: request.prompt,
        tokens_generated: generated_text.split_whitespace().count(),
    }))
}

fn greedy_decode_incremental(
    lm: &mut LlamaModel,
    tokenizer: &Tokenizer,
    input_ids: &[u32],
    device: &Device,
    max_new_tokens: usize,
) -> Result<String> {
    // 1) First pass with the whole prompt at offset 0
    let mut ctx_len = input_ids.len();
    let mut generated = Vec::<u32>::new();

    let input = Tensor::from_vec(input_ids.to_vec(), (1, ctx_len), device)?;
    // forward(prompt, offset = 0)
    let _ = lm.forward(&input, 0)?; // warm up cache with prompt

    for _step in 0..max_new_tokens {
        // 2) Next token: feed ONLY the previous generated token (or the last prompt token on first step)
        let last_tok = if generated.is_empty() {
            *input_ids.last().unwrap()
        } else {
            *generated.last().unwrap()
        };
        let t = Tensor::from_vec(vec![last_tok], (1, 1), device)?;

        // forward(new_token, offset = current ctx length)
        let logits = lm.forward(&t, ctx_len as i64)?;
        ctx_len += 1;

        // logits shape handling - could be [1, vocab] or [1, 1, vocab] 
        let logits_dims = logits.dims();
        let last_logits = if logits_dims.len() == 2 {
            // [batch, vocab] format
            logits.i((0,))?
        } else if logits_dims.len() == 3 {
            // [batch, seq, vocab] format
            logits.i((0, 0))?
        } else {
            return Err(anyhow::anyhow!("Unexpected logits shape: {:?}", logits_dims));
        };
        let next = last_logits.argmax(candle_core::D::Minus1)?;
        let next_id = next.to_scalar::<u32>()?;

        if is_eos_token(tokenizer, next_id) { break; }
        generated.push(next_id);
    }

    let text = tokenizer
        .decode(&generated, true)
        .map_err(|e| anyhow::anyhow!("decode failed: {e}"))?;
    Ok(text)
}

fn generate_text(
    model: &mut LlamaModel,
    tokenizer: &Tokenizer,
    input_ids: &[u32],
    device: &Device,
    max_new_tokens: usize,
) -> Result<String> {
    let mut generated_tokens = input_ids.to_vec();
    let max_seq_len = 128; // Reduced to avoid tensor issues
    
    for step in 0..max_new_tokens {
        if generated_tokens.len() >= max_seq_len {
            println!("\n⚠️  Reached maximum sequence length, stopping generation");
            break;
        }
        
        let input_tensor = Tensor::from_vec(generated_tokens.clone(), (1, generated_tokens.len()), device)?;
        let logits = model.forward(&input_tensor, 0)?;
        let logits_shape = logits.dims();
        if step == 0 {
            println!("🔍 Logits shape: {:?}", logits_shape);
        }
        
        // Handle different logits formats from different models
        let last_logits = if logits_shape.len() == 2 {
            if logits_shape[1] > 50000 {
                // Llama returns [batch_size, vocab_size] directly for the last token
                println!("🔍 Detected vocab_size output format: [{}, {}]", logits_shape[0], logits_shape[1]);
                logits.i((0,))?
            } else {
                // Standard sequence format [batch_size, seq_len, vocab_size] flattened to [batch_size, vocab_size]
                let last_pos = generated_tokens.len() - 1;
                if last_pos >= logits_shape[1] {
                    println!("\n❌ Position {} exceeds logits sequence length {}", last_pos, logits_shape[1]);
                    break;
                }
                logits.i((0, last_pos))?
            }
        } else if logits_shape.len() == 3 {
            // Standard [batch_size, seq_len, vocab_size] format
            let last_pos = generated_tokens.len() - 1;
            logits.i((0, last_pos))?
        } else {
            println!("\n❌ Unexpected logits shape: {:?}", logits_shape);
            break;
        };
        
        let next_token = last_logits.argmax(candle_core::D::Minus1)?;
        let next_token_id = next_token.to_scalar::<u32>()?;
        
        println!("🎯 Step {}: token ID {} -> '{}'", step, next_token_id, tokenizer.decode(&[next_token_id], false).unwrap_or_else(|_| "?".to_string()));
        
        if is_eos_token(tokenizer, next_token_id) {
            println!("\n📄 Hit EOS token, stopping generation");
            break;
        }
        
        generated_tokens.push(next_token_id);
    }
    
    let new_tokens = &generated_tokens[input_ids.len()..];
    let generated_text = tokenizer.decode(new_tokens, true).map_err(|e| anyhow::anyhow!("Failed to decode generated tokens: {}", e))?;
    Ok(generated_text)
}

fn generate_text_simple(
    model: &mut LlamaModel,
    tokenizer: &Tokenizer,
    input_ids: &[u32],
    device: &Device,
    max_new_tokens: usize,
) -> Result<String> {
    let mut generated_tokens = Vec::new();
    let mut current_sequence = input_ids.to_vec();
    
    for step in 0..max_new_tokens {
        let orig_len = current_sequence.len();
        let max_context = 2048usize;
        if current_sequence.len() > max_context {
            let start = current_sequence.len() - max_context;
            current_sequence = current_sequence[start..].to_vec();
            println!("⚠️  Truncated input sequence from {} to {} tokens to fit context", orig_len, current_sequence.len());
            flush_stdout();
        }

        let input_tensor = Tensor::from_vec(current_sequence.clone(), (1, current_sequence.len()), device)?;
        println!("🔍 Step {}: current_sequence.len={} input_tensor.dims={:?}", step, current_sequence.len(), input_tensor.dims());
        flush_stdout();
        
        let logits = model.forward(&input_tensor, 0).map_err(|e| {
            anyhow::anyhow!("Model forward failed at step {}: {}; seq_len={}, batch_dims={:?}", step, e, current_sequence.len(), input_tensor.dims())
        })?;
        
        let seq_len = current_sequence.len();
        if seq_len == 0 { break; }
        
        let logits_dims = logits.dims();
        let last_logits = if logits_dims.len() == 2 && logits_dims[1] == logits_dims[1] {
            // For Llama models that return [batch_size, vocab_size] directly
            if logits_dims[1] > 1000 { // Likely vocab_size dimension
                logits.i((0,))?
            } else {
                logits.i((0, seq_len - 1))?
            }
        } else {
            logits.i((0, seq_len - 1))?
        };
        let next_token = last_logits.argmax(candle_core::D::Minus1)?;
        let next_token_id = next_token.to_scalar::<u32>()?;
        
        if is_eos_token(tokenizer, next_token_id) { break; }
        generated_tokens.push(next_token_id);
        current_sequence.push(next_token_id);
    }
    
    let generated_text = tokenizer.decode(&generated_tokens, true).map_err(|e| anyhow::anyhow!("Failed to decode: {}", e))?;
    Ok(generated_text)
}

fn is_eos_token(tokenizer: &Tokenizer, token_id: u32) -> bool {
    // Common EOS tokens for Gemma
    if let Some(eos_id) = tokenizer.token_to_id("<end_of_turn>") {
        if token_id == eos_id {
            return true;
        }
    }
    if let Some(eos_id) = tokenizer.token_to_id("</s>") {
        if token_id == eos_id {
            return true;
        }
    }
    if let Some(eos_id) = tokenizer.token_to_id("<|endoftext|>") {
        if token_id == eos_id {
            return true;
        }
    }
    
    // Common EOS token IDs as fallback
    matches!(token_id, 1 | 2 | 106 | 107)
}
