//! Local translation model bake-off for the ~3.5 GB RAM budget.

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::json;
use std::process::Command;
use std::time::Instant;

const DEFAULT_MODELS: &[&str] = &[
    "translategemma:4b",
    "qwen3:4b",
    "llama3.2:3b",
    "qwen3:1.7b",
    "gemma3:4b",
];

const FIXTURES: &[(&str, &str, &str)] = &[
    ("en", "es", "Hello, can everyone hear me clearly on the call?"),
    ("en", "es", "I'll share the slide deck after the meeting."),
    ("es", "en", "Necesitamos cerrar el presupuesto antes del viernes."),
    ("en", "es", "Please mute yourself if you are not speaking."),
];

#[derive(Debug)]
struct ModelResult {
    model: String,
    ok: bool,
    resident: String,
    median_ms: u128,
    samples: Vec<String>,
    error: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ChatResponse {
    message: Option<ChatMessage>,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: String,
}

/// Run the translation bake-off against Ollama.
pub async fn run_bench_translate(
    endpoint: &str,
    models: Option<Vec<String>>,
    num_ctx: u32,
) -> Result<()> {
    let models: Vec<String> = models.unwrap_or_else(|| {
        DEFAULT_MODELS.iter().map(|s| (*s).to_string()).collect()
    });

    println!("VoxBridge translation bench (~3.5 GB RAM class)");
    println!("endpoint={endpoint}  num_ctx={num_ctx}");
    println!("models={}", models.join(", "));
    println!();

    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(120))
        .build()?;

    let mut results = Vec::new();
    for model in &models {
        println!("→ probing {model} …");
        let result = bench_one(&client, endpoint, model, num_ctx).await;
        match &result {
            Ok(r) if r.ok => {
                println!(
                    "  ok  resident={}  median={}ms",
                    r.resident, r.median_ms
                );
            }
            Ok(r) => {
                println!(
                    "  FAIL {}",
                    r.error.as_deref().unwrap_or("unknown error")
                );
            }
            Err(err) => {
                println!("  FAIL {err:#}");
                results.push(ModelResult {
                    model: model.clone(),
                    ok: false,
                    resident: "-".into(),
                    median_ms: 0,
                    samples: Vec::new(),
                    error: Some(err.to_string()),
                });
                continue;
            }
        }
        if let Ok(r) = result {
            results.push(r);
        }
    }

    println!();
    println!("| Model | Resident (ollama ps) | Median ms | Sample (en→es) |");
    println!("|-------|----------------------|-----------|----------------|");
    for r in &results {
        let sample = r
            .samples
            .first()
            .map(|s| truncate(s, 48))
            .unwrap_or_else(|| "-".into());
        if r.ok {
            println!(
                "| `{}` | {} | {} | {} |",
                r.model, r.resident, r.median_ms, sample
            );
        } else {
            println!(
                "| `{}` | - | - | ERR: {} |",
                r.model,
                truncate(r.error.as_deref().unwrap_or("?"), 40)
            );
        }
    }

    println!();
    println!("Interpretation tips:");
    println!("  • Prefer resident ≤ ~3.5–4.0 GB if Whisper+Piper share the machine.");
    println!("  • Prefer lower median ms for live calls (aim < 800 ms / sentence).");
    println!("  • Read samples: reject chatty / English leftovers / thinking tags.");
    println!("  • Full guide: docs/MODEL_BENCH.md");

    // Soft ranking suggestion among successful runs under ~4.2 GB reported size.
    if let Some(best) = suggest_winner(&results) {
        println!();
        println!("Suggested default from this run: `{best}`");
        println!("(fastest among OK models with resident parsing ≤ 4.2 GB when available)");
    }

    Ok(())
}

async fn bench_one(
    client: &reqwest::Client,
    endpoint: &str,
    model: &str,
    num_ctx: u32,
) -> Result<ModelResult> {
    // Warm-up / ensure pulled.
    let warm = translate_once(
        client,
        endpoint,
        model,
        num_ctx,
        "en",
        "es",
        "Warm up.",
    )
    .await;
    if let Err(err) = warm {
        return Ok(ModelResult {
            model: model.to_string(),
            ok: false,
            resident: "-".into(),
            median_ms: 0,
            samples: Vec::new(),
            error: Some(format!("warm-up failed (pull model?): {err:#}")),
        });
    }

    let mut times = Vec::new();
    let mut samples = Vec::new();
    for (src, tgt, text) in FIXTURES {
        let start = Instant::now();
        let out = translate_once(client, endpoint, model, num_ctx, src, tgt, text).await?;
        times.push(start.elapsed().as_millis());
        samples.push(format!("{src}→{tgt}: {out}"));
    }
    times.sort_unstable();
    let median_ms = times[times.len() / 2];
    let resident = ollama_ps_size(model).unwrap_or_else(|| "n/a".into());

    Ok(ModelResult {
        model: model.to_string(),
        ok: true,
        resident,
        median_ms,
        samples,
        error: None,
    })
}

async fn translate_once(
    client: &reqwest::Client,
    endpoint: &str,
    model: &str,
    num_ctx: u32,
    source: &str,
    target: &str,
    text: &str,
) -> Result<String> {
    let system = format!(
        "Translate from {source} to {target}. Output only the translation, no quotes."
    );
    let body = json!({
        "model": model,
        "stream": false,
        "options": {
            "temperature": 0.0,
            "num_ctx": num_ctx
        },
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": text}
        ]
    });

    let resp = client
        .post(endpoint)
        .json(&body)
        .send()
        .await
        .with_context(|| format!("request to {endpoint}"))?
        .error_for_status()
        .context("non-success from Ollama")?;

    let parsed: ChatResponse = resp.json().await.context("decode chat response")?;
    let content = parsed
        .message
        .map(|m| m.content)
        .context("missing message")?;
    Ok(crate_strip(&content))
}

fn crate_strip(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(idx) = trimmed.rfind("</think>") {
        return trimmed[idx + "</think>".len()..].trim().to_string();
    }
    trimmed.to_string()
}

fn ollama_ps_size(model: &str) -> Option<String> {
    let out = Command::new("ollama").arg("ps").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // NAME  ID  SIZE  PROCESSOR  CONTEXT  UNTIL
    for line in text.lines().skip(1) {
        if line.split_whitespace().next()? == model
            || line.starts_with(model)
            || line.split(':').next()? == model.split(':').next()?
                && line.contains(model.split(':').nth(1).unwrap_or(""))
        {
            // SIZE is typically column 3 (e.g. "3.5 GB")
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() >= 3 {
                // Handle "3.5 GB" as two tokens
                if cols.len() >= 4 && (cols[3] == "GB" || cols[3] == "MB") {
                    return Some(format!("{} {}", cols[2], cols[3]));
                }
                return Some(cols[2].to_string());
            }
        }
    }
    // Fallback: first loaded model size line
    for line in text.lines().skip(1) {
        let cols: Vec<&str> = line.split_whitespace().collect();
        if cols.len() >= 4 && (cols[3] == "GB" || cols[3] == "MB") {
            return Some(format!("{} {}", cols[2], cols[3]));
        }
    }
    None
}

fn truncate(s: &str, max: usize) -> String {
    let t = s.replace('|', "/").replace('\n', " ");
    if t.chars().count() <= max {
        t
    } else {
        let mut out: String = t.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn parse_gb(resident: &str) -> Option<f32> {
    let lower = resident.to_lowercase();
    let num: f32 = lower
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    if lower.contains("mb") {
        Some(num / 1024.0)
    } else {
        Some(num)
    }
}

fn suggest_winner(results: &[ModelResult]) -> Option<String> {
    let mut ranked: Vec<&ModelResult> = results
        .iter()
        .filter(|r| r.ok)
        .filter(|r| parse_gb(&r.resident).map(|g| g <= 4.2).unwrap_or(true))
        .collect();
    ranked.sort_by_key(|r| r.median_ms);
    ranked.first().map(|r| r.model.clone())
}
