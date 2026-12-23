//! Translation backends (HTTP / Ollama / dummy).

use crate::config::ProviderConfig;
use anyhow::{bail, Context, Result};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

/// Pluggable machine translation engine.
#[async_trait]
pub trait Translator: Send + Sync {
    async fn translate(&self, text: &str, source: &str, target: &str) -> Result<String>;
}

/// Echoes input with a marker — useful for pipeline latency tests.
pub struct DummyTranslator;

#[async_trait]
impl Translator for DummyTranslator {
    async fn translate(&self, text: &str, source: &str, target: &str) -> Result<String> {
        Ok(format!("[{source}->{target}] {text}"))
    }
}

/// OpenAI-compatible chat or Ollama `/api/chat` translator.
pub struct HttpTranslator {
    client: reqwest::Client,
    endpoint: String,
    api_key: Option<String>,
    model: String,
    ollama_style: bool,
}

impl HttpTranslator {
    pub fn from_config(providers: &ProviderConfig) -> Result<Self> {
        let endpoint = providers
            .translator_endpoint
            .clone()
            .context("translator_endpoint is required")?;
        let model = providers
            .translator_model
            .clone()
            .unwrap_or_else(|| "translategemma:4b".into());
        // Ollama chat OR generate. OpenAI `/v1/chat/completions` (Opus-MT) is NOT ollama.
        let ollama_style = providers.translator == "ollama"
            || endpoint.contains(":11434")
            || endpoint.ends_with("/api/chat")
            || endpoint.ends_with("/api/generate");
        Ok(Self {
            client: reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .timeout(std::time::Duration::from_secs(90))
                .build()
                .context("build translator HTTP client")?,
            endpoint,
            api_key: providers.translator_api_key.clone(),
            model,
            ollama_style,
        })
    }
}

fn translation_system_prompt(model: &str, source: &str, target: &str) -> String {
    // TranslateGemma prefers concise, translation-only prompts with language codes.
    if model.contains("translategemma") {
        format!(
            "Translate the following text from {source} to {target}. \
             Output only the translation. Do not add quotes, labels, or explanations."
        )
    } else {
        format!(
            "You are a precise real-time speech translation engine. \
             Always translate from {source} into {target}, even for short greetings \
             (e.g. hola→hello, gracias→thank you). Never leave the text in {source}. \
             Return only the translation, with no quotes or commentary."
        )
    }
}

fn strip_thinking_noise(raw: &str) -> String {
    // Some Qwen "thinking" models wrap chain-of-thought; keep the last non-empty line.
    let trimmed = raw.trim();
    if let Some(idx) = trimmed.rfind("</think>") {
        return trimmed[idx + "</think>".len()..].trim().to_string();
    }
    if trimmed.contains("<think>") {
        return trimmed
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty() && !l.contains("think"))
            .unwrap_or(trimmed)
            .trim()
            .to_string();
    }
    trimmed.to_string()
}

#[derive(Debug, Deserialize)]
struct OllamaChatResponse {
    message: Option<OllamaMessage>,
}

#[derive(Debug, Deserialize)]
struct OllamaMessage {
    content: String,
}

#[derive(Debug, Deserialize)]
struct OllamaGenerateResponse {
    response: String,
}

#[derive(Debug, Deserialize)]
struct OpenAiChatResponse {
    choices: Vec<OpenAiChoice>,
}

#[derive(Debug, Deserialize)]
struct OpenAiChoice {
    message: OpenAiMessage,
}

#[derive(Debug, Deserialize)]
struct OpenAiMessage {
    content: String,
}

#[async_trait]
impl Translator for HttpTranslator {
    async fn translate(&self, text: &str, source: &str, target: &str) -> Result<String> {
        let system = translation_system_prompt(&self.model, source, target);

        if self.ollama_style {
            // Prefer /api/generate (faster than /api/chat for short MT).
            let use_generate = self.endpoint.contains("/api/generate")
                || !self.endpoint.contains("/api/chat");
            let num_predict = ((text.split_whitespace().count() * 3).max(16) as u32).min(64);
            if use_generate {
                let prompt = format!(
                    "{system}\n\n{text}\n"
                );
                let endpoint = if self.endpoint.contains("/api/generate") {
                    self.endpoint.clone()
                } else {
                    self.endpoint.replace("/api/chat", "/api/generate")
                };
                let body = json!({
                    "model": self.model,
                    "stream": false,
                    "keep_alive": "30m",
                    "think": false,
                    "prompt": prompt,
                    "options": {
                        "temperature": 0.0,
                        "num_ctx": 128,
                        "num_predict": num_predict,
                    }
                });
                let resp = self
                    .client
                    .post(&endpoint)
                    .json(&body)
                    .send()
                    .await
                    .context("translator Ollama generate failed")?
                    .error_for_status()
                    .context("translator Ollama generate non-success")?;
                let parsed: OllamaGenerateResponse =
                    resp.json().await.context("decode Ollama generate")?;
                return Ok(strip_thinking_noise(&parsed.response));
            }

            let user_text = if self.model.contains("qwen3") {
                format!("/no_think\n{text}")
            } else {
                text.to_string()
            };
            let body = json!({
                "model": self.model,
                "stream": false,
                "keep_alive": "30m",
                "think": false,
                "options": {
                    "temperature": 0.0,
                    "num_ctx": 128,
                    "num_predict": num_predict,
                },
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ]
            });
            let resp = self
                .client
                .post(&self.endpoint)
                .json(&body)
                .send()
                .await
                .context("translator Ollama request failed")?
                .error_for_status()
                .context("translator Ollama non-success")?;
            let parsed: OllamaChatResponse =
                resp.json().await.context("decode Ollama response")?;
            let content = parsed
                .message
                .map(|m| m.content)
                .context("missing message in Ollama response")?;
            return Ok(strip_thinking_noise(&content));
        }

        let body = json!({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text},
            ],
            "temperature": 0.0
        });

        let mut req = self.client.post(&self.endpoint).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req
            .send()
            .await
            .context("translator HTTP request failed")?
            .error_for_status()
            .context("translator HTTP non-success")?;

        let parsed: OpenAiChatResponse = resp.json().await.context("decode OpenAI response")?;
        let content = parsed
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .context("empty choices in translation response")?;
        Ok(strip_thinking_noise(&content))
    }
}

/// Build a translator from configuration.
pub fn build_translator(providers: &ProviderConfig) -> Result<Box<dyn Translator>> {
    match providers.translator.as_str() {
        "dummy" => Ok(Box::new(DummyTranslator)),
        "http" | "ollama" => Ok(Box::new(HttpTranslator::from_config(providers)?)),
        other => bail!("unknown translator provider: {other}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dummy_translator_marks_direction() {
        let t = DummyTranslator;
        let out = t.translate("hello", "en", "es").await.expect("ok");
        assert_eq!(out, "[en->es] hello");
    }

    #[test]
    fn strips_qwen_think_blocks() {
        let raw = "<think>\nplan...\n</think>\nHola mundo";
        assert_eq!(strip_thinking_noise(raw), "Hola mundo");
    }

    #[test]
    fn translategemma_prompt_mentions_codes() {
        let p = translation_system_prompt("translategemma:4b", "en", "es");
        assert!(p.contains("en"));
        assert!(p.contains("es"));
    }
}
