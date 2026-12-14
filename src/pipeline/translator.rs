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
            .unwrap_or_else(|| "llama3.2".into());
        let ollama_style = providers.translator == "ollama"
            || endpoint.contains(":11434")
            || endpoint.contains("/api/chat");
        Ok(Self {
            client: reqwest::Client::new(),
            endpoint,
            api_key: providers.translator_api_key.clone(),
            model,
            ollama_style,
        })
    }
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
        let system = format!(
            "You are a precise translation engine. Translate from {source} to {target}. \
             Return only the translation, with no quotes or commentary."
        );

        if self.ollama_style {
            let body = json!({
                "model": self.model,
                "stream": false,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": text},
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
            return Ok(content.trim().to_string());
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
        Ok(content.trim().to_string())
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
}
