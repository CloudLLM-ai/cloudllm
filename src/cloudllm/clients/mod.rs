//! Provider specific [`ClientWrapper`](crate::client_wrapper::ClientWrapper) implementations.
//!
//! Each submodule offers a concrete client that speaks a particular vendor's API while
//! conforming to the uniform CloudLLM contract.

pub mod common;
pub mod sse_stream;

pub mod claude;
pub mod fal;
pub mod gemini;
pub mod github_copilot;
pub mod grok;
pub mod openai;
pub mod openrouter;
