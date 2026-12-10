//! Одна ручка на два графа: плотный/экспертный llama-семейства и гибрид qwen3.5.
//!
//! Серверу и CLI не нужно знать, какой из них внутри: у обоих одинаковый набор
//! операций (`forward`, `reset`, `vocab`, статистика бэкенда). Так новый граф
//! не протекает в вызывающий код ветвлениями по имени архитектуры.

use std::path::Path;

use crate::backend::Backend;
use crate::hybrid::HybridModel;
use crate::llama::LlamaModel;

pub enum AnyModel {
    Dense(LlamaModel),
    Hybrid(HybridModel),
}

impl AnyModel {
    /// Открыть файл, самому выбрать граф по архитектуре из шапки.
    pub fn open(path: &Path, backend: Box<dyn Backend>) -> Result<Self, String> {
        let g = fulcrum_gguf::GgufFile::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let arch = g
            .str_meta("general.architecture")
            .unwrap_or("?")
            .to_ascii_lowercase();
        drop(g);
        if is_hybrid_arch(&arch) {
            Ok(AnyModel::Hybrid(HybridModel::load(path, backend)?))
        } else {
            Ok(AnyModel::Dense(LlamaModel::load_with_backend(path, backend)?))
        }
    }

    /// Гибридная архитектура (линейные слои gated delta net)?
    pub fn is_hybrid_arch(arch: &str) -> bool {
        is_hybrid_arch(&arch.to_ascii_lowercase())
    }

    pub fn vocab(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.vocab(),
            AnyModel::Hybrid(m) => m.vocab(),
        }
    }

    pub fn n_layers(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.cfg.n_layers,
            AnyModel::Hybrid(m) => m.cfg.n_layers,
        }
    }

    pub fn d_model(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.cfg.d_model,
            AnyModel::Hybrid(m) => m.cfg.d,
        }
    }

    pub fn ctx(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.cfg.ctx,
            AnyModel::Hybrid(m) => m.cfg.ctx,
        }
    }

    pub fn set_ctx(&mut self, ctx: usize) {
        match self {
            AnyModel::Dense(m) => {
                if m.cfg.ctx != ctx {
                    m.cfg.ctx = ctx;
                    m.resize_cache();
                }
            }
            AnyModel::Hybrid(m) => m.set_ctx(ctx),
        }
    }

    pub fn pos(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.pos,
            AnyModel::Hybrid(m) => m.state.pos,
        }
    }

    pub fn forward(&mut self, token: u32, pos: usize) -> Vec<f32> {
        match self {
            AnyModel::Dense(m) => m.forward(token, pos),
            AnyModel::Hybrid(m) => m.forward(token, pos),
        }
    }

    pub fn reset(&mut self) {
        match self {
            AnyModel::Dense(m) => m.reset(),
            AnyModel::Hybrid(m) => m.reset(),
        }
    }

    pub fn backend_name(&self) -> &'static str {
        match self {
            AnyModel::Dense(m) => m.backend_name(),
            AnyModel::Hybrid(m) => m.backend_name(),
        }
    }

    pub fn backend_stats(&self) -> Option<String> {
        match self {
            AnyModel::Dense(m) => m.backend_stats(),
            AnyModel::Hybrid(m) => m.backend_stats(),
        }
    }

    pub fn threads(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.threads(),
            AnyModel::Hybrid(_) => crate::backend::default_threads(),
        }
    }

    /// Что за граф — строкой для логов.
    pub fn kind(&self) -> &'static str {
        match self {
            AnyModel::Dense(_) => "llama",
            AnyModel::Hybrid(_) => "qwen3.5-гибрид",
        }
    }

    pub fn has_mtp(&self) -> bool {
        match self {
            AnyModel::Dense(_) => false,
            AnyModel::Hybrid(m) => m.has_mtp(),
        }
    }
}

fn is_hybrid_arch(arch: &str) -> bool {
    arch.starts_with("qwen35") || arch.starts_with("qwen3next")
}
