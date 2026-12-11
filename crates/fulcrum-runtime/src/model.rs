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

    /// Прижать веса в RAM (mlock), чтобы чтение экспертов не уходило на диск.
    ///
    /// `experts_only` — фиксировать только матрицы экспертов (23 ГБ файла в
    /// RAM целиком влезают не всегда, а именно эксперты и есть то, что
    /// вытесняется из VRAM и читается заново каждый токен).
    pub fn lock_weights(&mut self, experts_only: bool) -> Option<crate::mlock::Report> {
        match self {
            AnyModel::Dense(m) => Some(if experts_only || m.cfg.is_moe() {
                m.lock_experts()
            } else {
                m.lock_all()
            }),
            AnyModel::Hybrid(m) => Some(if experts_only {
                m.lock_experts()
            } else {
                m.lock_all()
            }),
        }
    }

    /// Сколько байт весов сейчас на устройстве (CPU — 0).
    /// План VRAM: помещается ли модель в кэш весов и какой отсюда `f`.
    /// `None` — бэкенд без бюджета (CPU) или модель без этой метрики.
    pub fn vram_plan(&self) -> Option<String> {
        match self {
            AnyModel::Dense(_) => None,
            AnyModel::Hybrid(m) => m.vram_plan(),
        }
    }

    pub fn vram_used(&self) -> usize {
        match self {
            AnyModel::Dense(m) => m.vram_used(),
            AnyModel::Hybrid(m) => m.vram_used(),
        }
    }

    /// Прогон по готовым id, логиты последнего токена (сбрасывает состояние).
    pub fn eval_tokens(&mut self, ids: &[u32]) -> Vec<f32> {
        self.reset();
        let mut logits = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            logits = self.forward(t, i);
        }
        logits
    }

    /// Головы внимания: (всего, kv). У гибрида kv-голов в линейных слоях нет,
    /// поэтому здесь — значения полного внимания: столько нужно для KV-кэша.
    pub fn heads(&self) -> (usize, usize) {
        match self {
            AnyModel::Dense(m) => (m.cfg.n_heads, m.cfg.n_kv_heads),
            AnyModel::Hybrid(m) => (m.cfg.n_heads, m.cfg.n_kv),
        }
    }

    /// MoE-часть: (экспертов в слое, на токен, ширина эксперта).
    pub fn moe(&self) -> Option<(usize, usize, usize)> {
        match self {
            AnyModel::Dense(m) if m.cfg.is_moe() => {
                Some((m.cfg.n_expert, m.cfg.n_expert_used, m.cfg.d_ff_exp))
            }
            AnyModel::Hybrid(m) if m.cfg.n_expert > 0 => {
                Some((m.cfg.n_expert, m.cfg.n_used, m.cfg.d_ff_exp))
            }
            _ => None,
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
