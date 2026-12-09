//! Планировщик раскладки: факты из реальной шапки GGUF и предсказания.
//!
//! Здесь проверяется то, что нельзя проверить арифметикой в вакууме: разбор
//! тензоров модели (эксперты против плотной части) и то, что размер эксперта
//! **не** умножается на число слоёв.

use fulcrum_runtime::plan::{KvDtype, ModelFacts, Placement, Plan, PlanOpts};
use fulcrum_testkit::{Synth, SynthMoe};

#[test]
fn expert_size_is_per_expert_not_per_model() {
    // два слоя: если суммировать по слоям, размер эксперта удвоится
    let spec = SynthMoe {
        base: Synth { d_model: 256, n_layers: 2, n_heads: 4, n_kv: 2, d_ff: 64, n_vocab: 64, ctx: 32 },
        ..SynthMoe::tiny()
    };
    let path = spec.gguf().write("plan-facts");
    let g = fulcrum_gguf::GgufFile::open(&path).expect("шапка");
    let f = ModelFacts::from_gguf(&g).expect("факты");

    assert_eq!(f.n_layers, 2);
    assert_eq!(f.n_expert, 4);
    assert_eq!(f.n_experts_total, 8, "слои × эксперты");
    // gate+up+down одного эксперта: 3 × 256 × 64 × 4 байта (f32)
    assert_eq!(f.expert_bytes, 3 * 256 * 64 * 4, "размер эксперта");
    assert!(f.dense_bytes > 0, "внимание и нормы — плотная часть");
    assert_eq!(f.dense_bytes + f.n_experts_total as u64 * f.expert_bytes, f.file_bytes);
}

#[test]
fn placement_decides_by_budget_not_by_file_size() {
    let spec = SynthMoe {
        base: Synth { d_model: 256, n_layers: 2, n_heads: 4, n_kv: 2, d_ff: 64, n_vocab: 64, ctx: 32 },
        ..SynthMoe::tiny()
    };
    let path = spec.gguf().write("plan-budget");
    let g = fulcrum_gguf::GgufFile::open(&path).expect("шапка");
    let f = ModelFacts::from_gguf(&g).expect("факты");

    // карта побольше самого файла — всё в VRAM
    let big = Plan::compute(f.clone(), PlanOpts { vram_mb: 16384, ram_mb: 16384, ..Default::default() });
    assert_eq!(big.placement, Placement::AllVram);
    assert_eq!(big.expert_slots, f.n_experts_total);

    // бюджет меньше плотной части — эксперты уезжают в RAM
    let small = Plan::compute(f.clone(), PlanOpts { vram_mb: 1, ram_mb: 16384, ..Default::default() });
    assert_eq!(small.placement, Placement::RamOnly);
    assert!(small.experts_in_ram > 0);
    assert!(small.tps_plan < big.tps_plan);
}

#[test]
fn kv_dtype_changes_only_the_kv_part() {
    let spec = SynthMoe::tiny();
    let path = spec.gguf().write("plan-kv");
    let g = fulcrum_gguf::GgufFile::open(&path).expect("шапка");
    let f = ModelFacts::from_gguf(&g).expect("факты");

    let f32plan = Plan::compute(
        f.clone(),
        PlanOpts { vram_mb: 16384, ram_mb: 16384, ctx: 4096, kv: KvDtype::F32, ..Default::default() },
    );
    let q8plan = Plan::compute(
        f.clone(),
        PlanOpts { vram_mb: 16384, ram_mb: 16384, ctx: 4096, kv: KvDtype::Q8_0, ..Default::default() },
    );
    let diff = f32plan.fixed_vram - q8plan.fixed_vram;
    let expected = f.kv_bytes(4096, KvDtype::F32) - f.kv_bytes(4096, KvDtype::Q8_0);
    assert_eq!(diff, expected);
}
