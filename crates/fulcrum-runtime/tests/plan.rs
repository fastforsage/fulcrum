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

/// Гибрид (Qwen3.5/3-Next): KV есть только у слоёв с полным вниманием, у
/// остальных — рекуррентное состояние DeltaNet. Считать KV на все 40 слоёв
/// значит завысить память вчетверо и «не оставить места на контекст».
#[test]
fn hybrid_counts_kv_only_where_it_exists() {
    use fulcrum_testkit::{GgufBuilder, MetaVal};
    let path = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("qwen35moe".into()))
        .meta("qwen35moe.block_count", MetaVal::U32(40))
        .meta("qwen35moe.embedding_length", MetaVal::U32(2048))
        .meta("qwen35moe.attention.head_count", MetaVal::U32(16))
        .meta("qwen35moe.attention.head_count_kv", MetaVal::U32(2))
        .meta("qwen35moe.attention.key_length", MetaVal::U32(256))
        .meta("qwen35moe.context_length", MetaVal::U32(262144))
        .meta("qwen35moe.full_attention_interval", MetaVal::U32(4))
        .meta("qwen35moe.ssm.conv_kernel", MetaVal::U32(4))
        .meta("qwen35moe.ssm.state_size", MetaVal::U32(128))
        .meta("qwen35moe.ssm.time_step_rank", MetaVal::U32(32))
        .meta("qwen35moe.ssm.group_count", MetaVal::U32(16))
        .meta("qwen35moe.ssm.inner_size", MetaVal::U32(4096))
        .tensor_f32("token_embd.weight", &[2048, 64], &vec![0f32; 2048 * 64])
        .write("plan-hybrid");
    let g = fulcrum_gguf::GgufFile::open(&path).expect("шапка");
    let f = ModelFacts::from_gguf(&g).expect("факты");

    assert_eq!(f.n_layers, 40);
    assert_eq!(f.n_kv_layers, 10, "полное внимание раз в 4 слоя");
    assert_eq!(f.n_linear_layers, 30);
    // состояние: (4-1)*(2*16*128 + 4096) + 128*128*32 floats на слой
    let per_layer = (3 * (2 * 16 * 128 + 4096) + 128 * 128 * 32) as u64 * 4;
    assert_eq!(f.linear_state_bytes, per_layer * 30);

    // KV на 8192 токена: только 10 слоёв × 2 головы × 256
    let kv = f.kv_bytes(8192, KvDtype::F32);
    assert_eq!(kv, 10 * 8192 * 2 * 256 * 2 * 4);

    let p = Plan::compute(f, PlanOpts { vram_mb: 16384, ram_mb: 65536, ctx: 32768, ..Default::default() });
    assert!(
        p.advice.iter().any(|a| a.contains("DeltaNet")),
        "совет обязан сказать про состояние DeltaNet: {:?}",
        p.advice
    );
}

/// MTP-блоки в хвосте файла — это не линейные слои и не «полное внимание по
/// интервалу», а отдельные декодер-блоки со своим KV.
///
/// Реальный файл `Ornith-1.5-35B-A3B-...`: 41 блок = 40 ствола + 1 MTP. Без
/// этой поправки раскладка читалась как «31 линейный + 10 полных», хотя верно
/// «30 линейных + 10 полных + 1 MTP», и KV считался не на тех слоях.
#[test]
fn mtp_block_is_neither_linear_nor_interval_full() {
    use fulcrum_testkit::{GgufBuilder, MetaVal};
    let path = GgufBuilder::new()
        .meta("general.architecture", MetaVal::Str("qwen35moe".into()))
        .meta("qwen35moe.block_count", MetaVal::U32(41))
        .meta("qwen35moe.nextn_predict_layers", MetaVal::U32(1))
        .meta("qwen35moe.embedding_length", MetaVal::U32(2048))
        .meta("qwen35moe.attention.head_count", MetaVal::U32(16))
        .meta("qwen35moe.attention.head_count_kv", MetaVal::U32(2))
        .meta("qwen35moe.attention.key_length", MetaVal::U32(256))
        .meta("qwen35moe.context_length", MetaVal::U32(262144))
        .meta("qwen35moe.full_attention_interval", MetaVal::U32(4))
        .meta("qwen35moe.ssm.conv_kernel", MetaVal::U32(4))
        .meta("qwen35moe.ssm.state_size", MetaVal::U32(128))
        .meta("qwen35moe.ssm.time_step_rank", MetaVal::U32(32))
        .meta("qwen35moe.ssm.group_count", MetaVal::U32(16))
        .meta("qwen35moe.ssm.inner_size", MetaVal::U32(4096))
        .tensor_f32("token_embd.weight", &[2048, 64], &vec![0f32; 2048 * 64])
        .write("plan-hybrid-mtp");
    let g = fulcrum_gguf::GgufFile::open(&path).expect("шапка");
    let f = ModelFacts::from_gguf(&g).expect("факты");

    assert_eq!(f.n_layers, 41, "блоки считаются как в файле");
    assert_eq!(f.n_mtp_layers, 1);
    assert_eq!(f.n_linear_layers, 30, "MTP не линейный");
    assert_eq!(f.n_kv_layers, 11, "10 полных + 1 MTP со своим KV");

    // KV корректен только для 11 слоёв, а не для 41
    let kv = f.kv_bytes(1024, KvDtype::F32);
    assert_eq!(kv, 11 * 1024 * 2 * 256 * 2 * 4);
}
