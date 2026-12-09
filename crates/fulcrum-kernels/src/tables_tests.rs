//! Инварианты таблиц IQ2_XXS (юнит-тесты внутри крейта: таблицы приватен).
//!
//! Таблицы сгенерированы из llama.cpp и руками не правятся, но их легко
//! случайно «поправить» массовой заменой или неверным копированием. Тесты
//! проверяют структурные свойства кодовой книги — то, что должно сохраняться
//! при любом корректном обновлении таблиц.

use crate::iq2xxs_tables::{IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};

#[test]
fn grid_is_a_codebook_of_256_unique_entries() {
    let mut seen = std::collections::HashSet::new();
    for g in IQ2XXS_GRID {
        assert!(seen.insert(g), "повтор в кодовой книге: {g:#018x}");
    }
    assert_eq!(seen.len(), 256);
}

#[test]
fn grid_values_belong_to_the_three_level_alphabet() {
    // IQ2_XXS кодирует 2 бита в уровне {8, 25, 43} — других значений быть не может
    for (i, g) in IQ2XXS_GRID.iter().enumerate() {
        for shift in (0..64).step_by(8) {
            let b = ((g >> shift) & 0xff) as u8;
            assert!(
                matches!(b, 8 | 25 | 43),
                "сетка {i}, позиция {}: недопустимый уровень {b}",
                shift / 8
            );
        }
    }
}

#[test]
fn signs_table_is_128_unique_masks() {
    let mut seen = std::collections::HashSet::new();
    for s in KSIGNS_IQ2XS {
        assert!(seen.insert(s), "повтор в таблице знаков: {s:#04x}");
    }
    assert_eq!(seen.len(), 128);
}

#[test]
fn sign_bits_are_independent_per_position() {
    // в таблице знаков каждая из 8 позиций должна встречаться примерно поровну:
    // иначе перекос уводит среднее значение блока
    let mut ones = [0usize; 8];
    for s in KSIGNS_IQ2XS {
        for (bit, count) in ones.iter_mut().enumerate() {
            if s & (1 << bit) != 0 {
                *count += 1;
            }
        }
    }
    for (bit, count) in ones.iter().enumerate() {
        assert_eq!(*count, 64, "позиция {bit}: единиц {count} вместо 64");
    }
}

#[test]
fn kmask_is_powers_of_two() {
    assert_eq!(KMASK_IQ2XS, [1, 2, 4, 8, 16, 32, 64, 128]);
    for (i, m) in KMASK_IQ2XS.iter().enumerate() {
        assert_eq!(*m as usize, 1usize << i);
    }
}
