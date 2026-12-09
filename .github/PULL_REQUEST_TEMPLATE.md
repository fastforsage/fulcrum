## Что и зачем

<!-- одна-две фразы + ссылка на issue: Closes #N -->

## Как проверяли

<!-- команды и результат: тесты, ток/с, расхождение с эталоном -->

```text
cargo test --workspace --locked --all-targets
cargo build --release --locked
```

## Влияние на числа

<!-- меняются ли эталоны (tests/data, tests/fixtures) и почему; «нет» — тоже ответ -->

## Чек-лист

- [ ] тесты добавлены/обновлены и падали без фикса (для багфикса)
- [ ] `cargo test --workspace --locked --all-targets` — зелёный
- [ ] `cargo build --release --locked` — без предупреждений
- [ ] новых зависимостей в `[dependencies]` нет
- [ ] документация обновлена (README / docs/ / CHANGELOG.md)
- [ ] эталоны обновлены осознанно (или не менялись)
