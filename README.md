# Eblan_AI

## Игровая среда для обучения в «Дурака»

В репозитории есть автономная Python-среда для классического подкидного
«Дурака» на двух игроков и колоде из 36 карт. Среда не захватывает экран и не
управляет эмулятором: это детерминированная игровая модель для генерации
эпизодов, проверки правил и обучения политик.

### Правила MVP

- Четыре масти и ранги от 6 до туза; каждому игроку раздаётся по 6 карт.
- Козырь — открытая нижняя карта оставшейся колоды: публичное поле
  `trump_card` в начальном `info` и наблюдениях обоих игроков показывает её,
  пока карта находится в колоде. После добора поле `trump_card` в наблюдениях
  становится `None`, а `trump_suit` остаётся известной.
- Первый атакующий определяется младшим козырем в руке; если козырей в обеих
  руках нет, выбор воспроизводимо делает RNG.
- Атакующий начинает атаку, может подкидывать карты ранга, уже лежащего на
  столе, и закрывает фазу атаки. После каждого отбивания атакующий снова может
  подкинуть подходящую карту или закрыть атаку.
- Защищающийся может побить любую непокрытую карту: старшей картой той же
  масти или козырем; козырь бьётся только старшим козырем.
- Перевод доступен до первого отбивания: защищающийся кладёт карту того же
  ранга, после чего атакующий и защищающийся меняются ролями. Новый
  защищающийся должен иметь достаточно карт на руках, чтобы принять всю
  атаку. Козырный перевод выключен по умолчанию и включается только через
  `Rules(allow_trump_transfer=True)`.
- Защищающийся может взять стол, пока на нём есть непобитые карты. `TAKE`
  переводит игру в фазу `TAKING`: атакующий может подкидывать совпадающие по
  рангу карты, затем выбирает `FINISH_TAKE`. Только это действие переносит
  весь стол защищающемуся, очищает его и завершает взятие; защиты, перевода и
  повторного `TAKE` в этой фазе нет. Сброшенные ранее карты не меняются.
- Если все карты побиты, защищающийся пасует; стол сбрасывается. После взятия
  следующим атакующим становится бывший защищающийся. После разрешения стола
  игроки добирают до шести карт в порядке атакующий, затем защищающийся.
- В фазах атаки и взятия число карт на столе ограничено одновременно
  `Rules.max_table_cards` и исходной вместимостью руки защищающегося. Когда
  колода пуста и один игрок избавился от всех карт, он выигрывает; если оба
  опустошили руки одновременно, результат — ничья.

Это точный набор правил текущего MVP; варианты конкретных приложений/регионов
не выводятся из UI и не предполагаются.

### Установка и запуск на Windows

Требуется Python 3.10 или новее. Из корня репозитория создайте виртуальное
окружение и активируйте его в PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Если не хотите активировать окружение, запускайте его Python явно:
`.\.venv\Scripts\python.exe -m pip install -r requirements.txt`, а затем
замените `python` в командах ниже на `.\.venv\Scripts\python.exe`.
В Linux эквивалентные команды: `python3 -m venv .venv`,
`source .venv/bin/activate` и `python -m pip install -r requirements.txt`.

#### Пример партии и тесты

Запустить встроенных `ThrowInAgent` и `ConservativeAgent` можно так:

```powershell
python -m durak.example --seed 7 --max-steps 800
```

Пример печатает ход и открытое состояние стола после каждого действия, не
раскрывая карты соперника. `--seed` задаёт seed партии, `--max-steps` —
ограничение длины. Запуск всех unit-тестов:

```powershell
python -m unittest discover -s tests -v
```

#### Обучение и логи

Запуск без `--seed` автоматически использует случайный 64-битный seed,
полученный от ОС. Seed выводится в JSON-результате и сохраняется в checkpoint.
Для воспроизводимого запуска задайте его явно. В обоих случаях вывод команды
можно показывать в терминале и одновременно писать в файл через PowerShell
`Tee-Object`:

```powershell
New-Item -ItemType Directory -Force logs | Out-Null
python -m durak.train --episodes 10 2>&1 |
    Tee-Object -FilePath "logs\train-random-$(Get-Date -Format yyyyMMdd-HHmmss).log"
python -m durak.train --episodes 10 --seed 7 2>&1 |
    Tee-Object -FilePath "logs\train-seed-7-$(Get-Date -Format yyyyMMdd-HHmmss).log"
```

Чтобы явно начать обучение с нуля, а не возобновлять политику:

```powershell
python -m durak.train --episodes 10 --seed 7 --fresh
```

По умолчанию PPO обучается против смеси встроенных `random`, `conservative` и
`throw_in` агентов, выполняет 100 дополнительных эпизодов и использует CPU.
Основные параметры `durak.train`:

- `--episodes N` — число новых эпизодов за запуск (по умолчанию `100`);
- `--seed N` — фиксированный seed; без параметра генерируется новый случайный;
- `--opponent mixed|random|conservative|throw_in` — состав соперника (по
  умолчанию `mixed`);
- `--max-steps N` — предел шагов партии (по умолчанию `800`; можно
  указать другое значение);
- `--checkpoint PATH` — файл для загрузки/сохранения состояния (по умолчанию
  `checkpoints/durak-ppo.pt`);
- `--device DEVICE` — устройство PyTorch, например `cpu` или `cuda` (по
  умолчанию `cpu`);
- `--progress` — показывать прогресс после каждой партии; включён по умолчанию;
- `--no-progress` — отключить строки прогресса и оставить только итоговый JSON;
- `--fresh` — игнорировать текущий checkpoint и обучать новую политику.

После завершения каждой партии CLI печатает одну строку и сразу сбрасывает
буфер вывода (`flush`); ходы внутри партии отдельно не логируются:

```text
Episode 10/1000 | steps=... | opponent=random | result=win | return=1.00 | mean_return=0.20
```

`mean_return` здесь — среднее по сыгранным партиям текущего запуска. После
прогресса печатается итоговая JSON-строка; для скриптов, которым нужен только
JSON, используйте `--no-progress`. Например:

```powershell
python -m durak.train --episodes 100 --seed 7 --no-progress 2>&1 |
    Tee-Object -FilePath "logs\train-json-$(Get-Date -Format yyyyMMdd-HHmmss).log"
```

Если checkpoint существует, обычный запуск продолжает обучение с его весами и
состоянием optimizer. Накопленные `training_step` и `training_episodes`
сохраняются; `--episodes` означает число дополнительных, а не общее число
эпизодов. Если файла ещё нет, обучение начинается с новой сети. `--checkpoint`
задаёт и источник для resume, и путь сохранения. Флаг `--fresh` пропускает
загрузку и начинает с нуля, но при сохранении прежний файл сначала копируется
в `checkpoints/archive/` с уникальной меткой времени. Если используется другой
`--checkpoint PATH`, архив размещается в `archive/` рядом с ним. Каталог
`checkpoints/` (включая архивы) исключён из Git; логи из примеров выше находятся
в `logs/`. Каждая партия ограничена 800 действиями по умолчанию; значение
можно менять через `--max-steps N`. При достижении лимита среда завершает её с
`truncated=True`.

Seed определяет инициализацию/случайные выборы данного запуска; при передаче
`--seed` повторный запуск с тем же seed воспроизводим при одинаковом начальном
checkpoint и настройках. В JSON `mean_return` — средняя итоговая награда
обучаемой стороны за эпизод этого запуска: обычно от `-1` до `1`; это не
турнирный win rate. `checkpoint` — сохранённое состояние модели и optimizer,
а не журнал обучения. В вывод также входят seed, число эпизодов текущего
запуска, накопленные счётчики и путь checkpoint.

#### Оценка checkpoint

Турнир запускает сеть против каждого из трёх baseline и выводит win rate,
средний return и среднее число шагов:

```powershell
python -m durak.evaluate --checkpoint checkpoints/durak-ppo.pt --games 20 --seed 100 --max-steps 800 --device cpu
```

`--checkpoint PATH` обязателен; `--games N` задаёт число партий против каждого
baseline (по умолчанию `20`), `--seed N` — seed турнира (по умолчанию `1`),
`--max-steps N` ограничивает длину партии (по умолчанию `800`; можно
переопределить), `--device DEVICE`
выбирает `cpu` или доступный `cuda` (по умолчанию `cpu`). Сохранить отчёт
турнира и сообщения об ошибках в лог можно так:

```powershell
python -m durak.evaluate --checkpoint checkpoints/durak-ppo.pt --games 20 --seed 100 2>&1 |
    Tee-Object -FilePath "logs\eval.log"
```

Отдельного CLI-режима для просмотра партии с обученной сетью сейчас нет.
Доступный `PolicyAgent` можно использовать через Python API, например чтобы
посмотреть игру детерминированной политикой против встроенного агента:

```python
from durak import ConservativeAgent, DurakEnv
from durak.rl import PolicyAgent, load_checkpoint

model, _ = load_checkpoint("checkpoints/durak-ppo.pt")
agents = {0: PolicyAgent(model, deterministic=True), 1: ConservativeAgent()}
env = DurakEnv()
observations, _ = env.reset(seed=7)
while not env.terminated and not env.truncated:
    player = env.current_player
    action = agents[player].act(observations[player])
    observations, _, _, _, _ = env.step(action, player=player)
    print(action, env.render())
```

### API среды

Среда предоставляет чёткий multi-agent API, а не требует Gymnasium:

```python
from durak import DurakEnv, RandomAgent, ConservativeAgent

env = DurakEnv()
observations, info = env.reset(seed=42)
agents = {0: RandomAgent(seed=1), 1: ConservativeAgent()}

while not env.terminated and not env.truncated:
    player = env.current_player
    action = agents[player].act(observations[player])
    observations, rewards, terminated, truncated, info = env.step(
        action, player=player
    )
```

- `reset(seed=None)` возвращает `{0: observation, 1: observation}` и `info`.
  Seed полностью определяет перетасовку, раздачу, козырь и выбор первого хода.
- `step(action, player=None)` принимает объект `Action` или целочисленный
  индекс из `ActionCodec`. Указанный `player` обязан совпадать с
  `env.current_player`. Незаконный или устаревший ход отклоняется через
  `IllegalActionError` до изменения состояния.
- `legal_actions()` возвращает полное множество допустимых действий текущего
  игрока. Каждое действие имеет тип `ATTACK`, `ADD`, `TRANSFER`, `DEFEND`,
  `TAKE`, `FINISH_TAKE`, `CLOSE_ATTACK` или `PASS`. В фазе `TAKING` активен
  атакующий; ему доступны только допустимые подкидывания (`ADD`) и завершение
  взятия (`FINISH_TAKE`).
- `action_mask()` и поле `observation["action_mask"]` — bool-маска фиксированного
  пространства из 328 индексов. Маска обязана считываться вместе с текущим
  наблюдением; для игрока не в ходу она полностью ложная.
- В каждом наблюдении есть собственная рука, число карт соперника, козырь,
  открытая козырная карта (пока она в колоде), атаки и отбивания на столе,
  текущая фаза, legal actions и маска. Скрытая рука соперника в наблюдение не
  попадает.
- `step` возвращает наблюдения обоих игроков, нулевые до конца партии rewards
  `{0: float, 1: float}`, флаги `terminated` и `truncated` и `info`. Победа
  даёт `+1/-1`, одновременный выход — `0/0`; ограничение `max_steps` даёт
  `truncated=True` и нулевые награды.

`RandomAgent` выбирает равновероятно среди разрешённых действий;
`ConservativeAgent` бережёт карты и отбивается самой дешёвой доступной картой;
`ThrowInAgent` также использует дешёвые подкидывания и допустимые переводы.
Агенты получают только observation активного игрока.

### Базовая RL-модель

`durak/rl.py` кодирует только наблюдение активного игрока. Вектор признаков
содержит 36 multi-hot собственной руки, атак и защит, открытый козырь,
козырную масть, размеры руки соперника и колоды, фазу и роли. Маска действий
кодируется отдельно в 328 bool значений; masked softmax и argmax исключают
недопустимые действия до их выбора. Скрытая рука соперника и карты закрытой
колоды не считываются энкодером. PPO обновляет общую actor-critic политику по
эпизодам против фиксированных baseline; сторона обучения чередуется по seed.
Checkpoint сохраняет веса и состояние optimizer, версии encoder/action codec,
ruleset id, seed, число environment steps и завершённых training episodes.

### Структура

- `durak/env.py` — типы карт, правила, детерминированная среда, action mask и
  проверка легальности.
- `durak/agents.py` — простые baseline-агенты.
- `durak/rl.py` — encoder наблюдения, masked actor-critic, PPO и checkpoint.
- `durak/train.py` / `durak/evaluate.py` — CLI обучения и baseline-турнира.
- `durak/example.py` — запускаемый пример партии.
- `tests/` — unit-тесты правил, RL encoder, маски и короткого обучения.
