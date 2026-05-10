# 20 Newsgroups Text Classification: TF-IDF Baseline vs Embedding Model

## Описание проекта

Учебный NLP-проект по классификации текстов на датасете `20 Newsgroups`.

Цель проекта — пройти два подхода к текстовой классификации:

1. классический baseline через `CountVectorizer` / `TfidfVectorizer` + `LogisticRegression`;
2. простую нейросетевую модель через `Embedding + masked mean pooling + Linear`.

Проект показывает разницу между sparse-представлениями текста и обучаемыми dense embeddings.

## Датасет

Используется датасет `20 Newsgroups` из `sklearn.datasets`.

Задача:

```text
по тексту документа определить одну из 20 тем
```

Это задача:

```text
multiclass single-label text classification
```

То есть:

- классов больше двух;
- каждый документ принадлежит ровно одному классу.

## Используемый стек

- Python
- scikit-learn
- PyTorch
- pandas
- joblib

## Классы

Датасет содержит 20 тематических групп, например:

- `comp.graphics`;
- `comp.windows.x`;
- `rec.sport.hockey`;
- `sci.space`;
- `soc.religion.christian`;
- `talk.politics.guns`;
- `talk.politics.misc`;
- `talk.religion.misc`.

## Часть 1 — классический NLP baseline

Были реализованы два baseline-подхода:

### CountVectorizer + LogisticRegression

Pipeline:

```text
raw text
→ CountVectorizer
→ Bag of Words features
→ LogisticRegression
→ predicted class
```

`CountVectorizer` превращает текст в вектор счётчиков слов.

### TfidfVectorizer + LogisticRegression

Pipeline:

```text
raw text
→ TfidfVectorizer
→ TF-IDF features
→ LogisticRegression
→ predicted class
```

`TF-IDF` учитывает не только частоту слова в документе, но и то, насколько слово специфично для корпуса.

## Метрики baseline

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| CountVectorizer + LogisticRegression | 0.789 | 0.782 | 0.788 |
| TF-IDF + LogisticRegression | 0.828 | 0.820 | 0.826 |

TF-IDF показал лучший результат, потому что снижает влияние слишком частых и малоинформативных слов.

## Анализ ошибок baseline

Для лучшей модели были найдены самые частые ошибки через confusion matrix.

Примеры частых ошибок:

| Count | True class | Predicted class |
|---:|---|---|
| 96 | talk.politics.misc | talk.politics.guns |
| 43 | comp.windows.x | comp.graphics |
| 41 | talk.religion.misc | soc.religion.christian |
| 39 | talk.religion.misc | alt.atheism |
| 38 | comp.windows.x | comp.os.ms-windows.misc |

Главная причина ошибок — близость тем и пересечение словаря.

Например, `talk.politics.misc` часто путается с `talk.politics.guns`, потому что тексты могут обсуждать FBI, BATF, Waco, государство, полицию, насилие, права и оружейно-политическую тематику.

## Сохранение sklearn baseline

Лучшая sklearn-модель сохраняется через `joblib`.

Сохраняются:

- `TfidfVectorizer`;
- `LogisticRegression`;
- `target_names`;
- metrics;
- model name.

Это важно, потому что classifier нельзя использовать без того же vectorizer, который был обучен на train.

## Часть 2 — PyTorch Embedding-модель

После классического baseline была реализована простая нейросетевая модель для текста.

Pipeline:

```text
raw text
→ tokenizer
→ vocabulary
→ token ids
→ Dataset
→ DataLoader + collate_fn
→ Embedding
→ masked mean pooling
→ Linear
→ logits
```

## TextVectorizer

Был реализован собственный `TextVectorizer`, похожий по логике на sklearn-vectorizer.

Он поддерживает:

- `fit`;
- `transform`;
- `fit_transform`.

Задачи `TextVectorizer`:

- токенизация текста;
- построение vocabulary по train;
- добавление специальных токенов;
- преобразование текста в последовательность token ids.

Специальные токены:

| Token | ID | Meaning |
|---|---:|---|
| `<PAD>` | 0 | padding token |
| `<UNK>` | 1 | unknown token |

Важно: vocabulary строится только на train. Для validation/test используется только `transform`.

## Dataset и DataLoader

Для PyTorch был реализован пользовательский Dataset.

Один элемент Dataset возвращает:

```text
input_ids одного документа, label документа
```

Так как тексты имеют разную длину, padding реализован через `collate_fn`.

`collate_fn`:

- получает batch документов;
- находит максимальную длину текста в batch;
- дополняет короткие тексты `<PAD>`;
- возвращает tensors:

```text
input_ids: (batch_size, max_len)
labels:    (batch_size,)
```

## Архитектура PyTorch-модели

Используется простая архитектура:

```text
input_ids
→ nn.Embedding
→ masked mean pooling
→ nn.Linear
→ logits
```

Shape pipeline:

```text
input_ids:  (B, T)
embeddings: (B, T, D)
pooled:     (B, D)
logits:     (B, 20)
```

Где:

- `B` — batch size;
- `T` — sequence length;
- `D` — embedding dimension.

## Masked mean pooling

Обычный mean pooling усредняет все токены, включая `<PAD>`.

Чтобы padding не влиял на представление текста, используется masked mean pooling:

```text
сумма embedding-ов настоящих токенов / количество настоящих токенов
```

То есть `<PAD>` токены игнорируются при усреднении.

## Метрики PyTorch-модели

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| Embedding + Mean Pooling + Linear | 0.791 | 0.785 | 0.791 |

## Сравнение моделей

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| CountVectorizer + LogisticRegression | 0.789 | 0.782 | 0.788 |
| TF-IDF + LogisticRegression | 0.828 | 0.820 | 0.826 |
| Embedding + Mean Pooling + Linear | 0.791 | 0.785 | 0.791 |

## Основные выводы

1. `TF-IDF + LogisticRegression` оказался лучшим подходом среди протестированных.
2. Простая embedding-модель работает, но уступает TF-IDF baseline.
3. Это ожидаемо: `20 Newsgroups` — тематическая классификация, где TF-IDF очень хорошо улавливает ключевые слова тем.
4. Mean pooling слишком грубо усредняет слова.
5. Простая DL-модель не учитывает порядок слов, локальные фразы и контекст.
6. Embedding-подход полезен как мост от классического NLP к более сложным нейросетевым моделям.

## Сохранение PyTorch-модели

PyTorch-модель сохраняется через `torch.save`.

В checkpoint сохраняются:

- `model_state_dict`;
- `word_to_id`;
- `id_to_word`;
- `history`;
- `config`;
- `target_names`;
- `test_metrics`;
- `model_name`;
- `vocab_size`.

Важно сохранять vocabulary вместе с моделью, потому что embedding-таблица зависит от token ids.

Если заново построить vocabulary на test, размеры embedding-таблицы и значения token ids не совпадут с обученной моделью.

## Как запустить

Установить зависимости:

```bash
pip install torch scikit-learn pandas joblib
```

Обучить sklearn baseline:

```bash
python train_sklearn_baseline.py
```

Обучить PyTorch embedding-модель:

```bash
python train_and_save.py
```

Загрузить сохранённую модель и посчитать test metrics:

```bash
python main.py
```

## Структура проекта

```text
project/
├── models/
├── TextVectorizer.py
├── ForNLPTextDataset.py
├── collate_fn.py
├── get_model.py
├── train.py
├── evaluate.py
├── predict.py
├── train_and_save.py
├── main.py
└── README.md
```

## Что можно улучшить дальше

- ограничить vocabulary через `max_vocab_size`;
- использовать `min_freq`;
- попробовать разные `max_len`;
- добавить Dropout;
- добавить скрытый Linear-слой;
- сравнить mean pooling и max pooling;
- использовать pretrained embeddings;
- попробовать CNN для текста;
- попробовать RNN/LSTM/GRU;
- перейти к attention и Transformer.
