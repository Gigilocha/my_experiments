# Спецификация проекта: My-LLM-1 (v1.0)

---

## 1. Цель проекта
Обучить с нуля языковую модель (LLM) небольшого размера, которая сможет генерировать связный текст на русском и английском языках. Главная цель — **получить практический опыт** полного цикла обучения LLM (от подготовки данных до генерации), уложившись в аппаратные ограничения.

---

## 2. Ресурсы (Hardware)
- **GPU:** NVIDIA RTX 5060 Ti (16 GB VRAM).
- **CPU:** Intel i5-14600KF 
- **RAM:** DDR5 32 GB 6000hz
- **Диск:** 500gb
- **Ограничение:** 16 ГБ видеопамяти — это **жесткий лимит**. Мы не можем обучать модели размером 7B или 1B без сильной квантизации. Наш выбор — компактная модель.

---

## 3. Архитектура модели (GPT-подобная)
Мы будем использовать архитектуру **Decoder-only Transformer** (как у GPT-2 или Llama), но уменьшенную.

- **Параметры модели:** ~100–150 млн (это оптимально для 16 ГБ).
- **Слои (`n_layer`):** 12
- **Головы внимания (`n_head`):** 12
- **Размер эмбеддинга (`n_embd`):** 768
- **Размер словаря (`vocab_size`):** 16 000 (наш обученный токенизатор).
- **Контекстное окно (`context_length`):** 512 токенов.

### Схема архитектуры (Mermaid):
```mermaid
flowchart TD
    %% Стили
    classDef input fill:#f9f,stroke:#333,stroke-width:2px;
    classDef process fill:#bbf,stroke:#333,stroke-width:2px;
    classDef attn fill:#fbb,stroke:#333,stroke-width:2px;
    classDef norm fill:#bfb,stroke:#333,stroke-width:2px;
    classDef out fill:#ffb,stroke:#333,stroke-width:2px;

    Input["Input IDs\n(batch, seq_len)"]:::input --> Emb["Token Embedding\n(vocab_size=16000, d_model=768)"]:::process
    
    Emb --> Drop["Dropout (0.1)"]:::process
    
    Drop --> BlockStart["Начало блока\n(повторяется 12 раз)"]:::process
    
    subgraph TransformerBlock ["Transformer Block (x12)"]
        direction TB
        RMS1["RMSNorm"]:::norm --> Attn["Multi-Head Attention\n(12 heads, RoPE)"]:::attn
        Attn --> Res1["Skip-Connection (+)"]:::process
        Res1 --> RMS2["RMSNorm"]:::norm
        RMS2 --> FFN["SwiGLU FFN\n(d_model -> 4*d_model -> d_model)"]:::process
        FFN --> Res2["Skip-Connection (+)"]:::process
    end
    
    BlockStart --> TransformerBlock
    TransformerBlock --> FinalNorm["Финальный RMSNorm"]:::norm
    
    FinalNorm --> Head["LM Head\n(Linear: 768 -> 16000)"]:::out
    
    Head --> Logits["Logits\n(batch, seq_len, vocab_size)"]:::out
    Logits --> Loss["CrossEntropyLoss\n(сдвиг на 1 токен)"]:::out
```

### Расшифровка компонентов:
1. Token Embedding: Превращает ID токенов в векторы размером 768.
2. Dropout (0.1): Случайно зануляет 10% нейронов, чтобы модель не переобучалась.
3. Transformer Block (x16):
    - RMSNorm (до внимания): Нормализует вектор, чтобы обучение было стабильным.
    - Multi-Head Attention (12 голов): 12 независимых механизмов внимания. RoPE добавляет информацию о позиции токена прямо в вектор запроса/ключа (это лучше, чем классические позиционные эмбеддинги).
    - Skip-Connection (+): Прибавляет исходный вектор к результату внимания (чтобы градиент не затухал).
    - RMSNorm (до FFN): Еще одна нормализация.
    - SwiGLU FFN: Это не просто линейный слой. Он расширяет размерность до 4*768 = 3072, применяет активацию SwiGLU (которая умножает две проекции) и сжимает обратно до 768. Это дает лучшее качество, чем обычный ReLU.
    - Skip-Connection (+): Снова прибавляем исходный вектор.
4. Финальный RMSNorm: Нормализует выход перед головой.
5. LM Head: Линейный слой, который проецирует 768 обратно в 16000 (размер словаря). Это и есть наши логиты (вероятности следующего токена).
6. CrossEntropyLoss: Сравнивает предсказанные логиты с реальным следующим токеном (мы сдвигаем labels на 1).

### Как работает маска
```
┌─────────────────────────────────────────────────────────────────┐
│                    МАСКИ В ТРАНСФОРМЕРЕ                         │
└─────────────────────────────────────────────────────────────────┘

1. PACKED PT (document_ids задан)
   ┌──────────────────────────────────────────────────────────┐
   │ document_ids = [0, 0, 1, 1, 2]                           │
   │                                                          │
   │ mask_mod(b, h, q_idx, kv_idx):                           │
   │   is_causal = q_idx >= kv_idx                            │
   │   is_same_doc = document_ids[b, q_idx] == ...[b, kv_idx] │
   │   return is_causal & is_same_doc                         │
   │                                                          │
   │ Результат: block-diagonal causal маска                   │
   │ Токен из doc 1 видит ТОЛЬКО токены из doc 1 до него      │
   └──────────────────────────────────────────────────────────┘

2. SFT (attention_mask задан)
   ┌──────────────────────────────────────────────────────────┐
   │ attention_mask = [1, 1, 1, 0, 0]  (1=реальный, 0=padding)│
   │                                                          │
   │ mask_mod(b, h, q_idx, kv_idx):                           │
   │   is_causal = q_idx >= kv_idx                            │
   │   is_valid_q = attention_mask[b, q_idx] == 1             │
   │   is_valid_kv = attention_mask[b, kv_idx] == 1           │
   │   return is_causal & is_valid_q & is_valid_kv            │
   │                                                          │
   │ Результат: causal + padding маска                        │
   │ Padding токены не видят ничего и их никто не видит       │
   └──────────────────────────────────────────────────────────┘

3. ИНФЕРЕНС (ничего не задано)
   ┌──────────────────────────────────────────────────────────┐
   │ block_mask = None                                        │
   │ Используется F.scaled_dot_product_attention(is_causal=True)│
   │                                                          │
   │ Результат: обычная causal маска (Flash Attention)        │
   └──────────────────────────────────────────────────────────┘
```

### Точное количество параметров:
- **Token Embedding:** 12 288 000
- **Transformer Blocks (12 шт):** 113 264 640
- **Финальный RMSNorm:** 768
- **LM Head (tied):** 0 (связан с эмбеддингами)
- **Итого:** ~125 553 408 (≈125.5M)

---

## 4. Метод обучения (Training)
- **Функция потерь:** CrossEntropyLoss (сдвиг на 1 токен влево).
- **Оптимизатор:** Гибрид Muon + AdamW.
- **Точность:** bfloat16 (для экономии памяти) + gradient_checkpointing (если нужно).
- **Batch size:** 8 (с накоплением градиента до 32).
- **Количество эпох:** 3–5 (или пока loss не перестанет падать).

---

## 5. Этапы реализации 

### Pre-training
- **Цель:** Научить модель базовой структуре языка (грамматика, лексика, связность текста) на русском и английском. Это фундамент, на котором будут строиться все последующие этапы.
- **Данные:**
    - **Таргет токенов:** 100 000 000 
    - **Val доля:** 0.1
    - **Train таргет токенов:** 90 000 000
    - **Val таргет токенов:** 10 000 000
    - **Языки:** 
        - **RU**
            - **Доля:** 0.7
            - **Количество токенов:** 70 000 000
            - **Источники:**
                - **hf/FineWeb-2 (rus_Cyrl):** 
                    - **Доля:** 0.7
                    - **Количество токенов:** 49 000 000
                - **maxzt/RuHeritage-Corpus** 
                    - **Доля:** 0.3
                    - **Количество токенов:** 21 000 000
        - **EN**
            - **Доля языка:** 0.3
            - **Количество токенов:** 30 000 000
            - **Источники:**
                - **hf/FineWeb-Edu:** 
                    - **Доля внутри языка:** 0.7
                    - **Количество токенов:** 21 000 000
                - **NNEngine/TinyWay-Gutenberg-Clean** (формат JSONL, загрузка через `kind: hf`)
                    - **Доля:** 0.3
                    - **Количество токенов:** 9 000 000

- **Особенности:**  
    - **max_len: 2048:** 512
    - **batch_size:** 4
    - **gradient_accumulation_step:** 8
    - **max_steps:** 100 000
    - **warmup_steps:** 1500
    - **lr:** 0.0003
    - **min_lr:** 0.00003
    - **grad_clip_norm:** 1.0
    - **weight_decay:** 0.1
    - **eval_interval:** 500
    - **checkpoint_interval:** 5000
    - **muon_lr:** 0.003
    - **muon_weight_decay:** 0.0
    - **muon_momentum:** 0.95
---

### SFT (Supervised Fine-Tuning)
- **Цель:** Научить модель следовать инструкциям и отвечать на вопросы в формате диалога.
- **Данные:**
    - **Таргет токенов:** 500 000
    - **Источники:** 
        - **RU**
            - **Датасет 1:** 
                - **Доля токенов:** 
                - **Количество токенов:**
        - **EN**
            - **Датасет 1:** 
                - **Доля токенов:** 
                - **Количество токенов:**
- **Особенности:**  
    - **max_len: 2048:** 512
    - **batch_size:** 4
    - **gradient_accumulation_step:** 8
    - **max_steps:** 1000
    - **warmup_steps:** 10
    - **lr:** 0.00005
    - **min_lr:** 0.000005
    - **grad_clip_norm:** 1.0
    - **weight_decay:** 0.01
    - **eval_interval:** 50
    - **checkpoint_interval:** 100
    - **muon_lr:** 0.003
    - **muon_weight_decay:** 0.0
    - **muon_momentum:** 0.95 

---

### DPO (Direct Preference Optimization)
- **Цель:** Научить модель выбирать «хорошие» ответы вместо «плохих» (выравнивание по предпочтениям).
- **Данные:**
    - **Таргет токенов:** 2 000 000
    - **Источники:** 
        - **RU**
            - **Датасет 1:** 
                - **Доля токенов:** 
                - **Количество токенов:**
        - **EN**
            - **Датасет 1:** 
                - **Доля токенов:** 
                - **Количество токенов:**
- **Особенности:**  
    - **max_len: 2048:** 512
    - **batch_size:** 4
    - **gradient_accumulation_step:** 8
    - **max_steps:** 1000
    - **warmup_steps:** 10
    - **lr:** 0.000005
    - **min_lr:** 0.0000005
    - **grad_clip_norm:** 1.0
    - **weight_decay:** 0.0
    - **eval_interval:** 500
    - **checkpoint_interval:** 5000
    - **muon_lr:** 0.0003
    - **muon_weight_decay:** 0.0
    - **muon_momentum:** 0.95 

---

## 6. Результаты 

### Pre-training

---

### SFT (Supervised Fine-Tuning)

---

### DPO (Direct Preference Optimization)

---

## 7. Выводы