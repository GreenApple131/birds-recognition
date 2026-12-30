# Сценарій демо-відео

> **Мета документа:** записати демо за один вечір: що показати, що сказати, що написати в описі. · **Для кого:** автор. · **Пов'язані документи:** [08-detailed-plan](08-detailed-plan.md) (P7-T9), [README](../README.md)

**Для кого відео:** рекрутер або інженер, який уперше бачить проєкт і може закрити вкладку через 20 секунд. Тому птах і 3D — на самому початку, а архітектура — наприкінці.

**Тривалість:** 2:22. Голос українською, субтитри англійською.

## Відеоряд уже знято

Лежить у `~/Movies/birdsound-demo/`, у git його немає. Знято 2026-12-30 на локальному сайті з моделлю `cnn-0.2.0`, за таблицею нижче, зі співом птахів, але без голосу.

| Файл | Що це |
|---|---|
| `birdsound-demo.mp4` | Відео 1920×1080, 60 кадрів за секунду |
| `voice.uk.srt` | Текст для озвучки з часом кожної фрази |
| `subtitles.en.srt` | Англійські субтитри |
| `description.txt` | Опис для YouTube |

**Лишилося озвучити.** У iMovie: перетягнути відео на шкалу, натиснути V і читати `voice.uk.srt`. Під час фраз спів зробити тихішим, у паузах лишити як є. Субтитри додати вже на YouTube: «Субтитри» → «Завантажити файл» → із часовими мітками.

Знімати самому треба, лише якщо зміниться сайт. Відмінності готового відео від таблиці: перша сцена починається з шостої секунди співу (на початку траєкторія ще порожня), а список «інший вид…» не розкривається.

## Якщо знімати заново

1. `make up`, відкрити http://localhost:8000.
2. **Перевірити модель:** унизу сторінки будь-якого результату має бути «Модель cnn-0.2.0».
3. **Підготувати файл:** скопіювати `ml/data/audio/xc/luscinia_luscinia/XC1002285.mp3` на робочий стіл під тим самим ім'ям. Номер у назві показує, звідки запис.
4. **Пройти весь шлях один раз без запису.** Після запуску перший аналіз може бути повільнішим, а потім ти знатимеш, де що натискати. Ліміт — 20 завантажень на годину, на кілька дублів вистачить.
5. **Вкладки, по порядку:** головна сторінка; http://localhost:8000/species/luscinia_luscinia/3d#trajectory; README на GitHub, розділ «Результати».
6. **Прибрати зайве:** вікно браузера без закладок і чужих вкладок, сповіщення вимкнено («Не турбувати»). Масштаб сторінки 125 %, щоб текст читався з телефона.
7. **Чим писати:** [OBS](https://obsproject.com), джерело «Запис екрана macOS»: воно вміє брати і звук комп'ютера. Кадр 1920×1080, 60 кадрів за секунду, щоб 3D рухалося плавно. **Спершу 10 секунд проби:** чи чути птаха.

Голос краще записати окремо, вже під готову картинку: можна помилятися скільки завгодно.

## Сцени

| Час | На екрані | Голос | English subtitles |
|---|---|---|---|
| **0:00–0:12** | Траєкторія соловейка на весь екран, грає спів. Повільно повернути сцену | *(4 секунди лише спів)* Так виглядає спів соловейка. А цей сайт за записом каже, хто співає і коли саме. | This is what a nightingale's song looks like. This site listens to a recording and tells you who is singing, and when. |
| **0:12–0:28** | Головна сторінка. Вибрати файл, увімкнути на 3 секунди, натиснути «Дізнатися, хто співає» | Завантажую хвилинний запис. Він із тестового набору: модель ніколи не чула записів цієї людини. | I upload a one-minute recording from the test set. The model has never heard anything by this recordist. |
| **0:28–0:36** | «Слухаємо запис», потім результат. **Не вирізати:** швидкість видно лише без монтажу | Аналіз іде у фоні, хвилина звуку займає близько двох секунд. | The analysis runs in the background. A minute of audio takes about two seconds. |
| **0:36–1:00** | «Чути 1 вид», «Соловейко східний». Натиснути на спектрограму біля 0:20, дати пограти 6–8 секунд | Соловейко східний, впевненість висока. Смужка показує, коли він співає. Натискаю на будь-який момент — і чую саме його. | Thrush Nightingale, high confidence. The bar shows when it sings. I can click any moment and hear it. |
| **1:00–1:10** | Натиснути ✓ біля проміжку, з'являється «Дякуємо!». Показати список «інший вид…» | Якщо модель помилилася, її можна виправити. Відповіді збираються для майбутнього навчання. | If the model is wrong, you can correct it. The answers are collected for future training. |
| **1:10–1:20** | Натиснути назву виду: сторінка з фото й описом. Далі — «Подивитися спів у 3D» | У кожного з п'ятнадцяти видів є своя сторінка: фото, опис і приклад співу. | Each of the 15 species has a page with a photo, a description and an example of its song. |
| **1:20–1:42** | «Рельєф», увімкнути звук, покрутити. На 1:32 — «Траєкторія» | Рельєф: що гучніший звук, то вища гора. *(пауза, спів)* А це траєкторія за тембром, висотою і гучністю. Однакові фрази малюють однакові петлі. | Landscape: the louder the sound, the higher the mountain. Path: timbre, pitch and loudness. Repeated phrases trace the same loops. |
| **1:42–2:05** | README, таблиця результатів. Прокрутити до «Чого модель не вміє» | На сайті — ResNet18, донавчена на співах птахів. На записах незнайомих їй авторів F1 — 0.88, перша власна мережа мала 0.76. Слабкі місця теж записано: наприклад, крики чорного дрозда. | The site runs a ResNet18 fine-tuned on birdsong. On recordings by people it has never heard, F1 is 0.88; my first own network scored 0.76. The weak spots are listed too, such as blackbird calls. |
| **2:05–2:17** | README, схема | Спектрограму для навчання й для сайту рахує той самий код. Далі FastAPI, черга Celery і ONNX Runtime. | The same code computes spectrograms for training and for the site. Then FastAPI, a Celery queue and ONNX Runtime. |
| **2:17–2:22** | Назва й адреса репозиторію: `github.com/GreenApple131/birds-recognition` | Код і всі звіти — на GitHub. | The code and all the reports are on GitHub. |

**Якщо треба коротше за 1:30:** прибрати сцени 1:00–1:20 і 2:05–2:17.

## Чого не робити

- **Не брати інші записи без перевірки ліцензії.** Літери ND («без похідних») забороняють показувати запис обробленим, тобто й у цьому відео. Обидва записи зі сценарію можна.
- **Не вмикати монетизацію і не додавати чужу музику:** ліцензії записів некомерційні.
- **Не показувати `.env`, термінал із ключами і свою пошту** (сторінка входу для демо не потрібна).

## Публікація

YouTube, доступ «Для тих, хто має посилання» (unlisted). Назва: `BirdSound ID: which bird is singing, and when`.

Опис (автори й ліцензії обов'язкові):

```text
BirdSound ID listens to a recording and tells you which bird is singing, and when.
PyTorch, ONNX Runtime, FastAPI, Celery, HTMX, WebGL2.
Code: https://github.com/GreenApple131/birds-recognition

Recordings (xeno-canto):
- Luscinia luscinia, Bjarne Verhaeghe, XC1002285, https://xeno-canto.org/1002285, CC BY-NC-SA 4.0
- Luscinia luscinia, PE Svahn, XC213959, https://xeno-canto.org/213959, CC BY-NC-SA 4.0
Changes: excerpts; shown as spectrograms and in 3D with the quiet background removed.
Photo: Dion Art, Wikimedia Commons, CC BY-SA 4.0, resized:
https://commons.wikimedia.org/wiki/File:%D0%92%D0%BE%D1%81%D1%82%D0%BE%D1%87%D0%BD%D1%8B%D0%B9_%D1%81%D0%BE%D0%BB%D0%BE%D0%B2%D0%B5%D0%B9_(Luscinia_luscinia),_%D0%91%D0%B8%D1%82%D1%86%D0%B5%D0%B2%D1%81%D0%BA%D0%B8%D0%B9_%D0%BB%D0%B5%D1%81.jpg

This video: CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/
The photo stays under its own licence.
```

Після публікації: посилання — на початок [README.md](../README.md) і [README.en.md](../README.en.md), P7-T9 у [ROADMAP](../ROADMAP.md) — ✅.
