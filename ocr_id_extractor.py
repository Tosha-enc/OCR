"""
OCR удостоверений личности РК — улучшенная версия с расширенной постобработкой.
Удаляет лишние буквы (например, "ЕЕ" в конце отчества).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import re
import sys
from dataclasses import dataclass, asdict
from pathlib import Path

# Принудительно ставим UTF-8 для вывода казахских символов в Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

import cv2
import fitz  # PyMuPDF
import numpy as np
import pytesseract
from pytesseract import Output

# ------------------------------------------------------------
# НАСТРОЙКИ
# ------------------------------------------------------------
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
INPUT_FOLDER = r"C:\Users\Demo\OneDrive\Рабочий стол\OCR\pdfs"
OUTPUT_JSON = "extracted_ids.json"
PDF_DPI = 400
DEBUG_DIR = "debug_renders"
TEMPLATE_PATH = "template.json"
CONFIDENCE_THRESHOLD = 45.0      # ниже этого порога текстовые поля считаются мусором
RETRY_CONFIDENCE_THRESHOLD = 50.0  # порог для результатов повторного сканирования (выше, чтобы не брать мусор)
MIN_TEXT_LENGTH = 3              # минимальная длина осмысленного текста

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("id_ocr")

# Расширенный whitelist для текстовых полей (все казахские/русские буквы + дефис)
CYRILLIC_WHITELIST = (
    "АӘБВГҒДЕЁЖЗИЙКҚЛМНҢОӨПРСТУҰҮФХҺЦЧШЩЪЫІЬЭЮЯ"
    "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя"
    "-"
)

# Стартовые координаты (приблизительные – откалибруйте!)
DEFAULT_TEMPLATE = {
    "surname":     {"box": [40, 8,  95, 18],  "mode": "text"},
    "name":        {"box": [40, 20, 95, 30],  "mode": "text"},
    "patronymic":  {"box": [40, 32, 95, 42],  "mode": "text"},
    "birth_date":  {"box": [40, 44, 70, 52],  "mode": "digits_date"},
    "iin":         {"box": [5,  55, 45, 63],  "mode": "digits"},
    "doc_number":  {"box": [45, 55, 95, 63],  "mode": "digits"},
}


@dataclass
class IDFields:
    source_file: str = ""
    surname: str = ""
    name: str = ""
    patronymic: str = ""
    birth_date: str = ""
    iin: str = ""
    doc_number: str = ""
    field_confidence: dict = None
    raw_text_fallback: str = ""


# ------------------------------------------------------------
# УЛУЧШЕННАЯ ПРЕДОБРАБОТКА
# ------------------------------------------------------------
def unsharp_mask(image: np.ndarray, kernel_size: tuple = (5, 5), sigma: float = 1.0, amount: float = 1.0) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, kernel_size, sigma)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)


def preprocess_field(gray: np.ndarray) -> np.ndarray:
    gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = unsharp_mask(gray, (5, 5), 1.0, 1.5)
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 15, 8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    return binary


def deskew(gray: np.ndarray) -> np.ndarray:
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 50:
        return gray
    angle = cv2.minAreaRect(coords)[-1]
    angle = -(90 + angle) if angle < -45 else -angle
    if abs(angle) < 0.3 or abs(angle) > 15:
        return gray
    h, w = gray.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(gray, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def find_card_bbox(img_bgr: np.ndarray) -> tuple[int, int, int, int]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    median = np.median(gray)
    lower = int(max(0, 0.66 * median))
    upper = int(min(255, 1.33 * median))
    edges = cv2.Canny(gray, lower, upper)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = img_bgr.shape[:2]
        return 0, 0, w, h

    h, w = img_bgr.shape[:2]
    page_area = h * w
    best_box = None
    best_area = 0
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.2 * page_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / bh if bh != 0 else 0
        if 1.4 < aspect < 1.8 and area > best_area:
            best_area = area
            best_box = (x, y, x + bw, y + bh)

    if best_box is None or best_area < 0.15 * page_area:
        return 0, 0, w, h
    return best_box


def crop_field(card_bgr: np.ndarray, box_pct: list[float], expand_pct: float = 0.0) -> np.ndarray:
    h, w = card_bgr.shape[:2]
    x0, y0, x1, y1 = box_pct

    # Расширение области кадрирования (в процентах от размера поля)
    if expand_pct > 0:
        margin_x = (x1 - x0) * expand_pct / 100
        margin_y = (y1 - y0) * expand_pct / 100
        x0 = max(0.0, x0 - margin_x)
        y0 = max(0.0, y0 - margin_y)
        x1 = min(100.0, x1 + margin_x)
        y1 = min(100.0, y1 + margin_y)

    px0, px1 = int(w * x0 / 100), int(w * x1 / 100)
    py0, py1 = int(h * y0 / 100), int(h * y1 / 100)
    crop = card_bgr[py0:py1, px0:px1]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    target_height = 40
    scale = max(1.0, target_height / max(gray.shape[0], 1))
    if scale > 1.0:
        new_w = int(gray.shape[1] * scale)
        new_h = int(gray.shape[0] * scale)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    return preprocess_field(gray)


def preprocess_field_simple(gray: np.ndarray) -> np.ndarray:
    """Упрощённая бинаризация для повторного сканирования."""
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def crop_field_raw(card_bgr: np.ndarray, box_pct: list[float], expand_pct: float = 0.0) -> np.ndarray:
    """Кадрирует и возвращает простое бинаризованное изображение (без CLAHE/адаптивной пороговой)."""
    h, w = card_bgr.shape[:2]
    x0, y0, x1, y1 = box_pct

    if expand_pct > 0:
        margin_x = (x1 - x0) * expand_pct / 100
        margin_y = (y1 - y0) * expand_pct / 100
        x0 = max(0.0, x0 - margin_x)
        y0 = max(0.0, y0 - margin_y)
        x1 = min(100.0, x1 + margin_x)
        y1 = min(100.0, y1 + margin_y)

    px0, px1 = int(w * x0 / 100), int(w * x1 / 100)
    py0, py1 = int(h * y0 / 100), int(h * y1 / 100)
    crop = card_bgr[py0:py1, px0:px1]

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    target_height = 40
    scale = max(1.0, target_height / max(gray.shape[0], 1))
    if scale > 1.0:
        new_w = int(gray.shape[1] * scale)
        new_h = int(gray.shape[0] * scale)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    return preprocess_field_simple(gray)


# ------------------------------------------------------------
# ПОСТОБРАБОТКА ТЕКСТА (УДАЛЕНИЕ ЛИШНИХ БУКВ)
# ------------------------------------------------------------
def clean_text_field(text: str) -> str:
    """
    Очищает текстовое поле от мусора:
    - оставляет только разрешённые кириллические символы и дефис
    - удаляет повторяющиеся буквы в конце (если они идут подряд)
    - удаляет ведущие/хвостовые дефисы (мусор вроде "-Шы")
    - удаляет цифры и спецсимволы
    - приводит к нормальному виду (убирает лишние пробелы)
    """
    # Оставляем только разрешённые символы
    allowed = re.compile(f'[^{CYRILLIC_WHITELIST}]')
    text = allowed.sub('', text)

    # Убираем повторяющиеся буквы в конце (например, "ДАНИЯРҰЛЫЕЕ" -> "ДАНИЯРҰЛЫ")
    if len(text) > 1:
        last_char = text[-1]
        count = 0
        for i in range(len(text)-1, -1, -1):
            if text[i] == last_char:
                count += 1
            else:
                break
        # Если повторов больше 1, удаляем их все (оставляем только один экземпляр)
        if count > 1:
            text = text[:-count] + last_char

    # Убираем ведущие и хвостовые дефисы (мусор вроде "-Шы" -> "Шы" -> потом отсеется)
    text = text.strip('-')

    # Убираем лишние пробелы
    text = ' '.join(text.split())

    # Если в тексте нет ни одной буквы — это мусор
    if not re.search(r'[А-Яа-яӘҒҚҢӨҰҮҺІәғқңөұүһі]', text):
        return ""

    # Если текст стал слишком коротким после чистки — мусор
    if len(text) < MIN_TEXT_LENGTH:
        return ""

    return text


# ------------------------------------------------------------
# OCR С УЛУЧШЕННЫМИ СТРАТЕГИЯМИ И ПОСТОБРАБОТКОЙ
# ------------------------------------------------------------
def _run_ocr(image: np.ndarray, whitelist: str, lang: str, psm_list: list[int]) -> tuple[str, float]:
    """Пытается распознать текст с заданными PSM, возвращает (текст, уверенность)."""
    best_text = ""
    best_conf = 0.0
    for psm in psm_list:
        config = f'--oem 3 --psm {psm} -c "tessedit_char_whitelist={whitelist}"'
        try:
            data = pytesseract.image_to_data(image, lang=lang, config=config, output_type=Output.DICT)
            confs = [float(c) for c in data.get("conf", []) if c not in ("-1", -1)]
            avg_conf = sum(confs) / len(confs) if confs else 0.0
            text = pytesseract.image_to_string(image, lang=lang, config=config).strip()
        except pytesseract.TesseractError as e:
            log.warning("OCR ошибка (psm=%d, lang=%s): %s", psm, lang, e)
            continue
        if avg_conf > best_conf or (not best_text and text):
            best_text = text
            best_conf = avg_conf
    return best_text, best_conf


def ocr_field(image: np.ndarray, mode: str, lang: str) -> tuple[str, float]:
    """Распознаёт поле с primary PSM (7,8) и fallback PSM (3,6,11) если пусто."""
    if mode in ("digits", "digits_date"):
        whitelist = "0123456789" if mode == "digits" else "0123456789."
        use_lang = "eng"
    else:
        whitelist = CYRILLIC_WHITELIST
        use_lang = lang

    # Primary: PSM 7 (single line) и 8 (single word)
    best_text, best_conf = _run_ocr(image, whitelist, use_lang, [7, 8])

    # Fallback 1: если raw-текст пуст — пробуем другие PSM
    if not best_text:
        fallback_psms = [3, 6] if mode != "text" else [3, 6, 11]
        log.info("  Primary PSM пуст, пробую fallback PSM %s (mode=%s)", fallback_psms, mode)
        text, conf = _run_ocr(image, whitelist, use_lang, fallback_psms)
        if text:
            best_text, best_conf = text, conf

    # Постобработка в зависимости от режима
    if mode == "text":
        best_text = clean_text_field(best_text)
        # Fallback 2: если после чистки стало пусто (primary вернул мусор) — пробуем fallback PSMs
        if not best_text and best_conf > 0:
            fallback_psms = [3, 6, 11]
            log.info("  Primary дал мусор, пробую fallback PSM %s", fallback_psms)
            text, conf = _run_ocr(image, whitelist, use_lang, fallback_psms)
            best_text = clean_text_field(text)
            best_conf = conf if best_text else 0.0
        if not best_text:
            best_conf = 0.0
    elif mode == "digits":
        best_text = re.sub(r'[^0-9]', '', best_text)
    elif mode == "digits_date":
        best_text = re.sub(r'[^0-9.]', '', best_text)
        best_text = re.sub(r'[/\s]+', '.', best_text)

    return best_text, round(best_conf, 1)


# ------------------------------------------------------------
# ОСТАЛЬНЫЕ ФУНКЦИИ
# ------------------------------------------------------------
def save_calibration_grid(card_bgr: np.ndarray, out_path: Path) -> None:
    img = card_bgr.copy()
    h, w = img.shape[:2]
    for pct in range(0, 101, 5):
        x = int(w * pct / 100)
        y = int(h * pct / 100)
        color = (0, 0, 255) if pct % 10 == 0 else (0, 200, 255)
        cv2.line(img, (x, 0), (x, h), color, 1)
        cv2.line(img, (0, y), (w, y), color, 1)
        if pct % 10 == 0:
            cv2.putText(img, f"{pct}", (x + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(img, f"{pct}", (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    cv2.imwrite(str(out_path), img)
    log.info("Сетка калибровки сохранена: %s", out_path)


def is_valid_iin(iin: str) -> bool:
    if not re.fullmatch(r"\d{12}", iin):
        return False
    digits = [int(d) for d in iin]
    w1 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    c = sum(d * w for d, w in zip(digits[:11], w1)) % 11
    if c == 10:
        w2 = [3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2]
        c = sum(d * w for d, w in zip(digits[:11], w2)) % 11
        if c == 10:
            return False
    return c == digits[11]


def find_valid_iin_in_text(text: str) -> str:
    for candidate in re.findall(r"\d{12}", text.replace(" ", "")):
        if is_valid_iin(candidate):
            return candidate
    return ""


def render_page(pdf_path: Path, dpi: int) -> np.ndarray | None:
    doc = fitz.open(str(pdf_path))
    try:
        page = doc.load_page(0)
        matrix = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=matrix)
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        if pix.n == 4:
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    finally:
        doc.close()


def process_pdf(pdf_path: Path, template: dict, lang: str, dpi: int, debug_dir: Path) -> IDFields | None:
    img = render_page(pdf_path, dpi)
    if img is None:
        log.error("Не удалось отрисовать %s", pdf_path)
        return None

    x0, y0, x1, y1 = find_card_bbox(img)
    card = img[y0:y1, x0:x1]

    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    gray = deskew(gray)
    card = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    file_debug_dir = debug_dir / pdf_path.stem
    file_debug_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(file_debug_dir / "card.jpg"), card)

    fields = {}
    confidences = {}
    for field_name, spec in template.items():
        crop = crop_field(card, spec["box"])
        cv2.imwrite(str(file_debug_dir / f"field_{field_name}.jpg"), crop)
        text, conf = ocr_field(crop, spec["mode"], lang)
        fields[field_name] = text
        confidences[field_name] = conf

    # ---- ОТСЕИВАНИЕ МУСОРА В ТЕКСТОВЫХ ПОЛЯХ ----
    for field_name in ["surname", "name", "patronymic"]:
        if field_name in fields:
            if (confidences.get(field_name, 0) < CONFIDENCE_THRESHOLD or
                len(fields[field_name].strip()) < MIN_TEXT_LENGTH):
                fields[field_name] = ""
                confidences[field_name] = 0.0

    # ---- ПОВТОРНОЕ СКАНИРОВАНИЕ ПУСТЫХ ТЕКСТОВЫХ ПОЛЕЙ ----
    for field_name in ["surname", "name", "patronymic"]:
        if not fields.get(field_name, "").strip():
            log.info("  Повторное сканирование %s (было пусто)...", field_name)
            spec = template.get(field_name)
            if not spec:
                continue

            # Попытка 1: расширенный crop + fallback PSM
            crop = crop_field(card, spec["box"], expand_pct=20)
            cv2.imwrite(str(file_debug_dir / f"field_{field_name}_retry1.jpg"), crop)
            text, conf = ocr_field(crop, spec["mode"], lang)
            if text and conf >= RETRY_CONFIDENCE_THRESHOLD:
                fields[field_name] = text
                confidences[field_name] = conf
                log.info("    Успех (расширенный crop): %s (conf=%.1f)", text, conf)
                continue

            # Попытка 2: простая бинаризация + расширенный crop
            crop_raw = crop_field_raw(card, spec["box"], expand_pct=20)
            cv2.imwrite(str(file_debug_dir / f"field_{field_name}_retry2.jpg"), crop_raw)
            text, conf = ocr_field(crop_raw, spec["mode"], lang)
            if text and conf >= RETRY_CONFIDENCE_THRESHOLD:
                fields[field_name] = text
                confidences[field_name] = conf
                log.info("    Успех (простая бинаризация): %s (conf=%.1f)", text, conf)
                continue

            log.info("    Не удалось распознать %s после повторных попыток", field_name)

    # Фолбэк по ИИН
    full_text = ""
    if not is_valid_iin(fields.get("iin", "")):
        full_text = pytesseract.image_to_string(
            preprocess_field(cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)),
            lang="eng", config="--oem 3 --psm 6",
        )
        found = find_valid_iin_in_text(full_text)
        if found:
            fields["iin"] = found
            confidences["iin"] = 99.0

    return IDFields(
        source_file=pdf_path.name,
        surname=fields.get("surname", ""),
        name=fields.get("name", ""),
        patronymic=fields.get("patronymic", ""),
        birth_date=fields.get("birth_date", ""),
        iin=fields.get("iin", ""),
        doc_number=fields.get("doc_number", ""),
        field_confidence=confidences,
        raw_text_fallback=full_text,
    )


def load_or_create_template(path: Path) -> dict:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_TEMPLATE, f, ensure_ascii=False, indent=2)
    log.info("Создан стартовый шаблон координат: %s (координаты ПРИБЛИЗИТЕЛЬНЫЕ, откалибруйте!)", path)
    return DEFAULT_TEMPLATE


def main():
    parser = argparse.ArgumentParser(description="OCR удостоверений личности РК (улучшенная точность)")
    parser.add_argument("--input", default=INPUT_FOLDER)
    parser.add_argument("--output", default=OUTPUT_JSON)
    parser.add_argument("--dpi", type=int, default=PDF_DPI)
    parser.add_argument("--lang", default="kaz+rus", help="Языки для Tesseract (например, kaz+rus, rus, kaz)")
    parser.add_argument("--tesseract-path", default=TESSERACT_PATH)
    parser.add_argument("--template", default=TEMPLATE_PATH)
    parser.add_argument("--calibrate", action="store_true",
                         help="Сохранить первую карту с процентной сеткой для подбора координат и выйти")
    args = parser.parse_args()

    pytesseract.pytesseract.tesseract_cmd = args.tesseract_path

    try:
        available_langs = pytesseract.get_languages()
        log.info("Доступные языки Tesseract: %s", available_langs)
    except Exception:
        available_langs = []
        log.warning("Не удалось получить список языков Tesseract, продолжаем с указанным lang.")

    lang = args.lang
    if 'kaz' in lang and 'kaz' not in available_langs:
        log.warning("Язык 'kaz' не найден. Переключаемся на 'rus'.")
        lang = lang.replace('kaz', 'rus').replace('++', '+').strip('+')
        if not lang:
            lang = 'rus'

    input_dir = Path(args.input)
    if not input_dir.exists():
        log.warning("Папка %s не найдена.", input_dir)
        return

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        log.warning("В папке нет PDF-файлов.")
        return

    debug_dir = Path(DEBUG_DIR)
    debug_dir.mkdir(exist_ok=True)

    if args.calibrate:
        img = render_page(pdf_files[0], args.dpi)
        x0, y0, x1, y1 = find_card_bbox(img)
        card = img[y0:y1, x0:x1]
        save_calibration_grid(card, debug_dir / "calibration_grid.jpg")
        load_or_create_template(Path(args.template))
        log.info(
            "Откройте debug_renders/calibration_grid.jpg, определите проценты для каждого поля "
            "и впишите их в %s, затем запустите скрипт без --calibrate.", args.template
        )
        return

    template = load_or_create_template(Path(args.template))

    log.info("Найдено %d PDF-файлов. Начинаю обработку...", len(pdf_files))
    results = []

    for pdf_file in pdf_files:
        log.info("Обрабатываю: %s", pdf_file.name)
        data = process_pdf(pdf_file, template, lang, args.dpi, debug_dir)
        if data is None:
            continue

        d = asdict(data)
        print("=" * 45)
        print(f"  Тегі:         {d['surname']:<30}")
        print(f"  Аты:          {d['name']:<30}")
        print(f"  Әкесінің аты: {d['patronymic']:<30}")
        print(f"  Туған күні:   {d['birth_date']:<30}")
        print(f"  ЖСН:          {d['iin']:<30}")
        print(f"  Номер удост.: {d['doc_number']:<30}")
        print("-" * 45)
        print(f"  Confidence:   {d['field_confidence']}")
        results.append(d)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    log.info("Готово. Обработано %d документов. Результат: %s", len(results), args.output)


if __name__ == "__main__":
    main()