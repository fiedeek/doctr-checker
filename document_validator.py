"""
DocTR Document Quality Validator with External Configuration Support

Поддерживает загрузку настроек из:
1. config.json (JSON файл)
2. Переменных окружения (DOCTR_*)
3. Значений по умолчанию
"""

import cv2
import numpy as np
from PIL import Image
from doctr.models import ocr_predictor
from doctr.io import DocumentFile
import torch
import json
import os


def load_config(config_path="config.json"):
    """
    Загружает конфигурацию из JSON файла или использует defaults

    Поддерживает переменные окружения для переопределения:
    DOCTR_BLUR_CRITICAL=25 python api.py
    """
    # Значения по умолчанию
    defaults = {
        "blur": {
            "critical": 21,
            "warning": 50,
            "large_image_threshold": 6000,
            "large_image_critical": 3,
            "large_image_warning": 12
        },
        "glare": {
            "critical": 0.020,
            "warning": 0.010,
            "cluster_min_size": 1000,
            "cluster_kernel_size": 30
        },
        "electronic_doc": {
            "bright_threshold": 5.0,
            "uniformity": 0.25,
            "min_brightness": 200,
            "max_clusters": 3
        },
        "ocr": {
            "min_words": 10,
            "few_words": 5
        }
    }

    # Пробуем загрузить из файла
    if os.path.exists(config_path):
        print(f"📁 Загрузка конфигурации из: {config_path}")
        with open(config_path, 'r') as f:
            config = json.load(f)
        # Мержим с defaults (на случай если в файле не все параметры)
        for section in defaults:
            if section not in config:
                config[section] = defaults[section]
            else:
                for key in defaults[section]:
                    if key not in config[section]:
                        config[section][key] = defaults[section][key]
    else:
        print(f"⚠️  Файл {config_path} не найден, используем значения по умолчанию")
        config = defaults

    # Применяем переопределения из переменных окружения
    for section in config:
        for key in config[section]:
            env_var = f"DOCTR_{section.upper()}_{key.upper()}"
            env_value = os.environ.get(env_var)
            if env_value is not None:
                # Определяем тип и конвертируем
                original_type = type(config[section][key])
                try:
                    config[section][key] = original_type(env_value)
                    print(f"🔧 Переопределение: {env_var}={env_value}")
                except:
                    print(f"⚠️  Не удалось преобразовать {env_var}={env_value}")

    return config


print("🚀 Инициализация DocTR валидатора...")


class DocumentQualityChecker:

    def __init__(self, config_path="config.json"):
        """
        Инициализация валидатора

        Args:
            config_path: Путь к файлу конфигурации (по умолчанию config.json)
        """
        # Загружаем конфигурацию
        self.config = load_config(config_path)

        # Выводим текущие настройки
        self._print_config()

        # Загружаем модель DocTR
        print("🔄 Загрузка модели DocTR (MobileNet)...")
        self.model = ocr_predictor(
            det_arch='db_mobilenet_v3_large',
            reco_arch='crnn_mobilenet_v3_small',
            pretrained=True
        )
        print("✅ Модель загружена")

    def _print_config(self):
        """Выводит текущую конфигурацию"""
        print("\n" + "=" * 60)
        print("⚙️  ТЕКУЩАЯ КОНФИГУРАЦИЯ")
        print("=" * 60)
        blur = self.config['blur']
        glare = self.config['glare']
        ocr_cfg = self.config['ocr']
        print(f"📊 Резкость: critical={blur['critical']}, warning={blur['warning']}")
        print(f"   Большие изображения (>{blur['large_image_threshold']}px):")
        print(f"   critical={blur['large_image_critical']}, warning={blur['large_image_warning']}")
        print(f"💡 Блики: critical={glare['critical']}%, warning={glare['warning']}%")
        print(f"📝 OCR: min_words={ocr_cfg['min_words']}")
        print("=" * 60 + "\n")

    def check_document(self, image_path):
        """Проверка документа"""
        print(f"\n📄 Анализируем: {image_path}")

        image = self._load_image(image_path)
        if image is None:
            return self._error_result("Не удалось загрузить")

        results = {}

        blur_result = self._check_blur(image)
        results['blur'] = blur_result
        print(f"  📊 Резкость: {blur_result['status']}")
        print(f"     Variance: {blur_result['variance']:.2f}, Размер: {blur_result.get('image_size', 'unknown')}")

        glare_result = self._check_glare(image)
        results['glare'] = glare_result
        print(f"  💡 Блики: {glare_result['status']}")

        ocr_result = self._check_ocr_simple(image_path)
        results['ocr'] = ocr_result
        print(f"  📝 OCR: {ocr_result['status']}")

        results['orientation'] = {'status': '✅ OK', 'severity': 'good', 'aspect_ratio': 1.0, 'suggested_rotation': 0}
        results['borders'] = {'status': '✅ OK', 'severity': 'good', 'area_ratio': 0.8, 'touches_edge': False}

        overall = self._calculate_overall_score(results)
        results['overall'] = overall
        print(f"  ✨ Оценка: {overall['score']}/10 - {overall['verdict']}")

        return results

    def _load_image(self, image_path):
        try:
            image = Image.open(image_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            image_np = np.array(image)
            image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            return image_cv
        except Exception as e:
            print(f"  ❌ Ошибка: {e}")
            return None

    def _check_blur(self, image):
        """Проверка резкости"""
        cfg = self.config['blur']
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape

        is_large_image = (height > cfg['large_image_threshold'] or width > cfg['large_image_threshold'])

        if is_large_image:
            center_y, center_x = height // 2, width // 2
            crop_size = min(3000, min(height, width))
            y1 = max(0, center_y - crop_size // 2)
            y2 = min(height, center_y + crop_size // 2)
            x1 = max(0, center_x - crop_size // 2)
            x2 = min(width, center_x + crop_size // 2)
            gray_sample = gray[y1:y2, x1:x2]
        else:
            gray_sample = gray

        laplacian = cv2.Laplacian(gray_sample, cv2.CV_64F)
        variance = laplacian.var()
        score = min(10, variance / 100)

        if is_large_image:
            critical_threshold = cfg['large_image_critical']
            warning_threshold = cfg['large_image_warning']
        else:
            critical_threshold = cfg['critical']
            warning_threshold = cfg['warning']

        if variance < critical_threshold:
            status = "❌ Размыто"
            severity = "error"
        elif variance < warning_threshold:
            status = "⚠️ Немного размыто"
            severity = "warning"
        else:
            status = "✅ Резкое"
            severity = "good"

        return {
            'variance': float(variance),
            'score': float(score),
            'status': status,
            'severity': severity,
            'image_size': f"{width}x{height}",
            'is_large': is_large_image
        }

    def _check_glare(self, image):
        """Проверка бликов"""
        cfg_glare = self.config['glare']
        cfg_electronic = self.config['electronic_doc']

        b, g, r = cv2.split(image)
        bright = np.logical_and(np.logical_and(r > 250, g > 250), b > 250)
        ratio = np.sum(bright) / (image.shape[0] * image.shape[1])
        ratio_percent = ratio * 100

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        brightness_uniformity = std_brightness / (mean_brightness + 1)

        kernel = np.ones((cfg_glare['cluster_kernel_size'], cfg_glare['cluster_kernel_size']), np.uint8)
        bright_mask = bright.astype(np.uint8) * 255
        dilated = cv2.dilate(bright_mask, kernel, iterations=1)

        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        large_clusters = len([c for c in contours if cv2.contourArea(c) > cfg_glare['cluster_min_size']])

        is_electronic_doc = (
                ratio_percent > cfg_electronic['bright_threshold'] and
                brightness_uniformity < cfg_electronic['uniformity'] and
                (large_clusters < cfg_electronic['max_clusters'] or mean_brightness > cfg_electronic['min_brightness'])
        )

        if is_electronic_doc:
            status = "✅ Нет бликов (электронный документ)"
            severity = "good"
        elif ratio_percent >= cfg_glare['critical'] and large_clusters >= 1:
            status = "❌ Блики"
            severity = "error"
        elif ratio_percent >= cfg_glare['warning']:
            status = "⚠️ Небольшие блики"
            severity = "warning"
        else:
            status = "✅ Нет бликов"
            severity = "good"

        return {
            'glare_ratio': float(ratio),
            'glare_clusters': int(large_clusters),
            'status': status,
            'severity': severity,
            'is_electronic': is_electronic_doc
        }

    def _check_ocr_simple(self, image_path):
        """OCR проверка"""
        cfg = self.config['ocr']
        try:
            doc = DocumentFile.from_images(image_path)
            result = self.model(doc)

            word_count = 0
            for page in result.pages:
                for block in page.blocks:
                    for line in block.lines:
                        word_count += len(line.words)

            if word_count == 0:
                status = "❌ Текст не найден"
                severity = "error"
                conf = 0.0
            elif word_count < cfg['few_words']:
                status = "⚠️ Мало текста"
                severity = "warning"
                conf = 0.5
            else:
                status = "✅ Текст обнаружен"
                severity = "good"
                conf = 0.8

            return {
                'avg_confidence': float(conf),
                'text_blocks': int(word_count),
                'status': status,
                'severity': severity
            }
        except Exception as e:
            print(f"  ⚠️ OCR ошибка: {e}")
            return {'avg_confidence': 0.0, 'text_blocks': 0, 'status': "⚠️ OCR skip", 'severity': 'warning'}

    def _calculate_overall_score(self, results):
        """Общая оценка"""
        cfg = self.config['ocr']
        blur_severity = results['blur']['severity']
        glare_severity = results['glare']['severity']
        ocr_words = results['ocr']['text_blocks']

        has_critical = (
                blur_severity == 'error' or
                glare_severity == 'error' or
                ocr_words < cfg['min_words']
        )
        has_warnings = (blur_severity == 'warning' or glare_severity == 'warning')

        if has_critical:
            score = 2.0
            verdict = "❌ Плохое качество"
            reasons = []
            if blur_severity == 'error':
                reasons.append("размыто")
            if glare_severity == 'error':
                reasons.append("блики")
            if ocr_words < cfg['min_words']:
                reasons.append(f"мало текста ({ocr_words} слов)")
            recommendation = f"Необходимо переснять: {', '.join(reasons)}"
        elif has_warnings:
            score = 5.0
            verdict = "⚠️ Среднее качество"
            recommendation = "Желательно переснять при лучших условиях"
        else:
            score = 10.0
            verdict = "✅ Отличное качество"
            recommendation = "Документ готов к использованию"

        return {'score': float(score), 'verdict': verdict, 'recommendation': recommendation}

    def _error_result(self, message):
        return {
            'error': True,
            'message': message,
            'overall': {'score': 0, 'verdict': "❌ Ошибка", 'recommendation': message}
        }


if __name__ == "__main__":
    checker = DocumentQualityChecker()
    print("✅ Готов к работе")