"""
FastAPI REST API для проверки качества документов
Использует DocTR валидатор

Установка:
    pip install fastapi uvicorn python-multipart

Запуск:
    uvicorn api:app --host 0.0.0.0 --port 8000

API Endpoints:
    POST /validate - Проверка одного документа
    POST /validate-batch - Проверка нескольких документов (до 20)
    GET /health - Проверка работоспособности
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import List, Optional
from pydantic import BaseModel
import tempfile
import os
from datetime import datetime

from document_validator import DocumentQualityChecker

# Инициализация FastAPI
app = FastAPI(
    title="DocTR Document Quality API",
    description="API для проверки качества документов: резкость, блики, OCR",
    version="1.0.0"
)

# CORS для фронтенда
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # В продакшене укажите конкретные домены
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Инициализация валидатора при старте
print("🚀 Инициализация DocTR валидатора...")
validator = DocumentQualityChecker()
print("✅ Валидатор готов!")


# === Модели данных ===

class ValidationResult(BaseModel):
    """Результат проверки документа"""
    filename: str
    overall_score: float
    verdict: str
    recommendation: str
    
    blur_variance: float
    blur_status: str
    blur_severity: str
    
    glare_ratio: float
    glare_clusters: int
    glare_status: str
    glare_severity: str
    
    ocr_confidence: float
    ocr_words: int
    ocr_status: str
    ocr_severity: str
    
    image_size: str
    is_large_image: Optional[bool] = None
    
    timestamp: str


class BatchValidationResult(BaseModel):
    """Результат batch проверки"""
    total: int
    processed: int
    errors: int
    results: List[ValidationResult]
    processing_time: float


class HealthResponse(BaseModel):
    """Ответ health check"""
    status: str
    version: str
    validator_ready: bool
    timestamp: str


# === Вспомогательные функции ===

def save_upload_file_tmp(upload_file: UploadFile) -> str:
    """Сохраняет загруженный файл во временную директорию"""
    try:
        suffix = os.path.splitext(upload_file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(upload_file.file.read())
            return tmp.name
    finally:
        upload_file.file.close()


def format_validation_result(filename: str, result: dict) -> ValidationResult:
    """Форматирует результат валидации в модель данных"""
    if result.get('error'):
        raise HTTPException(status_code=400, detail=result.get('message', 'Validation error'))
    
    return ValidationResult(
        filename=filename,
        overall_score=result['overall']['score'],
        verdict=result['overall']['verdict'],
        recommendation=result['overall']['recommendation'],
        
        blur_variance=result['blur']['variance'],
        blur_status=result['blur']['status'],
        blur_severity=result['blur']['severity'],
        
        glare_ratio=result['glare']['glare_ratio'],
        glare_clusters=result['glare']['glare_clusters'],
        glare_status=result['glare']['status'],
        glare_severity=result['glare']['severity'],
        
        ocr_confidence=result['ocr']['avg_confidence'],
        ocr_words=result['ocr']['text_blocks'],
        ocr_status=result['ocr']['status'],
        ocr_severity=result['ocr']['severity'],
        
        image_size=result['blur'].get('image_size', 'unknown'),
        is_large_image=result['blur'].get('is_large'),
        
        timestamp=datetime.now().isoformat()
    )


# === API Endpoints ===

@app.get("/", tags=["Info"])
async def root():
    """Информация об API"""
    return {
        "name": "DocTR Document Quality API",
        "version": "1.0.0",
        "endpoints": {
            "POST /validate": "Проверка одного документа",
            "POST /validate-batch": "Проверка нескольких документов",
            "GET /health": "Проверка работоспособности"
        },
        "documentation": "/docs"
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Проверка работоспособности сервиса"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        validator_ready=validator is not None,
        timestamp=datetime.now().isoformat()
    )


@app.post("/validate", response_model=ValidationResult, tags=["Validation"])
async def validate_document(
    file: UploadFile = File(..., description="Изображение документа (JPG, PNG)")
):
    """
    Проверка качества одного документа
    
    Parameters:
    - file: Изображение документа (JPG, PNG)
    
    Returns:
    - ValidationResult: Детальные результаты проверки
    
    Example:
    ```bash
    curl -X POST "http://localhost:8000/validate" \\
         -F "file=@document.jpg"
    ```
    """
    # Проверка типа файла
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="Файл должен быть изображением")
    
    tmp_path = None
    try:
        # Сохраняем файл
        tmp_path = save_upload_file_tmp(file)
        
        # Валидируем
        result = validator.check_document(tmp_path)
        
        # Форматируем результат
        return format_validation_result(file.filename, result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка обработки: {str(e)}")
    
    finally:
        # Удаляем временный файл
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.post("/validate-batch", response_model=BatchValidationResult, tags=["Validation"])
async def validate_batch(
    files: List[UploadFile] = File(..., description="Изображения документов (до 20)")
):
    """
    Проверка качества нескольких документов
    
    Parameters:
    - files: Массив изображений (максимум 20)
    
    Returns:
    - BatchValidationResult: Результаты всех проверок
    
    Example:
    ```bash
    curl -X POST "http://localhost:8000/validate-batch" \\
         -F "files=@doc1.jpg" \\
         -F "files=@doc2.jpg" \\
         -F "files=@doc3.jpg"
    ```
    """
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Максимум 20 файлов за раз")
    
    if len(files) == 0:
        raise HTTPException(status_code=400, detail="Загрузите хотя бы один файл")
    
    start_time = datetime.now()
    results = []
    errors = 0
    tmp_paths = []
    
    try:
        for file in files:
            tmp_path = None
            try:
                # Сохраняем файл
                tmp_path = save_upload_file_tmp(file)
                tmp_paths.append(tmp_path)
                
                # Валидируем
                result = validator.check_document(tmp_path)
                
                # Форматируем
                validation_result = format_validation_result(file.filename, result)
                results.append(validation_result)
                
            except Exception as e:
                print(f"Ошибка обработки {file.filename}: {e}")
                errors += 1
                # Добавляем результат с ошибкой
                results.append(ValidationResult(
                    filename=file.filename,
                    overall_score=0,
                    verdict="❌ Ошибка",
                    recommendation=str(e),
                    blur_variance=0,
                    blur_status="Ошибка",
                    blur_severity="error",
                    glare_ratio=0,
                    glare_clusters=0,
                    glare_status="Ошибка",
                    glare_severity="error",
                    ocr_confidence=0,
                    ocr_words=0,
                    ocr_status="Ошибка",
                    ocr_severity="error",
                    image_size="unknown",
                    timestamp=datetime.now().isoformat()
                ))
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return BatchValidationResult(
            total=len(files),
            processed=len(results),
            errors=errors,
            results=results,
            processing_time=processing_time
        )
        
    finally:
        # Удаляем все временные файлы
        for tmp_path in tmp_paths:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except:
                    pass


# === Обработка ошибок ===

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Глобальный обработчик ошибок"""
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc),
            "timestamp": datetime.now().isoformat()
        }
    )


if __name__ == "__main__":
    import uvicorn
    
    print("\n" + "="*60)
    print("🚀 Запуск DocTR API сервера")
    print("="*60)
    print("\n📝 Документация: http://localhost:8000/docs")
    print("📊 Health check: http://localhost:8000/health")
    print("\n💡 Для остановки нажмите Ctrl+C\n")
    
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info"
    )
