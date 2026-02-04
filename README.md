Нужно расположить папку `hse_faces_miem` и `staff_photo.csv` в корне проекта. А так же загрузить модели

## 1. Создание виртуального окружения
```bash
python3.11 -m venv .venv
source .venv/bin/activate
```


## 2. Установка зависимостей
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

## Task 1 — Детекция и верификация лица
```bash
python3 task1.py
```

Демонстрация работы в файле [task1.mov](https://disk.360.yandex.ru/i/hnUz6p_apz73kg)

## 3. Task 2 — Поиск лиц с использованием FAISS
### Построение базы
```bash
python face_faiss_miem.py --build
```

### Поиск по изображению

```bash
python face_faiss_miem.py --query me.jpg
```

### Веб-интерфейс (Streamlit)
```bash
streamlit run app.py
```
и открыть в браузере http://localhost:8501

Демонстрация работы в файле [task2.mov](https://disk.360.yandex.ru/i/17Jhk7ch-SUfhA)