# Приложение "Прогноз стоимости дома" на каскаде моделей (King County House Sales)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

# код каскада, приложение и обученные модели
COPY cascade.py app.py ./
COPY models/ models/
# скрипт обучения и данные - чтобы каскад можно было переобучить внутри контейнера
COPY Cascade_KingCountyHouses.py requirements-train.txt ./
COPY data/kc_house_data.csv data/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
