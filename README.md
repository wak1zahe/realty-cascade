# Каскад моделей стоимости жилья (King County House Sales) + приложение в Docker

Данные: Kaggle "House Sales in King County, USA" (harlfoxem/housesalesprediction),
21 613 продаж домов в округе King (Сиэтл и окрестности), май 2014 - май 2015.

Каскад:
1. Сегментатор по характеристикам дома: эконом (grade <= 6), стандарт (7-8), выше среднего (9),
   премиум (grade >= 10, берег воды или вид 3-4).
2. Эксперт сегмента: модель (или ансамбль), выбранная по кросс-валидации именно на этом сегменте.

## Файлы
- `Cascade_KingCountyHouses.py` - обучение и сохранение каскада (models/cascade.joblib), таблицы и графики в results/
- `cascade.py` - общая логика: признаки, сегментатор, предсказание
- `app.py` - приложение (Streamlit): вводишь параметры дома, получаешь цену и путь по каскаду
- `Dockerfile`, `requirements.txt` - контейнер с приложением и моделями
- `.github/workflows/docker.yml` - автосборка образа на GitHub (ghcr.io)

## Запуск без Docker
    pip install -r requirements-train.txt
    python Cascade_KingCountyHouses.py      (2 мин, переобучает каскад; можно пропустить - модели уже в models/)
    streamlit run app.py                    (откроется http://localhost:8501)

## Docker
    docker build -t realty-cascade .
    docker run -p 8501:8501 realty-cascade
Открыть http://localhost:8501

## Ссылка на контейнер: Docker Hub
    docker login
    docker build -t <логин>/realty-cascade:1.0 .
    docker push <логин>/realty-cascade:1.0
Ссылка: https://hub.docker.com/r/<логин>/realty-cascade
Запуск у кого угодно: `docker run -p 8501:8501 <логин>/realty-cascade:1.0`

## Ссылка на контейнер без Docker на компьютере: GitHub
1. Создать на github.com публичный репозиторий `realty-cascade` и загрузить в него все файлы этой папки
   (вместе со скрытой папкой .github).
2. Вкладка Actions: сборка "Docker image" запустится сама (около 3 минут).
3. Образ появится в разделе Packages репозитория; в настройках пакета сделать его Public.
Ссылка: https://github.com/<логин>/realty-cascade/pkgs/container/realty-cascade
Запуск: `docker run -p 8501:8501 ghcr.io/<логин>/realty-cascade:latest`

Версии библиотек в requirements.txt зафиксированы: модели сохранены именно ими.

## Запуск готового образа
1. С Docker:
       docker run -p 8501:8501 ghcr.io/wak1zahe/realty-cascade:latest
   затем открыть http://localhost:8501
2. Без Docker, через GitHub Codespaces: открыть https://github.com/codespaces/new?repo=wak1zahe/realty-cascade ,
   нажать Create codespace, в терминале выполнить ту же команду docker run, открыть порт 8501 на вкладке PORTS.
3. Без Docker, с Python: скачать репозиторий (Code -> Download ZIP), затем
       pip install -r requirements.txt
       streamlit run app.py

Страница образа: https://github.com/wak1zahe/realty-cascade/pkgs/container/realty-cascade
