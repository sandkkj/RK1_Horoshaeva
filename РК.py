import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# ==================================================
# 1. ЗАГРУЗКА ДАННЫХ
# ==================================================
print("="*60)
print("ЗАДАЧА №3: МАСШТАБИРОВАНИЕ И КОДИРОВАНИЕ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ")
print("="*60)

# Загружаем данные
df = pd.read_csv('googleplaystore.csv')

print(f"\nРазмер датасета: {df.shape[0]} строк, {df.shape[1]} столбцов")
print(f"\nПервые 5 строк:")
print(df.head())

# ==================================================
# 2. ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ
# ==================================================
print("\n" + "="*60)
print("ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ ДАННЫХ")
print("="*60)

print("\nТипы данных:")
print(df.dtypes)

print("\nПропуски в данных:")
print(df.isnull().sum())

# ==================================================
# 3. ОЧИСТКА ДАННЫХ (удаление строк с критическими пропусками)
# ==================================================
print("\n" + "="*60)
print("ОЧИСТКА ДАННЫХ")
print("="*60)

# Удаляем строки, где Rating = NaN (пропуск)
initial_shape = df.shape[0]
df_clean = df.dropna(subset=['Rating'])
print(f"Удалено строк с пропуском Rating: {initial_shape - df_clean.shape[0]}")

# Приводим числовые столбцы к правильному типу
df_clean['Reviews'] = pd.to_numeric(df_clean['Reviews'], errors='coerce')
df_clean['Rating'] = pd.to_numeric(df_clean['Rating'], errors='coerce')

# ==================================================
# 4. МАСШТАБИРОВАНИЕ ДАННЫХ (для признака "Rating")
# ==================================================
print("\n" + "="*60)
print("МАСШТАБИРОВАНИЕ ДАННЫХ")
print("="*60)

print("\nВыбран признак: 'Rating' (рейтинг приложения)")
print(f"Диапазон значений Rating до масштабирования: от {df_clean['Rating'].min()} до {df_clean['Rating'].max()}")

# Способ 1: StandardScaler (стандартизация)
scaler_standard = StandardScaler()
rating_standardized = scaler_standard.fit_transform(df_clean[['Rating']])

# Способ 2: MinMaxScaler (нормализация)
scaler_minmax = MinMaxScaler()
rating_normalized = scaler_minmax.fit_transform(df_clean[['Rating']])

print(f"\nПосле StandardScaler (среднее=0, ст.отклонение=1):")
print(f"  Среднее: {rating_standardized.mean():.10f}")
print(f"  Стандартное отклонение: {rating_standardized.std():.10f}")
print(f"  Диапазон: от {rating_standardized.min():.4f} до {rating_standardized.max():.4f}")

print(f"\nПосле MinMaxScaler (нормализация в диапазон [0,1]):")
print(f"  Среднее: {rating_normalized.mean():.4f}")
print(f"  Стандартное отклонение: {rating_normalized.std():.4f}")
print(f"  Диапазон: от {rating_normalized.min():.4f} до {rating_normalized.max():.4f}")

# ==================================================
# 5. ПРЕОБРАЗОВАНИЕ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ
# ==================================================
print("\n" + "="*60)
print("ПРЕОБРАЗОВАНИЕ КАТЕГОРИАЛЬНЫХ ПРИЗНАКОВ")
print("="*60)

# Выбираем категориальный признак "Content Rating" (возрастной рейтинг)
print("\nВыбран признак: 'Content Rating'")
print("Уникальные значения:", df_clean['Content Rating'].unique().tolist())

# Способ 1: Label Encoding
print("\n" + "-"*40)
print("СПОСОБ 1: LABEL ENCODING")
print("-"*40)

label_encoder = LabelEncoder()
df_clean['Content Rating_Label'] = label_encoder.fit_transform(df_clean['Content Rating'])

print("Соответствие меток и значений:")
for original, encoded in zip(label_encoder.classes_, range(len(label_encoder.classes_))):
    print(f"  {original} → {encoded}")

print(f"\nПример преобразования:")
print(df_clean[['Content Rating', 'Content Rating_Label']].head(10))

# Способ 2: One-Hot Encoding
print("\n" + "-"*40)
print("СПОСОБ 2: ONE-HOT ENCODING")
print("-"*40)

# Получаем one-hot encoding
one_hot_encoded = pd.get_dummies(df_clean['Content Rating'], prefix='Rating')

# Добавляем в датафрейм
df_clean = pd.concat([df_clean, one_hot_encoded], axis=1)

print("Созданы новые бинарные столбцы:")
for col in one_hot_encoded.columns:
    print(f"  {col}")

print(f"\nПример one-hot encoding (первые 5 строк):")
print(one_hot_encoded.head())

# ==================================================
# 6. СРАВНЕНИЕ МЕТОДОВ КОДИРОВАНИЯ
# ==================================================
print("\n" + "="*60)
print("СРАВНЕНИЕ МЕТОДОВ КОДИРОВАНИЯ")
print("="*60)

print("\nРезультат после Label Encoding (один столбец):")
print(df_clean[['Content Rating', 'Content Rating_Label']].head(10))

print("\nРезультат после One-Hot Encoding (несколько бинарных столбцов):")
print(df_clean[['Content Rating'] + list(one_hot_encoded.columns[:5])].head(10))

# ==================================================
# 7. ВЫВОДЫ
# ==================================================
print("\n" + "="*60)
print("ВЫВОДЫ")
print("="*60)

print("""
1. МАСШТАБИРОВАНИЕ ДАННЫХ:
   - Использован признак 'Rating' (рейтинг от 1.0 до 5.0)
   - StandardScaler: приводит данные к распределению со средним 0 и ст.отклонением 1
   - MinMaxScaler: приводит данные к диапазону [0, 1]
   - Зачем: масштабирование необходимо для алгоритмов, чувствительных к масштабу
     (SVM, KNN, логистическая регрессия, нейронные сети)

2. LABEL ENCODING:
   - Преобразует категории в целые числа (0, 1, 2, ...)
   - Плюсы: экономит память, прост в реализации
   - Минусы: создаёт ложный порядок (Everyone=0, Teen=1, Mature 17+=2...)
   - Применять: для порядковых категорий (образование, уровень сложности)

3. ONE-HOT ENCODING:
   - Создаёт отдельный бинарный столбец для каждой категории
   - Плюсы: не создаёт ложный порядок между категориями
   - Минусы: увеличивает размерность данных
   - Применять: для номинальных категорий (цвет, страна, жанр)

4. ДЛЯ ДАННОГО ПРИМЕРА:
   - 'Content Rating' имеет категории: Everyone, Teen, Mature 17+ и др.
   - Это порядковые данные (есть естественный порядок по возрастному ограничению)
   - Label Encoding сохраняет этот порядок, поэтому он предпочтительнее
   - One-Hot Encoding также возможен, но создаст много бинарных столбцов
""")

print("\n" + "="*60)
print("ГОТОВО!")
print("="*60)