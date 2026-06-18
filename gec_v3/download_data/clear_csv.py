import pandas as pd

input_file = "../gec.csv"
output_file = "../gec_cleaned.csv"

# Читаем файл с разделителем по пробелам
df = pd.read_csv(input_file, sep=r"\s+", engine="python")

# Оставляем только строки со временем 0:00, 6:00, 12:00, 18:00
df_cleaned = df[
    (df["Hour"].isin([0, 6, 12, 18])) &
    (df["Minute"] == 0)
]

# Сохраняем очищенный файл
df_cleaned.to_csv(output_file, index=False)

print(f"Готово: сохранено {len(df_cleaned)} строк в {output_file}")