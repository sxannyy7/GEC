import os
from datetime import datetime, timedelta

def generate_all_expected_filenames():
    # Интересующие даты
    start_date = datetime(2010, 1, 1)
    end_date = datetime(2026, 1, 1)
    
    # Все каналы/типы изображений
    channels = [
        "HMI_magnetogram",
        "HMI_continuum",
        "AIA_94",
        "AIA_131",
        "AIA_171",
        "AIA_193",
        "AIA_211",
        "AIA_304",
        "AIA_335",
        "AIA_1600",
        "AIA_1700",
        "AIA_4500"
    ]
    
    expected_files = []
    current_date = start_date
    
    while current_date <= end_date:
        # Устанавливаем время на 12:00:00
        date_with_time = current_date.replace(hour=12, minute=0, second=0)
        # Форматируем дату в формат YYYYMMDD_120000
        date_str = date_with_time.strftime("%Y%m%d_%H%M%S")
        for channel in channels:
            filename = f"{date_str}_{channel}"
            expected_files.append(filename)
        current_date += timedelta(days=1)
    
    return expected_files

def check_missing_files(existing_files):
    # Генерируем все ожидаемые файлы
    expected_files = generate_all_expected_filenames()
    
    # Преобразуем в множества для быстрого сравнения
    expected_set = set(expected_files)
    existing_set = set(existing_files)
    
    # Находим отсутствующие файлы
    missing_files = expected_set - existing_set
    
    # Также найдем лишние файлы (которые есть, но не ожидались)
    extra_files = existing_set - expected_set
    
    return sorted(list(missing_files)), sorted(list(extra_files)), expected_files

def analyze_missing_files(missing_files):
    if not missing_files:
        print("Все файлы присутствуют!")
        return
    
    # Группируем по датам
    dates_missing = {}
    channels_missing = {}
    
    for filename in missing_files:
        # Извлекаем дату и канал
        parts = filename.split('_')
        date_part = f"{parts[0]}_{parts[1]}"
        channel = '_'.join(parts[2:])
        
        # Группируем по датам
        if date_part not in dates_missing:
            dates_missing[date_part] = []
        dates_missing[date_part].append(channel)
        
        # Группируем по каналам
        if channel not in channels_missing:
            channels_missing[channel] = 0
        channels_missing[channel] += 1
    
    print(f"Общее количество отсутствующих файлов: {len(missing_files)}")
    
    if len(dates_missing) > 0:
        print(f"Количество дат с пропусками: {len(dates_missing)}")
        
        # Статистика по каналам
        print("\nОтсутствующие файлы по каналам:")
        for channel, count in sorted(channels_missing.items(), key=lambda x: x[1], reverse=True):
            print(f"  {channel}: {count} файлов")
        
        # Примеры пропущенных дат (первые 5)
        print("\nПримеры дат с пропусками (первые 5):")
        for i, (date, channels_list) in enumerate(sorted(dates_missing.items())[:5]):
            print(f"  {date}: отсутствует {len(channels_list)} каналов")
            if len(channels_list) <= 5:
                print(f"        {', '.join(channels_list)}")
            else:
                print(f"        {', '.join(channels_list[:3])} ... и еще {len(channels_list)-3}")

def main():
    """
    Основная функция скрипта
    """
    folder_path = "/home/sxannyy/Desktop/data/data/missing_images"
    
    # Проверяем существование папки
    if not os.path.exists(folder_path):
        print(f"Папка {folder_path} не найдена!")
        return
    
    # Получаем список файлов из папки (без расширений)
    existing_files = []
    
    # Читаем все файлы из папки
    for filename in os.listdir(folder_path):
        # Удаляем расширение, если оно есть
        name_without_ext = os.path.splitext(filename)[0]
        existing_files.append(name_without_ext)
    
    print(f"Найдено файлов в папке: {len(existing_files)}")
    
    # Выведем несколько примеров для проверки формата
    print("\nПримеры файлов в папке (первые 5):")
    for i, f in enumerate(existing_files[:5]):
        print(f"  {f}")
    
    # Проверяем пропущенные файлы
    missing_files, extra_files, all_expected = check_missing_files(existing_files)
    
    print(f"\nОжидается всего: {len(all_expected)} файлов")
    print(f"   (за {len(all_expected)//12} дней × 12 каналов)")
    
    # Анализируем пропущенные файлы
    analyze_missing_files(missing_files)
    
    # Показываем лишние файлы (если есть)
    if extra_files:
        print(f"\nНайдено лишних файлов (не в формате YYYYMMDD_120000_*): {len(extra_files)}")
        print("Примеры лишних файлов (первые 10):")
        for i, f in enumerate(extra_files[:10]):
            print(f"  {f}")
        if len(extra_files) > 10:
            print(f"  ... и еще {len(extra_files) - 10}")
    
    # Сохраняем список отсутствующих файлов в текстовый файл
    if missing_files:
        with open('missing_files.txt', 'w', encoding='utf-8') as f:
            for filename in missing_files:
                f.write(filename + '\n')
        print(f"\nСписок отсутствующих файлов сохранен в missing_files.txt")
    
    # Дополнительно: показываем полную статистику
    print("\n" + "="*50)
    print("Итоговая статистика:")
    print(f"Всего должно быть файлов: {len(all_expected)}")
    print(f"Найдено файлов в папке: {len(existing_files)}")
    print(f"Отсутствует файлов: {len(missing_files)}")
    print(f"Лишних файлов: {len(extra_files)}")
    
    # Если отсутствует мало файлов, покажем их
    if 0 < len(missing_files) <= 20:
        print("\nСписок отсутствующих файлов:")
        for file in missing_files:
            print(f"  {file}")

if __name__ == "__main__":
    main()