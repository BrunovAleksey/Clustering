import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler


# 1. Загрузка данных
def load_data():
    data = {
    'Страна': ['Азербайджан', 'Албания', 'Армения', 'Беларусь', 'Болгария', 'Босния и Герцеговина', 'Венгрия', 'Грузия', 'Казахстан', 'Куба', 'Кыргызстан', 'Латвия', 'Литва', 'Македония', 'Молдова', 'Польша', 'Россия', 'Россия Нов', 'Румыния', 'Слования', 'Словения', 'Таджикистан', 'Туркменистан', 'Узбекистан', 'Украина', 'Хорватия', 'Чешская республика', 'Эстония', 'Югославия'],
    'le_m': [68, 70, 70.3, 64.5, 67.8, 70.5, 64.5, 69.5, 66.5, 74.2, 66.5, 63.3, 64.9, 69.8, 63.5, 66.7, 61.5, 68, 66.6, 66.5, 68.8, 68.8, 63.5, 67.5, 64.2, 68.1, 67.8, 63.8, 70.3],
    'le_f': [75.5, 75.8, 76.3, 75.1, 74.9, 75.9, 73.8, 77.6, 75, 78, 73.8, 74.9, 76, 75.8, 71.6, 75.7, 73.6, 78.9, 73.3, 75.4, 78.1, 74, 70, 73.2, 74.2, 76.5, 74.9, 74.8, 75.3],
    'кмс': [26, 26, 20, 17, 14, 13, 15, 18, 27, 11, 32, 14, 13, 24, 25, 13, 19, 4.2, 23, 12, 7, 43, 51, 38, 16, 9, 9, 16, 18],
    'кср': [2.3, 2.66, 2.4, 1.65, 1.5, 1.6, 1.71, 2.1, 2.37, 1.82, 3.3, 1.64, 1.83, 1.97, 2.1, 1.88, 1.53, 1.41, 1.5, 1.92, 1.46, 4.5, 3.62, 3.54, 1.64, 1.65, 1.83, 1.61, 2.03]
}
    return pd.DataFrame(data)


# 2. Стандартизация данных
def standardize_data(data):
    scaler = StandardScaler()
    data_std = data.copy()
    cols = ['le_m', 'le_f', 'кмс', 'кср']
    data_std[cols] = scaler.fit_transform(data[cols])
    return data_std


# 3. Расчет матрицы расстояний
def calculate_distance_matrix(data_std):
    dist_matrix = pd.DataFrame(
        squareform(pdist(data_std[['le_m', 'le_f', 'кмс', 'кср']], 'euclidean')),
        index=data_std['Страна'],
        columns=data_std['Страна']
    )
    return dist_matrix


# 4. Иерархическая кластеризация
def perform_clustering(data_std):
    Z = linkage(data_std[['le_m', 'le_f', 'кмс', 'кср']], method='ward')
    return Z


# 5. Расчет дисперсий
def calculate_variances(data, clusters):
    n_samples, n_features = data.shape
    total_var = n_features  # Для стандартизованных данных
    intra_cluster_ss = 0  # Сумма квадратов внутри кластеров

    for cluster in np.unique(clusters):
        cluster_data = data[clusters == cluster]
        cluster_mean = cluster_data.mean(axis=0)
        intra_cluster_ss += ((cluster_data - cluster_mean) ** 2).sum().sum()

    intra_cluster_var = intra_cluster_ss / (n_samples * n_features)
    inter_cluster_var = total_var - intra_cluster_var

    return intra_cluster_var, inter_cluster_var, total_var


def evaluate_clusters(data_std, Z, max_k=10):
    results = []
    features = ['le_m', 'le_f', 'кмс', 'кср']

    for k in range(2, max_k + 1):
        clusters = fcluster(Z, k, criterion='maxclust')
        intra_var, inter_var, total_var = calculate_variances(data_std[features], clusters)
        quality = inter_var / total_var

        results.append({
            'Кластеры': k,
            'Внутрикластерная дисперсия': intra_var,
            'Межкластерная дисперсия': inter_var,
            'Общая дисперсия': total_var,
            'Качество (inter/total)': quality
        })

    return pd.DataFrame(results)
# 6. Визуализация результатов (отдельные графики)
def plot_results(data, data_std, Z, results_df):
    steps = np.arange(len(Z)) + 1
    plt.figure(figsize=(10, 6))
    plt.plot(steps, Z[:, 2], marker='o', color = 'indigo')
    plt.title('Расстояние между кластерами на каждом шаге слияния')
    plt.xlabel('Шаг слияния')
    plt.xticks(ticks=steps[::-1], labels=steps)
    plt.ylabel('Расстояние между кластерами')
    plt.grid(True)
    plt.show()

    # Графики попарных зависимостей
    optimal_k = 3
    data['Кластер'] = fcluster(Z, optimal_k, criterion='maxclust')

    plt.figure(figsize=(10, 6))
    for cluster_label in sorted(data['Кластер'].unique()):
        subset = data[data['Кластер'] == cluster_label]
        plt.scatter(subset['le_m'], subset['le_f'], label=f'Кластер {cluster_label}', alpha=0.7)
    plt.title('Зависимость продолжительности жизни мужчин от \nпродолжительности жизни женщин')
    plt.xlabel('le_m (Продолжительность жизни мужчин в годах)')
    plt.ylabel('le_f (Продолжительность жизни женщин в годах)')
    plt.ylim(40,80)
    plt.xlim(40, 70)
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(10, 6))
    for cluster_label in sorted(data['Кластер'].unique()):
        subset = data[data['Кластер'] == cluster_label]
        plt.scatter(subset['кмс'], subset['кср'], label=f'Кластер {cluster_label}', alpha=0.7)
    plt.title('Зависимость коэффициента младенческой смертности от коэффициента суммарной рождаемости')
    plt.xlabel('кмс (Коэффициент младенческой смертности)')
    plt.ylabel('кср (Коэффициент суммарной рождаемости)')
    plt.legend()
    plt.grid(True)
    plt.show()

    return data

# 7. Анализ кластеров
def analyze_clusters(data):
    cluster_stats = data.groupby('Кластер').agg({
        'le_m': ['mean', 'std'],
        'le_f': ['mean', 'std'],
        'кмс': ['mean', 'std'],
        'кср': ['mean', 'std'],
        'Страна': 'count'
    })

    print("\nХарактеристики кластеров:")
    print(cluster_stats.round(2))

    print("\nСостав кластеров:")
    for cluster in sorted(data['Кластер'].unique()):
        countries = data[data['Кластер'] == cluster]['Страна'].tolist()
        print(f"\nКластер {cluster} ({len(countries)} стран):")
        print(", ".join(countries))


# Главная функция
def main():
    # 1. Загрузка данных
    data = load_data()

    print("\nПолные исходные данные:")
    print(data.to_string())

    # 2. Стандартизация
    data_std = standardize_data(data)

    print("\nПолные стандартизованные данные:")
    print(data_std.round(3).to_string())

    print("\nПроверка дисперсий стандартизованных значений по признакам:")
    print(data_std[['le_m', 'le_f', 'кмс', 'кср']].var(ddof=0).to_string())

    # 3. Матрица расстояний
    dist_matrix = calculate_distance_matrix(data_std)

    print("\nПолная матрица расстояний:")
    print(dist_matrix.round(3).to_string())

    # 4. Кластеризация
    Z = perform_clustering(data_std)

    # --- КОРРЕКТНЫЙ ВЫВОД ИСТОРИИ СЛИЯНИЙ ---
    country_names = data_std['Страна'].tolist()
    n = len(country_names)
    cluster_labels = {i: name for i, name in enumerate(country_names)}  # страны по индексам

    next_cluster_id = n
    formatted_history = []

    for i, row in enumerate(Z):
        c1, c2, dist, count = int(row[0]), int(row[1]), row[2], int(row[3])

        label1 = cluster_labels.get(c1, f'Кластер {c1 + 1}')
        label2 = cluster_labels.get(c2, f'Кластер {c2 + 1}')
        new_cluster_label = f'Кластер {next_cluster_id + 1}'

        formatted_history.append({
            'Объединение': i + 1,
            'Кластер 1': label1,
            'Кластер 2': label2,
            'Расстояние': round(dist, 3),
            'Число элементов': count
        })

        cluster_labels[next_cluster_id] = new_cluster_label
        next_cluster_id += 1

    history_df = pd.DataFrame(formatted_history)

    print("\nПолная история слияний:")
    pd.set_option('display.max_rows', None)  # Показывает все строки!
    print(history_df.to_string(index=False))

    # 5. Вывод дисперсий для выбранного числа кластеров
    optimal_k = 3
    results_df = evaluate_clusters(data_std, Z)
    print(f"\nПоказатели кластеризации для выбранного k = {optimal_k}:")
    selected_result = results_df[results_df['Кластеры'] == optimal_k]
    if not selected_result.empty:
        row = selected_result.iloc[0]
        print(f"Количество кластеров: {int(row['Кластеры'])}")
        print(f"Внутрикластерная дисперсия: {row['Внутрикластерная дисперсия']:.4f}")
        print(f"Межкластерная дисперсия: {row['Межкластерная дисперсия']:.4f}")
        print(f"Общая дисперсия: {row['Общая дисперсия']:.4f}")
        print(f"Показатель качества : {row['Качество (inter/total)']:.4f}")
    else:
        print("Не удалось найти данные для выбранного количества кластеров.")


    # 6. Визуализация
    data_with_clusters = plot_results(data, data_std, Z, results_df)

    # 7. Анализ кластеров
    analyze_clusters(data_with_clusters)


if __name__ == "__main__":
    main()