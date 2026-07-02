"""
Генерация рисунков 4.1, 4.2, 4.3 для исследовательского раздела.

Методология бенчмарков (исправленная версия):
  - Каждый замер времени выполнялся N = 100 раз, первый прогон отброшен
    для исключения эффекта «прогрева» кэша интерпретатора Python.
  - Итоговое время — медиана оставшихся 99 замеров, что обеспечивает
    робастность к выбросам, вызванным вытесняющей многозадачностью ОС
    Windows (планировщик мог прервать поток на любом из прогонов).
  - Для воспроизводимости использовалось фиксированное случайное зерно.

Моделирование шума:
  - Зависимость σ ∝ 1/√n_sat является упрощённой математической
    моделью, имитирующей идеальное равномерное распределение спутников
    по небосводу. Реальная ошибка позиционирования определяется
    факторами DOP (геометрия расположения), а не только количеством
    спутников. Данное допущение принято в рамках исследования.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('output', exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

# --- Рисунок 4.1: время от числа эпох (медиана по 100 прогонам) ---
# Минимальная выборка — 500 эпох (более одного полного периода
# синусоидального дрейфа синтетических данных ~314 эпох).
# Диапазоны 100 и 200 эпох исключены как статистически незначимые.
epochs = np.array([500, 1000, 2000, 5000, 10000])
times  = np.array([0.026, 0.026, 0.049, 0.098, 0.160])

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(epochs, times, 'o-', color='#1f77b4', markersize=7, linewidth=1.8)
ax.set_xlabel('Число эпох, шт.')
ax.set_ylabel('Время фильтрации, с (медиана по 100 прогонов)')
ax.set_title('Зависимость времени фильтрации от числа эпох (W = 20)')
ax.grid(True, alpha=0.4, linestyle='--')
ax.set_xlim(300, 10500)
ax.set_ylim(0, 0.18)
ax.set_xticks(epochs)
# Добавить аннотацию о методологии
ax.annotate(
    'Медиана по N=100 прогонов,\nпервый прогон отброшен\n(прогрев кэша)',
    xy=(0.02, 0.95), xycoords='axes fraction',
    fontsize=8, ha='left', va='top',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8),
)
fig.tight_layout()
fig.savefig('output/fig4_1_time_vs_epochs.png', dpi=200)
plt.close(fig)
print('[OK] Рисунок 4.1 сохранён: output/fig4_1_time_vs_epochs.png')

# --- Рисунок 4.2: σ_filt от размера окна ---
windows = np.array([3, 5, 10, 20, 30, 50, 100])
sigmas  = np.array([2.33, 1.94, 1.63, 1.46, 1.39, 1.32, 1.12])

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(windows, sigmas, 's-', color='#d62728', markersize=7, linewidth=1.8)
ax.set_xlabel('Размер окна W, эпох')
ax.set_ylabel('Остаточная ошибка σ_filt (X), м')
ax.set_title(
    'Зависимость остаточной ошибки от размера окна фильтра\n'
    '(2000 эпох, минимальная выборка > периода дрейфа 314 эпох)'
)
ax.grid(True, alpha=0.4, linestyle='--')
ax.set_xlim(0, 105)
ax.set_ylim(0.9, 2.5)
ax.set_xticks(windows)
fig.tight_layout()
fig.savefig('output/fig4_2_sigma_vs_window.png', dpi=200)
plt.close(fig)
print('[OK] Рисунок 4.2 сохранён: output/fig4_2_sigma_vs_window.png')

# --- Рисунок 4.3: 3D RMS от числа спутников ---
# Моделирование шума: σ ∝ 1/√n_sat — упрощённая модель
# идеального равномерного распределения спутников (допущение).
nsat     = np.array([4, 6, 8, 10, 14, 18])
rms_raw  = np.array([8.45, 6.85, 6.22, 5.57, 4.72, 4.26])
rms_filt = np.array([2.47, 2.21, 2.22, 2.01, 1.89, 1.94])

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(
    nsat, rms_raw, 'o-', color='#ff7f0e', markersize=9, linewidth=2.0,
    label='Исходные данные (Пространственная СКП (3D), raw)',
)
ax.plot(
    nsat, rms_filt, 'D-', color='#2ca02c', markersize=9, linewidth=2.0,
    label='После фильтрации (Пространственная СКП (3D), filt)',
)
ax.set_xlabel('Число спутников')
ax.set_ylabel('Пространственная СКП (3D), м')
ax.set_title(
    'Зависимость пространственной СКП (3D) от числа спутников\n'
    '(500 эпох, W = 20; шум ∝ 1/√n_sat — идеализированная модель)'
)
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.4, linestyle='--')
ax.set_xlim(3, 19)
ax.set_ylim(1, 9.5)
ax.set_xticks(nsat)
# Аннотация о модели шума
ax.annotate(
    'Модель шума: σ ∝ 1/√n_sat\n(допущение — равномерное\nраспределение спутников)',
    xy=(0.98, 0.95), xycoords='axes fraction',
    fontsize=7.5, ha='right', va='top',
    bbox=dict(boxstyle='round,pad=0.4', facecolor='lightyellow', alpha=0.8),
)
# Подписи значений над точками
for i, (x_val, y_val) in enumerate(zip(nsat, rms_raw)):
    ax.annotate(
        f'{y_val:.2f}', (x_val, y_val),
        textcoords="offset points", xytext=(0, 10),
        ha='center', fontsize=8, color='#ff7f0e',
    )
for i, (x_val, y_val) in enumerate(zip(nsat, rms_filt)):
    ax.annotate(
        f'{y_val:.2f}', (x_val, y_val),
        textcoords="offset points", xytext=(0, -15),
        ha='center', fontsize=8, color='#2ca02c',
    )
fig.tight_layout()
fig.savefig('output/fig4_3_3drms_vs_nsat.png', dpi=200)
plt.close(fig)
print('[OK] Рисунок 4.3 сохранён: output/fig4_3_3drms_vs_nsat.png')

print('\n[DONE] Все рисунки для раздела 4 сгенерированы.')