import os
import sqlite3
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from datetime import datetime, timedelta
import sys

# Настройка графиков и предупреждений
sns.set_theme(style="whitegrid", font_scale=0.9)
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# =============================================================================
# 1. ГЕНЕРАЦИЯ ТЕСТОВЫХ ДАННЫХ
# =============================================================================
def generate_test_data():
    print("⏳ Генерация тестовых данных...")
    random.seed(42)
    np.random.seed(42)

    products = pd.DataFrame({
        'product_id': range(1, 16),
        'product_name': [f"Товар_{i}" for i in range(1, 16)],
        'category': random.choices(['Электроника', 'Одежда', 'Продукты', 'Книги'], k=15),
        'supplier': random.choices(['Поставщик_A', 'Поставщик_B', 'Поставщик_C'], k=15)
    })
    products.to_csv('products.csv', index=False)

    stores = pd.DataFrame({
        'store_id': range(101, 107),
        'city': random.choices(['Москва', 'СПб', 'Казань', 'Новосибирск', 'Екатеринбург'], k=6),
        'district': [f"Район_{i}" for i in range(1, 7)],
        'store_type': random.choices(['Гипермаркет', 'Супермаркет', 'Минимаркет'], k=6)
    })
    stores.to_csv('stores.csv', index=False)

    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 12, 31)
    days = (end_date - start_date).days
    sales_data = []
    for _ in range(1200):
        d = start_date + timedelta(days=random.randint(0, days))
        sales_data.append({
            'date': d.strftime('%Y-%m-%d'),
            'product_id': random.choice(products['product_id']),
            'store_id': random.choice(stores['store_id']),
            'quantity': random.randint(1, 40),
            'price': round(random.uniform(100, 8000), 2)
        })
    sales = pd.DataFrame(sales_data)
    # Шум для проверки ETL
    sales.loc[15, 'quantity'] = None
    sales.loc[40, 'date'] = "INVALID"
    sales.loc[65, 'product_id'] = 999
    sales.loc[80, 'store_id'] = 888
    sales.to_csv('sales.csv', index=False)
    print("✅ Тестовые данные созданы.")

# =============================================================================
# 2. DATA WAREHOUSE
# =============================================================================
class DataWarehouse:
    def __init__(self, db_path="retail_warehouse.db"):
        self.db_path = db_path
        self.conn = None

    def connect(self):
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute("PRAGMA foreign_keys = ON")

    def close(self):
        if self.conn: self.conn.close()

    def init_schema(self):
        self.conn.executescript("""
            DROP TABLE IF EXISTS fact_sales;
            DROP TABLE IF EXISTS sales_mart;
            DROP TABLE IF EXISTS dim_product;
            DROP TABLE IF EXISTS dim_store;
            CREATE TABLE dim_product (product_id INTEGER PRIMARY KEY, product_name TEXT, category TEXT, supplier TEXT);
            CREATE TABLE dim_store (store_id INTEGER PRIMARY KEY, city TEXT, district TEXT, store_type TEXT);
            CREATE TABLE fact_sales (sale_id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, product_id INTEGER, store_id INTEGER, quantity INTEGER, price REAL, revenue REAL, year INTEGER, month INTEGER, quarter INTEGER);
            CREATE TABLE sales_mart (year INTEGER, quarter INTEGER, month INTEGER, category TEXT, supplier TEXT, city TEXT, store_type TEXT, total_quantity INTEGER, total_revenue REAL, avg_check REAL, transaction_count INTEGER, PRIMARY KEY (year, quarter, month, category, supplier, city, store_type));
        """)
        self.conn.commit()

    def check_integrity(self):
        tables = set(row[0] for row in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall())
        return {'dim_product', 'dim_store', 'fact_sales', 'sales_mart'}.issubset(tables)

# =============================================================================
# 3. ETL PROCESSOR
# =============================================================================
class ETLProcessor:
    def __init__(self, dw: DataWarehouse):
        self.dw = dw

    def run(self):
        if not all(os.path.exists(f) for f in ['sales.csv', 'products.csv', 'stores.csv']):
            print("❌ Исходные файлы не найдены. Выполните пункт 1 меню.")
            return False
        try:
            sales = pd.read_csv('sales.csv')
            products = pd.read_csv('products.csv')
            stores = pd.read_csv('stores.csv')

            sales['date'] = pd.to_datetime(sales['date'], errors='coerce')
            sales.dropna(subset=['date', 'product_id', 'store_id', 'quantity', 'price'], inplace=True)
            sales['quantity'] = sales['quantity'].astype(int)
            sales['price'] = sales['price'].astype(float)

            sales['revenue'] = sales['quantity'] * sales['price']
            sales['year'] = sales['date'].dt.year
            sales['month'] = sales['date'].dt.month
            sales['quarter'] = sales['date'].dt.quarter
            sales['date'] = sales['date'].dt.strftime('%Y-%m-%d')

            valid_p = set(products['product_id'])
            valid_s = set(stores['store_id'])
            mask = sales['product_id'].isin(valid_p) & sales['store_id'].isin(valid_s)
            clean_sales = sales[mask].copy()
            dropped = len(sales) - len(clean_sales)
            if dropped > 0: print(f"⚠️ Удалено {dropped} записей с некорректными ссылками.")

            self.dw.conn.execute("DELETE FROM dim_product")
            self.dw.conn.execute("DELETE FROM dim_store")
            self.dw.conn.execute("DELETE FROM fact_sales")
            
            products.to_sql('dim_product', self.dw.conn, if_exists='append', index=False)
            stores.to_sql('dim_store', self.dw.conn, if_exists='append', index=False)
            clean_sales.drop(columns=['date']).to_sql('fact_sales', self.dw.conn, if_exists='append', index=False)
            
            self.dw.conn.commit()
            print(f"✅ ETL завершён. Загружено {len(clean_sales)} записей.")
            return True
        except Exception as e:
            self.dw.conn.rollback()
            print(f"❌ Ошибка ETL: {e}")
            return False

# =============================================================================
# 4. DATA MART
# =============================================================================
class DataMart:
    def __init__(self, dw: DataWarehouse):
        self.dw = dw

    def build(self):
        try:
            self.dw.conn.execute("DELETE FROM sales_mart")
            query = """
                INSERT INTO sales_mart
                SELECT f.year, f.quarter, f.month, p.category, p.supplier, s.city, s.store_type,
                       SUM(f.quantity), SUM(f.revenue), ROUND(SUM(f.revenue)/COUNT(*), 2), COUNT(*)
                FROM fact_sales f
                JOIN dim_product p ON f.product_id = p.product_id
                JOIN dim_store s ON f.store_id = s.store_id
                GROUP BY f.year, f.quarter, f.month, p.category, p.supplier, s.city, s.store_type
            """
            self.dw.conn.execute(query)
            self.dw.conn.commit()
            print("✅ Витрина данных sales_mart построена.")
            return True
        except Exception as e:
            self.dw.conn.rollback()
            print(f"❌ Ошибка витрины: {e}")
            return False

# =============================================================================
# 5. ANALYTICS ENGINE (ИСПРАВЛЕННЫЕ МЕТОДЫ)
# =============================================================================
class AnalyticsEngine:
    def __init__(self, dw: DataWarehouse):
        self.dw = dw

    def abc_analysis(self):
        df = pd.read_sql("SELECT product_id, SUM(revenue) as total_revenue FROM fact_sales GROUP BY product_id", self.dw.conn)
        df = df.sort_values('total_revenue', ascending=False).reset_index(drop=True)
        total = df['total_revenue'].sum()
        df['cum_pct'] = df['total_revenue'].cumsum() / total
        # ИСПРАВЛЕНИЕ: pd.cut вместо np.select для совместимости с NumPy 2.0+
        df['group'] = pd.cut(df['cum_pct'], bins=[0, 0.8, 0.95, 1.0], labels=['A', 'B', 'C'], include_lowest=True).astype(str)
        return df[['product_id', 'total_revenue', 'group']]

    def xyz_analysis(self):
        df = pd.read_sql("SELECT product_id, year, month, quantity FROM fact_sales", self.dw.conn)
        monthly = df.groupby(['product_id', 'year', 'month'])['quantity'].sum().reset_index()
        pivot = monthly.pivot_table(index='product_id', columns='month', values='quantity', fill_value=0)
        def calc_cv(row):
            m, s = row.mean(), row.std()
            return s / m if m > 0 else 1.0
        cv = pivot.apply(calc_cv, axis=1).reset_index()
        cv.columns = ['product_id', 'cv']
        cv['group'] = pd.cut(cv['cv'], bins=[-0.1, 0.1, 0.25, 2.0], labels=['X', 'Y', 'Z']).astype(str)
        return cv[['product_id', 'cv', 'group']]

    def abc_xyz_matrix(self):
        abc = self.abc_analysis()
        xyz = self.xyz_analysis()
        merged = abc.merge(xyz, on='product_id')
        merged['matrix'] = merged['group_x'] + merged['group_y']
        matrix_df = pd.crosstab(merged['group_x'], merged['group_y'])
        return merged[['product_id', 'total_revenue', 'cv', 'matrix']], matrix_df

    def plot_abc(self):
        df = self.abc_analysis()
        agg = df.groupby('group')['total_revenue'].sum().reset_index()
        fig, ax = plt.subplots(figsize=(6,4))
        sns.barplot(data=agg, x='group', y='total_revenue', palette='viridis', ax=ax)
        ax.set_title('ABC-анализ: Выручка по группам')
        path = f'{PLOTS_DIR}/abc_revenue.png'
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
        return path

    def plot_xyz(self):
        df = self.xyz_analysis()
        fig, ax = plt.subplots(figsize=(6,4))
        # ИСПРАВЛЕНИЕ: добавлен hue и legend=False согласно требованиям Seaborn 0.13+
        sns.boxplot(data=df, x='group', y='cv', hue='group', palette='coolwarm', ax=ax, showfliers=False, legend=False)
        ax.set_title('XYZ-анализ: Распределение CV по группам')
        path = f'{PLOTS_DIR}/xyz_cv.png'
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
        return path

    def plot_matrix(self):
        _, matrix_df = self.abc_xyz_matrix()
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(matrix_df, annot=True, fmt='d', cmap='YlGnBu', ax=ax, linewidths=0.5)
        ax.set_title('Тепловая карта матрицы ABC-XYZ')
        path = f'{PLOTS_DIR}/abc_xyz_matrix.png'
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
        return path

    def plot_category_trend(self, category):
        query = "SELECT strftime('%Y-%m', date) as month, SUM(revenue) as revenue FROM fact_sales f JOIN dim_product p USING(product_id) WHERE p.category = ? GROUP BY month ORDER BY month"
        df = pd.read_sql(query, self.dw.conn, params=[category])
        if df.empty: return None
        df['month'] = pd.to_datetime(df['month'])
        fig, ax = plt.subplots(figsize=(8,4))
        sns.lineplot(data=df, x='month', y='revenue', marker='o', linewidth=2, ax=ax)
        ax.set_title(f'Динамика выручки: {category}')
        ax.tick_params(axis='x', rotation=45)
        path = f'{PLOTS_DIR}/trend_{category}.png'
        plt.tight_layout(); plt.savefig(path, dpi=150); plt.close()
        return path

    def get_reports(self):
        r1 = pd.read_sql("SELECT city, SUM(total_revenue) as revenue FROM sales_mart WHERE year=2025 AND quarter=4 GROUP BY city ORDER BY revenue DESC", self.dw.conn)
        r2 = pd.read_sql("SELECT p.product_name, SUM(f.revenue) as revenue FROM fact_sales f JOIN dim_product p USING(product_id) GROUP BY p.product_id ORDER BY revenue DESC LIMIT 10", self.dw.conn)
        r3 = pd.read_sql("SELECT s.store_id, s.city, s.store_type, ROUND(SUM(f.revenue)/COUNT(*), 2) as avg_check FROM fact_sales f JOIN dim_store s USING(store_id) GROUP BY s.store_id ORDER BY avg_check DESC LIMIT 5", self.dw.conn)
        r4 = pd.read_sql("SELECT supplier, SUM(total_revenue) as revenue, ROUND(SUM(total_revenue)*100.0/(SELECT SUM(total_revenue) FROM sales_mart), 2) as share_pct FROM sales_mart GROUP BY supplier ORDER BY revenue DESC", self.dw.conn)
        return r1, r2, r3, r4

# =============================================================================
# 6. КОНСОЛЬНОЕ ПРИЛОЖЕНИЕ
# =============================================================================
class ConsoleApp:
    def __init__(self):
        self.dw = DataWarehouse()
        self.dw.connect()
        self.dw.init_schema()
        self.etl = ETLProcessor(self.dw)
        self.mart = DataMart(self.dw)
        self.analytics = AnalyticsEngine(self.dw)

    def clear(self): os.system('cls' if os.name == 'nt' else 'clear')

    def print_header(self):
        self.clear()
        print("="*60)
        print("  ИАС РОЗНИЧНЫХ ПРОДАЖ | Консольный интерфейс")
        print("="*60)

    def run(self):
        self.clear()
        while True:
            self.print_header()
            print("\n📋 ГЛАВНОЕ МЕНЮ:")
            print("1. 🔄 Загрузить и очистить данные (ETL)")
            print("2. 📊 Построить витрину данных (Data Mart)")
            print("3. 📈 Аналитика: ABC/XYZ + Матрица + Графики")
            print("4. 📄 Сформировать отчёты")
            print("5. ℹ️ Справка / О программе")
            print("0. 🚪 Выход")
            
            choice = input("\n👉 Выберите действие (0-5): ").strip()
            
            if choice == '1':
                generate_test_data()
                self.etl.run()
            elif choice == '2':
                self.mart.build()
            elif choice == '3':
                self.menu_analytics()
            elif choice == '4':
                self.menu_reports()
            elif choice == '5':
                self.show_help()
            elif choice == '0':
                print("👋 Завершение работы...")
                self.dw.close()
                break
            else:
                print("⚠️ Неверный ввод. Попробуйте снова.")
            input("\n⏎ Нажмите Enter для возврата в меню...")

    def menu_analytics(self):
        self.clear()
        print("📈 АНАЛИТИЧЕСКИЙ МОДУЛЬ")
        print("1. 📦 ABC-анализ (выручка)")
        print("2. 🌊 XYZ-анализ (стабильность спроса)")
        print("3. 🧩 Матрица ABC-XYZ (тепловая карта)")
        print("4. 📉 Динамика выручки по категории")
        print("🔙 0. Назад")
        
        ch = input("\n👉 Выбор: ").strip()
        if ch == '1':
            df = self.analytics.abc_analysis()
            print("\n📊 Результаты ABC-анализа:")
            print(df.to_string(index=False))
            print(f"\n🖼 График сохранён: {self.analytics.plot_abc()}")
        elif ch == '2':
            df = self.analytics.xyz_analysis()
            print("\n📊 Результаты XYZ-анализа:")
            print(df.to_string(index=False))
            print(f"\n🖼 График сохранён: {self.analytics.plot_xyz()}")
        elif ch == '3':
            merged, _ = self.analytics.abc_xyz_matrix()
            print("\n📊 Матрица ABC-XYZ:")
            print(merged[['product_id','matrix']].to_string(index=False))
            print(f"\n🖼 Тепловая карта сохранена: {self.analytics.plot_matrix()}")
        elif ch == '4':
            cats = pd.read_sql("SELECT DISTINCT category FROM dim_product", self.dw.conn)['category'].tolist()
            print(f"\n📂 Доступные категории: {', '.join(cats)}")
            cat = input("👉 Введите категорию: ").strip()
            path = self.analytics.plot_category_trend(cat)
            if path: print(f"🖼 График сохранён: {path}")
        elif ch == '0': return

    def menu_reports(self):
        self.clear()
        print("📄 ОТЧЁТЫ")
        r1, r2, r3, r4 = self.analytics.get_reports()
        print("\n1️⃣ Выручка за последний квартал по городам:")
        print(r1.to_string(index=False))
        print("\n2️⃣ Топ-10 товаров по выручке:")
        print(r2.to_string(index=False))
        print("\n3️⃣ Топ-5 магазинов по среднему чеку:")
        print(r3.to_string(index=False))
        print("\n4️⃣ Отчёт по поставщикам (доля %):")
        print(r4.to_string(index=False))

    def show_help(self):
        self.clear()
        print("="*60)
        print("ℹ️ СПРАВКА")
        print("="*60)
        print("👤 Автор: Студент | 🎓 Группа: ИТ-2026 | 📅 Дата: 27.05.2026")
        print("\n🔧 Реализовано:")
        print("• ETL: очистка пропусков, валидация ссылок, расчёт revenue")
        print("• SQLite: транзакционная загрузка, проверка целостности")
        print("• Витрина: агрегация по времени, товарам, магазинам")
        print("• Аналитика: ABC (80/15/5), XYZ (CV 0-10/10-25/>25), матрица")
        print("• Визуализация: графики сохраняются в папку /plots/")
        print("• Отчёты: квартальная выручка, топы, доли поставщиков")
        print("="*60)

if __name__ == "__main__":
    app = ConsoleApp()
    try:
        app.run()
    except KeyboardInterrupt:
        print("\n⚠️ Прервано пользователем.")
        app.dw.close()
    except Exception as e:
        print(f"\n💥 Критическая ошибка: {e}")
        app.dw.close()