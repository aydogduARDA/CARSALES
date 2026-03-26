

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error, r2_score
import warnings

# Sklearn uyarılarını gizlemek için (terminali temiz tutar)
warnings.filterwarnings("ignore")

# ==========================================
# 1. VERİ YÜKLEME VE TEMİZLEME
# ==========================================
df = pd.read_excel('CarSales.xlsx')
cols = ['Price_in_thousands', 'Horsepower', 'Engine_size', 'Curb_weight']
df_clean = df[cols].dropna()

y = df_clean['Price_in_thousands']
X_hp = df_clean[['Horsepower']]
X_multi = df_clean[['Horsepower', 'Engine_size', 'Curb_weight']]
X_multi_3d = df_clean[['Horsepower', 'Engine_size']]

# ==========================================
# A. BASİT DOĞRUSAL REGRESYON
# ==========================================
simple_model = LinearRegression()
simple_model.fit(X_hp, y)
y_pred_simple = simple_model.predict(X_hp)

plt.figure(figsize=(10, 6))
plt.scatter(X_hp, y, color='blue', alpha=0.5, label='Data Points')
plt.plot(X_hp, y_pred_simple, color='red', linewidth=2, label='Simple Linear Fit')
plt.title('A - Simple Linear Regression')
plt.xlabel('Horsepower (HP)')
plt.ylabel('Price (in $1000s)')
plt.legend()
plt.show() 

# ==========================================
# B. ÇOKLU DOĞRUSAL REGRESYON (3D)
# ==========================================
multi_model = LinearRegression()
multi_model.fit(X_multi, y)
y_pred_multi = multi_model.predict(X_multi)

model_3d = LinearRegression()
model_3d.fit(X_multi_3d, y)

x_surf, y_surf = np.meshgrid(
    np.linspace(df_clean['Horsepower'].min(), df_clean['Horsepower'].max(), 20),
    np.linspace(df_clean['Engine_size'].min(), df_clean['Engine_size'].max(), 20)
)
X_grid = pd.DataFrame({'Horsepower': x_surf.ravel(), 'Engine_size': y_surf.ravel()})
fittedY = model_3d.predict(X_grid).reshape(x_surf.shape)

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')
ax.scatter(df_clean['Horsepower'], df_clean['Engine_size'], y, c='blue', marker='o', alpha=0.6, label='Data Points')
ax.plot_surface(x_surf, y_surf, fittedY, color='lightblue', alpha=0.5)
ax.set_xlabel('X: Horsepower')
ax.set_ylabel('Y: Engine size (L)')
ax.set_zlabel('Z: Price (in $1000s)')
plt.title('B - Multiple Linear Regression Plane')
plt.show() 

# ==========================================
# C. POLİNOMİYAL REGRESYON (Degree=3)
# ==========================================
poly_features = PolynomialFeatures(degree=3)
X_poly = poly_features.fit_transform(X_hp)

poly_model = LinearRegression()
poly_model.fit(X_poly, y)
y_pred_poly = poly_model.predict(X_poly)

X_range = np.linspace(X_hp.min(), X_hp.max(), 100).reshape(-1, 1)
X_range_df = pd.DataFrame(X_range, columns=['Horsepower'])
y_range_poly = poly_model.predict(poly_features.transform(X_range_df))

plt.figure(figsize=(10, 6))
plt.scatter(X_hp, y, color='blue', alpha=0.5, label='Data Points')
plt.plot(X_range, y_range_poly, color='green', linewidth=2, label='Polynomial Fit (Deg=3)')
plt.title('C - Polynomial Regression')
plt.xlabel('Horsepower (HP)')
plt.ylabel('Price (in $1000s)')
plt.legend()
plt.show() 

# ==========================================
# D. RIDGE REGRESYON (İki Çizgili Görsel)
# ==========================================
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 1. Tablo hesaplamaları için ana modeli (Degree=3) eğitiyoruz
ridge_model = Ridge(alpha=10)
ridge_model.fit(X_poly, y)
y_pred_ridge = ridge_model.predict(X_poly)

# 2. Grafik için sayıların patlamasını engelleyen (StandardScaler) yapı
X_range_df = pd.DataFrame(X_range, columns=['Horsepower'])

# Aşırı öğrenen model (Yeşil Çizgi - Düşük Alpha, yüksek derece)
overfit_model = make_pipeline(PolynomialFeatures(degree=7), StandardScaler(), Ridge(alpha=0.001))
overfit_model.fit(X_hp, y)
y_range_overfit = overfit_model.predict(X_range_df)

# Düzeltilmiş model (Turuncu Çizgi - Yüksek Alpha, modeli dengeler)
smooth_model = make_pipeline(PolynomialFeatures(degree=7), StandardScaler(), Ridge(alpha=100))
smooth_model.fit(X_hp, y)
y_range_smooth = smooth_model.predict(X_range_df)

plt.figure(figsize=(10, 6))
plt.scatter(X_hp, y, color='blue', alpha=0.5, label='Data Points')
plt.plot(X_range, y_range_overfit, color='green', linestyle='--', linewidth=2, label='Ridge (Alpha=0.001) - Overfitted')
plt.plot(X_range, y_range_smooth, color='orange', linewidth=2.5, label='Ridge (Alpha=100) - Smoother Fit')
plt.title('D - Ridge Regression (Effect of Alpha)')
plt.xlabel('Horsepower (HP)')
plt.ylabel('Price (in $1000s)')
plt.ylim(0, 100) # Eksenin yukarı doğru patlamasını engeller
plt.legend()
plt.show()