

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


sns.set(style="whitegrid", context="talk")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Génération de données fictives

def generate_fake_data(n_orders=1000):
    np.random.seed(42)
    products = ["T-shirt", "Casquette", "Chaussures", "Sac", "Lunettes", "Montre", "Pantalon", "Sweat"]
    categories = ["Vêtements", "Accessoires", "Chaussures"]
    countries = ["France", "USA", "Allemagne", "Canada", "Turquie", "Congo", "UK"]

    data = {
        "order_id": np.arange(1, n_orders+1),
        "order_date": pd.to_datetime("2025-01-01") + pd.to_timedelta(np.random.randint(0, 180, n_orders), unit='D'),
        "product": np.random.choice(products, n_orders),
        "category": np.random.choice(categories, n_orders),
        "quantity": np.random.randint(1, 5, n_orders),
        "price": np.round(np.random.uniform(10, 200, n_orders), 2),
        "customer_id": np.random.randint(1, 300, n_orders),
        "country": np.random.choice(countries, n_orders)
    }
    df = pd.DataFrame(data)
    df["revenue"] = df["quantity"] * df["price"]
    return df

def save_and_show(fig, name):
    out_path = OUTPUT_DIR / name
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.show()
    plt.close(fig)

# -----------------------
# Analyses & Graphiques
# -----------------------
def summary_stats(df):
    print("=== RÉSUMÉ DES DONNÉES ===")
    print("Période :", df['order_date'].min().date(), "->", df['order_date'].max().date())
    print("Nombre total de commandes :", df["order_id"].nunique())
    print("Nombre de clients uniques :", df["customer_id"].nunique())
    print("Revenu total :", round(df["revenue"].sum(), 2))
    print("Revenu moyen par commande :", round(df.groupby("order_id")["revenue"].sum().mean(), 2))
    print()

def plot_sales_monthly(df):
    sales_monthly = df.groupby(df["order_date"].dt.to_period("M"))["revenue"].sum()
    sales_monthly.index = sales_monthly.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(12,6))
    ax.plot(sales_monthly.index, sales_monthly.values, marker="o", linewidth=2)
    ax.set_title("Évolution des ventes mensuelles (revenue)")
    ax.set_ylabel("Revenu ($)")
    ax.set_xlabel("Mois")
    ax.grid(alpha=0.3)
    save_and_show(fig, "sales_monthly.png")

def plot_top_products(df, top_n=10):
    top_products = df.groupby("product")["revenue"].sum().sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(12,6))
    sns.barplot(x=top_products.values, y=top_products.index, ax=ax, palette="viridis")
    ax.set_title(f"Top {top_n} produits par revenu")
    ax.set_xlabel("Revenu ($)")
    ax.set_ylabel("Produit")
    save_and_show(fig, "top_products.png")

def plot_category_pie(df):
    category_sales = df.groupby("category")["revenue"].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(8,8))
    ax.pie(category_sales.values, labels=category_sales.index, autopct='%1.1f%%', startangle=140)
    ax.set_title("Répartition du chiffre d'affaires par catégorie")
    save_and_show(fig, "category_share.png")

def rfm_segmentation(df):
    last_date = df["order_date"].max()
    rfm = df.groupby("customer_id").agg({
        "order_date": lambda x: (last_date - x.max()).days,
        "order_id": "nunique",
        "revenue": "sum"
    }).rename(columns={"order_date":"Recence", "order_id":"Frequence", "revenue":"Montant"})

    rfm["R_Score"] = pd.qcut(rfm["Recence"], 4, labels=[4,3,2,1], duplicates='drop').astype(int)
    rfm["F_Score"] = pd.qcut(rfm["Frequence"].rank(method="first"), 4, labels=[1,2,3,4], duplicates='drop').astype(int)
    rfm["M_Score"] = pd.qcut(rfm["Montant"], 4, labels=[1,2,3,4], duplicates='drop').astype(int)
    rfm["RFM_Score"] = rfm["R_Score"] + rfm["F_Score"] + rfm["M_Score"]
    rfm["RFM_Label"] = rfm["R_Score"].astype(str) + rfm["F_Score"].astype(str) + rfm["M_Score"].astype(str)

    print("\n=== Exemple RFM (5 premières lignes) ===")
    print(rfm.head())

    fig, ax = plt.subplots(figsize=(10,5))
    sns.histplot(rfm["RFM_Score"], bins=12, ax=ax)
    ax.set_title("Distribution des scores RFM")
    ax.set_xlabel("Score RFM (R+F+M)")
    save_and_show(fig, "rfm_distribution.png")

    rfm["segment"] = "mid"
    rfm.loc[rfm["RFM_Score"] >= 10, "segment"] = "vip"
    rfm.loc[rfm["RFM_Score"] <= 6, "segment"] = "at_risk"
    print("\nSegments clients (counts):\n", rfm["segment"].value_counts())
    return rfm

def plot_correlation_heatmap(df):
    numeric = df[["quantity","price","revenue"]]
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(corr, annot=True, cmap="Blues", ax=ax)
    ax.set_title("Heatmap des corrélations (quantity, price, revenue)")
    save_and_show(fig, "heatmap_corr.png")

def plot_top_countries(df, top_n=10):
    country_sales = df.groupby("country")["revenue"].sum().sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(12,6))
    sns.barplot(x=country_sales.values, y=country_sales.index, ax=ax, palette="magma")
    ax.set_title(f"Top {top_n} pays par chiffre d'affaires")
    ax.set_xlabel("Revenu ($)")
    save_and_show(fig, "top_countries.png")

# -----------------------
# Pipeline principal,  on met  la  premiere pipe ici
# -----------------------
def run_all():
    df = generate_fake_data()
    summary_stats(df)
    plot_sales_monthly(df)
    plot_top_products(df, top_n=10)
    plot_category_pie(df)
    rfm = rfm_segmentation(df)
    plot_correlation_heatmap(df)
    plot_top_countries(df, top_n=10)
    rfm.to_csv(OUTPUT_DIR / "rfm_customers.csv", index=True)
    print(f"\nAnalyses terminées. Résultats sauvegardés dans : {OUTPUT_DIR.resolve()}")

# -----------------------
# Lancement
# -----------------------
if __name__ == "__main__":
    run_all()
