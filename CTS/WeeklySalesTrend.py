import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("salesweekly.csv")
df['datum'] = pd.to_datetime(df['datum'])

# Create Year column
df['Year'] = df['datum'].dt.year

# Total weekly sales
product_cols = ['M01AB','M01AE','N02BA','N02BE','N05B','N05C','R03','R06']
df['Total_Sales'] = df[product_cols].sum(axis=1)

# ---- SELECT YEAR HERE ----
selected_year = 2014

df_year = df[df['Year'] == selected_year]

# Plot weekly sales trend
plt.figure()
plt.plot(df_year['datum'], df_year['Total_Sales'], marker='o')
plt.xlabel('Week')
plt.ylabel('Total Weekly Sales')
plt.title(f'Weekly Sales Trend - {selected_year}')
plt.show()



df_year['WoW_Growth_%'] = df_year['Total_Sales'].pct_change() * 100

plt.figure()
plt.plot(df_year['datum'], df_year['WoW_Growth_%'], marker='o')
plt.axhline(0)
plt.xlabel('Week')
plt.ylabel('Week-to-Week Growth (%)')
plt.title(f'Week-to-Week Sales Growth - {selected_year}')
plt.show()

