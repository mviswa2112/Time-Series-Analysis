import pandas as pd
df=pd.read_csv("salesdaily.csv")
df.head()


weekend_days = ['Saturday', 'Sunday']

df['Day_Type'] = df['Weekday Name'].apply(
    lambda x: 'Weekend' if x in weekend_days else 'Weekday'
)


product_columns = ['M01AB','M01AE','N02BA','N02BE','N05B','N05C','R03','R06']

df['Total_Sales'] = df[product_columns].sum(axis=1)


year = int(input("Enter the Year:"))
month = int(input("Enter the Month:"))

filtered_df = df[(df['Year'] == year) & (df['Month'] == month)]


total_sales_comparison = (
    filtered_df
    .groupby('Day_Type')['Total_Sales']
    .mean()
    .reset_index()
)

import matplotlib.pyplot as plt

total_sales_comparison.plot(
    x='Day_Type',
    y='Total_Sales',
    kind='bar',
    title=f'Total Sales: Weekend vs Weekday ({month}/{year})',
    legend=False
)

plt.ylabel('Average Total Sales')
plt.show()

