import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(page_title="Sales Dashboard", page_icon="📊", layout="wide")

# Load data
@st.cache_data
def load_data():
    monthly = pd.read_csv("salesmonthly.csv")
    monthly['datum'] = pd.to_datetime(monthly['datum'])
    monthly.set_index('datum', inplace=True)
    
    weekly = pd.read_csv("salesweekly.csv")
    weekly['datum'] = pd.to_datetime(weekly['datum'])
    weekly['Year'] = weekly['datum'].dt.year
    
    daily = pd.read_csv("salesdaily.csv")
    
    return monthly, weekly, daily

PRODUCTS = ['M01AB', 'M01AE', 'N02BA', 'N02BE', 'N05B', 'N05C', 'R03', 'R06']

try:
    df_monthly, df_weekly, df_daily = load_data()
    
    # Sidebar
    st.sidebar.title("📊 Sales Analytics")
    page = st.sidebar.radio("Navigate", 
        ["🏠 Dashboard", "📈 Monthly Forecast", "📅 Weekly Trends", "🗓️ Weekend vs Weekday"])
    
    # ===== HOME PAGE =====
    if page == "🏠 Dashboard":
        st.title("🏥 Sales Analytics Dashboard")
        
        # Metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Categories", len(PRODUCTS))
        col2.metric("Months", len(df_monthly))
        col3.metric("Date Range", f"{df_monthly.index.min().year}-{df_monthly.index.max().year}")
        col4.metric("Latest Total", f"{df_monthly[PRODUCTS].iloc[-1].sum():,.0f}")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📈 Total Monthly Sales")
            df_monthly['Total'] = df_monthly[PRODUCTS].sum(axis=1)
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df_monthly.index, df_monthly['Total'], linewidth=2)
            ax.fill_between(df_monthly.index, df_monthly['Total'], alpha=0.3)
            ax.set_xlabel('Date')
            ax.set_ylabel('Sales')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            st.subheader("🎯 Category Distribution")
            latest = df_monthly[PRODUCTS].iloc[-1]
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(PRODUCTS, latest, color=plt.cm.Set3(range(len(PRODUCTS))))
            ax.set_xlabel('Category')
            ax.set_ylabel('Sales')
            plt.xticks(rotation=45)
            ax.grid(True, alpha=0.3, axis='y')
            st.pyplot(fig)
    
    # ===== MONTHLY FORECAST =====
    elif page == "📈 Monthly Forecast":
        st.title("📈 Monthly Sales Forecasting")
        
        col1, col2, col3 = st.columns(3)
        category = col1.selectbox("Category", PRODUCTS, index=3)
        target_year = col2.number_input("Year", 2020, 2030, 2020)
        target_month = col3.number_input("Month", 1, 12, 1)
        
        if st.button("🔮 Forecast", type="primary"):
            ts = df_monthly[category]
            
            with st.spinner('Forecasting...'):
                model = SARIMAX(ts, order=(1,1,1), seasonal_order=(1,1,1,12),
                               enforce_stationarity=False, enforce_invertibility=False)
                results = model.fit(disp=False)
                
                months_ahead = (target_year - ts.index[-1].year) * 12 + (target_month - ts.index[-1].month)
                
                if months_ahead > 0:
                    forecast = results.get_forecast(steps=months_ahead)
                    prediction = forecast.predicted_mean.iloc[-1]
                    conf_int = forecast.conf_int().iloc[-1]
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("🎯 Predicted", f"{prediction:.2f}")
                    col2.metric("📉 Lower", f"{conf_int[0]:.2f}")
                    col3.metric("📈 Upper", f"{conf_int[1]:.2f}")
                    
                    # Plot
                    forecast_idx = pd.date_range(start=ts.index[-1] + pd.offsets.MonthEnd(1),
                                                periods=months_ahead, freq='M')
                    
                    fig, ax = plt.subplots(figsize=(14, 6))
                    ax.plot(ts.index, ts, label='Historical', linewidth=2)
                    ax.plot(forecast_idx, forecast.predicted_mean, label='Forecast', 
                           linewidth=2, linestyle='--')
                    ax.fill_between(forecast_idx, conf_int[0], conf_int[1], alpha=0.2)
                    ax.axvline(pd.Timestamp(target_year, target_month, 1), 
                              linestyle=':', color='red', label='Target')
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Sales')
                    ax.set_title(f'{category} Forecast')
                    ax.legend()
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
                else:
                    st.error("Target must be in the future!")
        else:
            st.info("Set parameters and click Forecast")
    
    # ===== WEEKLY TRENDS =====
    elif page == "📅 Weekly Trends":
        st.title("📅 Weekly Sales Trends")
        
        df_weekly['Total'] = df_weekly[PRODUCTS].sum(axis=1)
        years = sorted(df_weekly['Year'].unique())
        selected_year = st.selectbox("Year", years, index=len(years)-1)
        
        df_year = df_weekly[df_weekly['Year'] == selected_year].copy()
        df_year['Growth_%'] = df_year['Total'].pct_change() * 100
        
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Sales", f"{df_year['Total'].sum():,.0f}")
        col2.metric("Avg Weekly", f"{df_year['Total'].mean():,.0f}")
        col3.metric("Avg Growth", f"{df_year['Growth_%'].mean():.2f}%")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader(f"📈 Weekly Trend - {selected_year}")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(df_year['datum'], df_year['Total'], marker='o', linewidth=2)
            ax.fill_between(df_year['datum'], df_year['Total'], alpha=0.3)
            ax.set_xlabel('Week')
            ax.set_ylabel('Sales')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            st.subheader(f"📊 WoW Growth - {selected_year}")
            fig, ax = plt.subplots(figsize=(10, 5))
            colors = ['green' if x >= 0 else 'red' for x in df_year['Growth_%']]
            ax.bar(df_year['datum'], df_year['Growth_%'], color=colors, alpha=0.7)
            ax.axhline(0, color='black', linewidth=1)
            ax.set_xlabel('Week')
            ax.set_ylabel('Growth (%)')
            ax.grid(True, alpha=0.3, axis='y')
            plt.xticks(rotation=45)
            st.pyplot(fig)
    
    # ===== WEEKEND VS WEEKDAY =====
    elif page == "🗓️ Weekend vs Weekday":
        st.title("🗓️ Weekend vs Weekday Analysis")
        
        df_daily['Day_Type'] = df_daily['Weekday Name'].apply(
            lambda x: 'Weekend' if x in ['Saturday', 'Sunday'] else 'Weekday')
        df_daily['Total'] = df_daily[PRODUCTS].sum(axis=1)
        
        col1, col2 = st.columns(2)
        year = col1.number_input("Year", int(df_daily['Year'].min()), 
                                 int(df_daily['Year'].max()), int(df_daily['Year'].max()))
        month = col2.number_input("Month", 1, 12, 1)
        
        filtered = df_daily[(df_daily['Year'] == year) & (df_daily['Month'] == month)]
        
        if len(filtered) > 0:
            comparison = filtered.groupby('Day_Type')['Total'].mean().reset_index()
            
            weekday = comparison[comparison['Day_Type'] == 'Weekday']['Total'].values[0] if 'Weekday' in comparison['Day_Type'].values else 0
            weekend = comparison[comparison['Day_Type'] == 'Weekend']['Total'].values[0] if 'Weekend' in comparison['Day_Type'].values else 0
            
            col1, col2, col3 = st.columns(3)
            col1.metric("📅 Weekday Avg", f"{weekday:,.0f}")
            col2.metric("🎉 Weekend Avg", f"{weekend:,.0f}")
            diff_pct = ((weekend - weekday) / weekday * 100) if weekday > 0 else 0
            col3.metric("Difference", f"{weekend - weekday:,.0f}", f"{diff_pct:.1f}%")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Average Sales")
                fig, ax = plt.subplots(figsize=(8, 6))
                bars = ax.bar(comparison['Day_Type'], comparison['Total'], 
                             color=['#2ca02c', '#ff7f0e'], alpha=0.7)
                ax.set_ylabel('Average Sales')
                ax.set_title(f'Weekend vs Weekday ({month}/{year})')
                ax.grid(True, alpha=0.3, axis='y')
                for bar in bars:
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{int(height):,}', ha='center', va='bottom')
                st.pyplot(fig)
            
            with col2:
                st.subheader("🥧 Distribution")
                fig, ax = plt.subplots(figsize=(8, 6))
                totals = filtered.groupby('Day_Type')['Total'].sum()
                ax.pie(totals, labels=totals.index, autopct='%1.1f%%',
                      colors=['#2ca02c', '#ff7f0e'], startangle=90)
                ax.set_title(f'Sales Distribution ({month}/{year})')
                st.pyplot(fig)
        else:
            st.warning(f"No data for {year}-{month:02d}")

except FileNotFoundError as e:
    st.error(f"❌ Error loading files: {e}")
    st.info("Please ensure salesmonthly.csv, salesweekly.csv, and salesdaily.csv are in the same directory")
except Exception as e:
    st.error(f"❌ Error: {e}")