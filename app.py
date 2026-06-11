import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats

# ============================================
# PAGE CONFIG
# ============================================

st.set_page_config(
    page_title="Myntra Fashion Analytics Dashboard",
    page_icon="🛍️",
    layout="wide"
)

# ============================================
# LOAD DATA
# ============================================

@st.cache_data
def load_data():
    return pd.read_csv("myntra_dataset (2).csv")

df = load_data()

# ============================================
# SIDEBAR
# ============================================

st.sidebar.title("🛍️ Myntra Dashboard")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Visual Analysis",
        "Non Visual Analysis",
        "Probability & Statistics",
        "Business Insights"
    ]
)

# ============================================
# FILTERS
# ============================================

st.sidebar.header("Filters")

selected_brands = st.sidebar.multiselect(
    "Select Brand",
    sorted(df['brand_name'].dropna().unique())
)

if selected_brands:
    df = df[df['brand_name'].isin(selected_brands)]

price_range = st.sidebar.slider(
    "Price Range",
    min_value=int(df['price'].min()),
    max_value=int(df['price'].max()),
    value=(
        int(df['price'].min()),
        int(df['price'].max())
    )
)

df = df[
    (df['price'] >= price_range[0]) &
    (df['price'] <= price_range[1])
]

rating_filter = st.sidebar.slider(
    "Minimum Rating",
    float(df['ratings'].min()),
    float(df['ratings'].max()),
    float(df['ratings'].min())
)

df = df[df['ratings'] >= rating_filter]

if page == "Dashboard":

    st.title("🛍️ Myntra Fashion Analytics Dashboard")

    st.markdown("---")

    total_products = len(df)

    total_brands = df['brand_name'].nunique()

    avg_price = round(df['price'].mean(), 2)

    avg_rating = round(df['ratings'].mean(), 2)

    avg_discount = round(
        df['discount_percent'].mean() * 100,
        2
    )

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Products", total_products)
    c2.metric("Brands", total_brands)
    c3.metric("Avg Price", f"₹{avg_price}")
    c4.metric("Avg Rating", avg_rating)
    c5.metric("Avg Discount %", avg_discount)

    st.markdown("---")

    st.subheader("Dataset Health Report")

    health_df = pd.DataFrame({
        "Metric": [
            "Rows",
            "Columns",
            "Missing Values",
            "Duplicate Rows"
        ],
        "Value": [
            df.shape[0],
            df.shape[1],
            int(df.isnull().sum().sum()),
            int(df.duplicated().sum())
        ]
    })

    st.dataframe(
        health_df,
        use_container_width=True
    )

    st.subheader("Column Information")

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(dtype_df)

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    csv = df.to_csv(index=False)

    st.download_button(
        label="Download Filtered Dataset",
        data=csv,
        file_name="filtered_myntra_data.csv",
        mime="text/csv"
    )

# =====================================================
# VISUAL ANALYSIS
# =====================================================

elif page == "Visual Analysis":

    st.title("📊 Visual Analysis Dashboard")

    # -----------------------------------
    # Top 10 Brands
    # -----------------------------------

    st.subheader("Top 10 Brands by Product Count")

    top_brands = (
        df['brand_name']
        .value_counts()
        .head(10)
        .reset_index()
    )

    top_brands.columns = [
        'Brand',
        'Count'
    ]

    fig = px.bar(
        top_brands,
        x='Brand',
        y='Count',
        color='Count',
        text='Count'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Top brands contribute the majority of products available in the dataset."
    )

    # -----------------------------------
    # Top Rated Brands
    # -----------------------------------

    st.subheader("Top Rated Brands")

    rating_df = (
        df.groupby('brand_name')['ratings']
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.bar(
        rating_df,
        x='brand_name',
        y='ratings',
        color='ratings',
        text='ratings'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "These brands maintain the highest average customer satisfaction."
    )

    # -----------------------------------
    # Most Expensive Brands
    # -----------------------------------

    st.subheader("Most Expensive Brands")

    expensive_df = (
        df.groupby('brand_name')['price']
        .mean()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.bar(
        expensive_df,
        x='brand_name',
        y='price',
        color='price',
        text='price'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Premium brands maintain significantly higher average prices."
    )

    # -----------------------------------
    # Price Distribution
    # -----------------------------------

    st.subheader("Price Distribution")

    fig = px.histogram(
        df,
        x='price',
        nbins=30
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Most products belong to affordable and mid-range price categories."
    )

    # -----------------------------------
    # Ratings Distribution
    # -----------------------------------

    st.subheader("Ratings Distribution")

    fig = px.histogram(
        df,
        x='ratings',
        nbins=20
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Most products receive ratings above 4."
    )

    # -----------------------------------
    # Discount Distribution
    # -----------------------------------

    st.subheader("Discount Distribution")

    fig = px.histogram(
        df,
        x='discount_percent',
        nbins=20
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Large discounts are common throughout the dataset."
    )

    # -----------------------------------
    # KDE Plot
    # -----------------------------------

    st.subheader("Price Density (KDE)")

    fig, ax = plt.subplots(figsize=(8,4))

    sns.kdeplot(
        df['price'],
        fill=True,
        ax=ax
    )

    st.pyplot(fig)

    st.success(
        "Product prices are concentrated in lower price ranges."
    )

    # -----------------------------------
    # Pie Chart
    # -----------------------------------

    st.subheader("Top 5 Brand Share")

    pie_df = (
        df['brand_name']
        .value_counts()
        .head(5)
        .reset_index()
    )

    pie_df.columns = [
        'Brand',
        'Count'
    ]

    fig = px.pie(
        pie_df,
        names='Brand',
        values='Count'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "A small number of brands dominate product inventory."
    )

    # -----------------------------------
    # Price vs Ratings
    # -----------------------------------

    st.subheader("Price vs Ratings")

    fig = px.scatter(
        df,
        x='price',
        y='ratings',
        color='ratings',
        hover_data=['brand_name']
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Higher prices do not necessarily result in better customer ratings."
    )

    # -----------------------------------
    # MRP vs Price
    # -----------------------------------

    st.subheader("MRP vs Price")

    fig = px.scatter(
        df,
        x='MRP',
        y='price',
        color='price'
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "A strong positive relationship exists between MRP and selling price."
    )

    # -----------------------------------
    # Correlation Heatmap
    # -----------------------------------

    st.subheader("Correlation Heatmap")

    corr = df[
        [
            'price',
            'MRP',
            'discount_percent',
            'ratings',
            'number_of_ratings'
        ]
    ].corr()

    fig = px.imshow(
        corr,
        text_auto=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "MRP strongly influences selling price, while ratings have weak relationships with price and discounts."
    )

    # -----------------------------------
    # Boxplot
    # -----------------------------------

    st.subheader("Price Outlier Detection")

    fig, ax = plt.subplots(figsize=(8,3))

    sns.boxplot(
        x=df['price'],
        ax=ax
    )

    st.pyplot(fig)

    st.success(
        "Several premium-priced products act as outliers."
    )

    # -----------------------------------
    # Visual Summary
    # -----------------------------------

    st.subheader("📌 Visual Analysis Summary")

    st.info("""
    • Top brands dominate the inventory.

    • Most products belong to affordable and mid-range segments.

    • Customer ratings are generally positive.

    • Discounts are widely used.

    • MRP strongly determines selling price.

    • Premium products create significant outliers.

    • Price and discounts have little effect on ratings.
    """)

# =====================================================
# NON VISUAL ANALYSIS
# =====================================================

elif page == "Non Visual Analysis":

    st.title("📈 Non Visual Analysis")

    # ==========================================
    # Statistical Summary
    # ==========================================

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.info(
        "The statistical summary provides information about central tendency, dispersion, and distribution of numerical variables."
    )

    # ==========================================
    # Value Counts
    # ==========================================

    st.subheader("Brand Frequency Analysis")

    brand_count = (
        df['brand_name']
        .value_counts()
        .reset_index()
    )

    brand_count.columns = [
        'Brand',
        'Product Count'
    ]

    st.dataframe(
        brand_count,
        use_container_width=True
    )

    top_brand = brand_count.iloc[0]['Brand']

    st.success(
        f"{top_brand} has the highest number of products in the dataset."
    )

    # ==========================================
    # Top Rated Products
    # ==========================================

    st.subheader("Top Rated Products")

    top_products = (
        df.sort_values(
            'ratings',
            ascending=False
        )
        [
            [
                'brand_name',
                'pants_description',
                'ratings'
            ]
        ]
        .head(20)
    )

    st.dataframe(
        top_products,
        use_container_width=True
    )

    st.success(
        "These products have the highest customer ratings."
    )

    # ==========================================
    # Most Popular Products
    # ==========================================

    st.subheader("Most Popular Products")

    popular = (
        df.sort_values(
            'number_of_ratings',
            ascending=False
        )
        [
            [
                'brand_name',
                'pants_description',
                'number_of_ratings'
            ]
        ]
        .head(20)
    )

    st.dataframe(
        popular,
        use_container_width=True
    )

    st.success(
        "These products received the highest customer engagement."
    )

    # ==========================================
    # GroupBy Analysis
    # ==========================================

    st.subheader("Average Metrics by Brand")

    group_df = (
        df.groupby('brand_name')
        [
            [
                'price',
                'ratings',
                'discount_percent',
                'number_of_ratings'
            ]
        ]
        .mean()
        .sort_values(
            'ratings',
            ascending=False
        )
    )

    st.dataframe(
        group_df,
        use_container_width=True
    )

    highest_rating_brand = (
        group_df['ratings']
        .idxmax()
    )

    st.success(
        f"{highest_rating_brand} has the highest average rating."
    )

    # ==========================================
    # Highest Average Price
    # ==========================================

    st.subheader("Premium Brand Analysis")

    premium_brand = (
        group_df['price']
        .idxmax()
    )

    premium_price = (
        group_df['price']
        .max()
    )

    premium_df = (
        group_df
        .sort_values(
            'price',
            ascending=False
        )
        .head(20)
    )

    st.dataframe(
        premium_df,
        use_container_width=True
    )

    st.success(
        f"{premium_brand} has the highest average price of ₹{premium_price:.2f}"
    )

    # ==========================================
    # Highest Discount Brands
    # ==========================================

    st.subheader("Highest Discount Brands")

    discount_df = (
        group_df
        .sort_values(
            'discount_percent',
            ascending=False
        )
        .head(20)
    )

    st.dataframe(
        discount_df,
        use_container_width=True
    )

    st.success(
        "These brands rely heavily on discount strategies."
    )

    # ==========================================
    # Pivot Table
    # ==========================================

    st.subheader("Pivot Table Analysis")

    pivot = pd.pivot_table(
        df,
        index='brand_name',
        values=[
            'price',
            'ratings',
            'discount_percent',
            'number_of_ratings'
        ],
        aggfunc='mean'
    )

    st.dataframe(
        pivot,
        use_container_width=True
    )

    top_pivot_brand = (
        pivot['ratings']
        .idxmax()
    )

    st.success(
        f"{top_pivot_brand} appears as the highest-rated brand in pivot analysis."
    )

    # ==========================================
    # Crosstab Analysis
    # ==========================================

    st.subheader("Crosstab Analysis")

    temp_df = df.copy()

    temp_df['rating_category'] = pd.cut(
        temp_df['ratings'],
        bins=[0,3,4,5],
        labels=[
            'Low',
            'Medium',
            'High'
        ]
    )

    cross = pd.crosstab(
        temp_df['brand_name'],
        temp_df['rating_category']
    )

    st.dataframe(
        cross,
        use_container_width=True
    )

    if 'High' in cross.columns:

        best_brand = (
            cross['High']
            .idxmax()
        )

        best_count = (
            cross['High']
            .max()
        )

        st.success(
            f"{best_brand} has the highest number of highly-rated products ({best_count})."
        )

    # ==========================================
    # Top 10 High Rated Brands
    # ==========================================

    st.subheader("Top 10 Brands by Average Rating")

    rating_rank = (
        group_df
        .sort_values(
            'ratings',
            ascending=False
        )
        .head(10)
    )

    st.dataframe(
        rating_rank,
        use_container_width=True
    )

    # ==========================================
    # Top 10 Most Popular Brands
    # ==========================================

    st.subheader("Top 10 Brands by Customer Engagement")

    engagement_rank = (
        group_df
        .sort_values(
            'number_of_ratings',
            ascending=False
        )
        .head(10)
    )

    st.dataframe(
        engagement_rank,
        use_container_width=True
    )

    # ==========================================
    # Non Visual Summary
    # ==========================================

    st.subheader("📌 Non Visual Analysis Summary")

    st.info(f"""
    • {top_brand} has the largest product inventory.

    • {highest_rating_brand} has the highest average customer rating.

    • {premium_brand} is the most premium-priced brand.

    • Pivot table confirms brand-wise performance differences.

    • Crosstab analysis identifies brands with the highest number of highly-rated products.

    • Customer engagement is concentrated among a limited number of brands and products.

    • Brand reputation appears to influence ratings more than pricing.
    """)

# =====================================================
# PROBABILITY & STATISTICS
# =====================================================

elif page == "Probability & Statistics":

    st.title("🎯 Probability & Statistical Analysis")

    total = len(df)

    # =====================================
    # Basic Probability
    # =====================================

    st.subheader("Basic Probability Analysis")

    high_rating_prob = (
        len(df[df['ratings'] >= 4])
        / total
    )

    high_discount_prob = (
        len(df[df['discount_percent'] > 0.50])
        / total
    )

    premium_prob = (
        len(df[df['price'] > 3000])
        / total
    )

    c1,c2,c3 = st.columns(3)

    c1.metric(
        "P(High Rating)",
        f"{high_rating_prob:.2%}"
    )

    c2.metric(
        "P(High Discount)",
        f"{high_discount_prob:.2%}"
    )

    c3.metric(
        "P(Premium Product)",
        f"{premium_prob:.2%}"
    )

    # =====================================
    # Conditional Probability
    # =====================================

    st.subheader("Conditional Probability")

    high_discount_products = (
        df[df['discount_percent'] > 0.50]
    )

    conditional_prob = (
        len(
            high_discount_products[
                high_discount_products['ratings'] >= 4
            ]
        )
        /
        len(high_discount_products)
    )

    st.metric(
        "P(High Rating | High Discount)",
        f"{conditional_prob:.2%}"
    )

    st.success(
        f"""
        {conditional_prob:.2%} of highly discounted
        products are also highly rated.
        """
    )

    # =====================================
    # Joint Probability
    # =====================================

    st.subheader("Joint Probability")

    most_common_brand = (
        df['brand_name']
        .value_counts()
        .index[0]
    )

    joint_prob = (
        len(
            df[
                (df['brand_name'] == most_common_brand)
                &
                (df['ratings'] >= 4)
            ]
        )
        /
        total
    )

    st.metric(
        f"P({most_common_brand} AND High Rating)",
        f"{joint_prob:.2%}"
    )

    # =====================================
    # Correlation Analysis
    # =====================================

    st.subheader("Correlation Matrix")

    corr = df[
        [
            'price',
            'MRP',
            'discount_percent',
            'ratings',
            'number_of_ratings'
        ]
    ].corr()

    st.dataframe(
        corr,
        use_container_width=True
    )

    strongest = corr['price'].sort_values(
        ascending=False
    )

    st.success(
        """
        MRP has the strongest positive relationship
        with selling price.
        """
    )

    # =====================================
    # Skewness
    # =====================================

    st.subheader("Skewness Analysis")

    skew_df = pd.DataFrame({
        "Column":[
            "price",
            "MRP",
            "discount_percent",
            "ratings",
            "number_of_ratings"
        ],
        "Skewness":[
            df['price'].skew(),
            df['MRP'].skew(),
            df['discount_percent'].skew(),
            df['ratings'].skew(),
            df['number_of_ratings'].skew()
        ]
    })

    st.dataframe(skew_df)

    st.info(
        """
        Positive skewness indicates concentration
        of values in lower ranges with a long
        right tail.
        """
    )

    # =====================================
    # Kurtosis
    # =====================================

    st.subheader("Kurtosis Analysis")

    kurt_df = pd.DataFrame({
        "Column":[
            "price",
            "MRP",
            "discount_percent",
            "ratings",
            "number_of_ratings"
        ],
        "Kurtosis":[
            df['price'].kurt(),
            df['MRP'].kurt(),
            df['discount_percent'].kurt(),
            df['ratings'].kurt(),
            df['number_of_ratings'].kurt()
        ]
    })

    st.dataframe(kurt_df)

    st.info(
        """
        High positive kurtosis indicates
        significant outliers and heavy tails.
        """
    )

    # =====================================
    # Q-Q Plot
    # =====================================

    st.subheader("Q-Q Plot (Price)")

    fig, ax = plt.subplots(
        figsize=(8,5)
    )

    stats.probplot(
        df['price'],
        dist="norm",
        plot=ax
    )

    st.pyplot(fig)

    st.success(
        """
        Price data deviates from the reference
        line indicating non-normal distribution
        and extreme outliers.
        """
    )

    # =====================================
    # Outlier Detection
    # =====================================

    st.subheader("Outlier Detection")

    Q1 = df['price'].quantile(0.25)

    Q3 = df['price'].quantile(0.75)

    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR

    upper = Q3 + 1.5 * IQR

    outliers = df[
        (df['price'] < lower)
        |
        (df['price'] > upper)
    ]

    st.metric(
        "Total Price Outliers",
        len(outliers)
    )

    st.success(
        f"""
        {len(outliers)} products are identified
        as price outliers using the IQR method.
        """
    )

    # =====================================
    # Statistical Summary
    # =====================================

    st.subheader("📌 Statistical Summary")

    st.info(f"""
    • Probability of selecting a highly rated product:
      {high_rating_prob:.2%}

    • Probability of selecting a highly discounted product:
      {high_discount_prob:.2%}

    • Probability of selecting a premium product:
      {premium_prob:.2%}

    • {conditional_prob:.2%} of highly discounted
      products are also highly rated.

    • Price distribution is positively skewed.

    • Price exhibits high kurtosis due to
      premium product outliers.

    • Q-Q plot confirms non-normality.

    • MRP strongly influences selling price.
    """)
# =====================================================
# BUSINESS INSIGHTS
# =====================================================

elif page == "Business Insights":

    st.title("💡 Business Insights & Executive Summary")

    # =====================================
    # Overall Observation
    # =====================================

    st.header("1️⃣ Overall Observation")

    st.info("""
The Myntra fashion dataset is dominated by affordable and
mid-range products. Most products receive positive customer
ratings and significant discounts, while only a small portion
of products belong to the premium category.
""")

    # =====================================
    # Calculate Insights
    # =====================================

    total_products = len(df)

    total_brands = df['brand_name'].nunique()

    avg_price = round(df['price'].mean(),2)

    avg_rating = round(df['ratings'].mean(),2)

    avg_discount = round(
        df['discount_percent'].mean()*100,
        2
    )

    high_rating_prob = (
        len(df[df['ratings'] >= 4])
        / len(df)
    )

    premium_prob = (
        len(df[df['price'] > 3000])
        / len(df)
    )

    high_discount_prob = (
        len(df[df['discount_percent'] > 0.50])
        / len(df)
    )

    top_brand = (
        df['brand_name']
        .value_counts()
        .index[0]
    )

    top_brand_count = (
        df['brand_name']
        .value_counts()
        .iloc[0]
    )

    # =====================================
    # Key Insights
    # =====================================

    st.header("2️⃣ Key Insights")

    st.success(f"""
✅ Total Products Analysed: {total_products}

✅ Total Brands: {total_brands}

✅ Average Product Price: ₹{avg_price}

✅ Average Product Rating: {avg_rating}

✅ Average Discount: {avg_discount}%

✅ {high_rating_prob:.0%} of products are highly rated.

✅ {high_discount_prob:.0%} of products offer discounts above 50%.

✅ Only {premium_prob:.0%} of products are premium priced.

✅ {top_brand} has the highest product inventory
with {top_brand_count} products.

✅ MRP has a strong positive relationship with selling price.

✅ Customer ratings show weak correlation with price and discounts.

✅ Premium products create significant outliers in the dataset.
""")

    # =====================================
    # Business Recommendations
    # =====================================

    st.header("3️⃣ Recommendations")

    st.warning("""
1. Focus marketing efforts on highly-rated brands.

2. Increase inventory in the affordable and mid-range segment,
   as it represents the majority of products.

3. Improve product quality instead of relying heavily on discounts.

4. Use customer engagement metrics to identify best-selling products.

5. Create separate strategies for premium products since they
   behave differently from regular products.

6. Promote products with high ratings and high engagement
   to improve conversion rates.

7. Analyze low-rated brands and products to identify
   quality improvement opportunities.
""")

    # =====================================
    # SWOT Style Analysis
    # =====================================

    st.header("4️⃣ SWOT Analysis")

    col1,col2 = st.columns(2)

    with col1:

        st.success("""
### Strengths
- Large variety of products
- Strong customer ratings
- Competitive pricing
- High customer engagement
""")

        st.info("""
### Opportunities
- Expand top-performing brands
- Improve premium segment
- Personalized recommendations
- Better inventory planning
""")

    with col2:

        st.warning("""
### Weaknesses
- Heavy reliance on discounts
- Presence of low-performing products
- Uneven brand performance
""")

        st.error("""
### Threats
- Strong competition
- Customer preference changes
- Discount dependency
""")

    # =====================================
    # Executive Summary
    # =====================================

    st.header("5️⃣ Executive Summary")

    st.success("""
The analysis reveals that customer satisfaction is driven
more by brand reputation and product quality than by pricing
or discount strategies.

Most products belong to affordable and mid-range categories,
while premium products form a small percentage of the catalog.

The dataset shows strong positive correlation between MRP
and selling price, but customer ratings are largely independent
of product pricing.

Brands with consistently high ratings and customer engagement
should be prioritized for marketing and inventory expansion.
""")

    # =====================================
    # PPT Conclusion
    # =====================================

    st.header("6️⃣ Presentation Conclusion")

    st.info("""
✔ Most products are affordable and highly discounted.

✔ More than half of products receive ratings above 4.

✔ Discounts have little impact on ratings.

✔ Brand reputation influences customer satisfaction.

✔ MRP strongly determines selling price.

✔ Premium products create outliers in the dataset.

✔ Data-driven inventory and marketing decisions can improve sales performance.
""")

    # =====================================
    # Download Report
    # =====================================

    report = f'''
MYNTRA FASHION ANALYTICS REPORT

Overall Observation:
The dataset is dominated by affordable and mid-range products.

Key Insights:
- Total Products: {total_products}
- Total Brands: {total_brands}
- Average Price: ₹{avg_price}
- Average Rating: {avg_rating}
- Average Discount: {avg_discount}%
- High Rating Probability: {high_rating_prob:.2%}
- Premium Product Probability: {premium_prob:.2%}

Recommendations:
- Focus on highly-rated brands.
- Improve product quality.
- Expand mid-range inventory.
- Use customer engagement metrics.

Conclusion:
Customer satisfaction is influenced more by brand reputation
and product quality than by discounts or pricing.
'''

    st.download_button(
        label="📄 Download Project Report",
        data=report,
        file_name="Myntra_EDA_Report.txt",
        mime="text/plain"
    )
