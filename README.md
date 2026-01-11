# YouTube Trending Videos Analysis

## Project Overview
This project analyzes YouTube trending videos to uncover patterns, identify the most popular categories, and measure engagement metrics. An optional Machine Learning model is also included to predict videos likely to trend based on engagement data.

---

## Dataset
- **Source:** Kaggle YouTube Trending Dataset ([link](https://www.kaggle.com/datasnaek/youtube-new))  
- **Files:** Country-specific CSV files (e.g., `USvideos.csv`, `INvideos.csv`, `PKvideos.csv`)  
- **Columns:**
  - `video_id` – Unique identifier for each video  
  - `title` – Video title  
  - `channel_title` – Name of the channel  
  - `category_id` – Video category ID  
  - `publish_time` – Date and time when the video was published  
  - `views` – Total number of views  
  - `likes` – Total number of likes  
  - `dislikes` – Total number of dislikes  
  - `comment_count` – Total number of comments  
  - `trending_date` – Date when the video started trending  
  - `country` – Country where the video is trending
  - ## Tools & Technologies
- **Programming Language:** Python  
- **Environment:** Jupyter Notebook  
- **Libraries:**
  - `pandas` – Data manipulation  
  - `numpy` – Numerical computations  
  - `matplotlib` & `seaborn` – Data visualization  
  - `scikit-learn` – Machine Learning (optional)  

---

## Methodology

### 1. Data Cleaning
- Remove duplicate rows
- - Convert `publish_time` to datetime format  

```python
df.drop_duplicates(inplace=True)
df['publish_time'] = pd.to_datetime(df['publish_time'])

### Exploratory Data Analysis (EDA)
-Identify most trending categories
-Examine the relationship between views and likes
-Find the most popular channels
-Explore correlations between numerical variables

sns.heatmap(df[['views','likes','dislikes','comment_count']].corr(), annot=True)
sns.barplot(x='category_id', y='views', data=df)
sns.scatterplot(x='views', y='likes', data=df)

### Feature Engineering
-Calculate engagement metrics for analysis

df['like_ratio'] = df['likes'] / df['views']
df['comment_ratio'] = df['comment_count'] / df['views']

### Machine Learning
-Predict whether a video will trend highly based on engagement metrics
-Example using Logistic Regression:

from sklearn.linear_model import LogisticRegression
X = df[['views','likes','dislikes','comment_count']]
y = df['trending_class']  # 1 for high trending, 0 for low
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

### Insights & Conclusions
-Entertainment and Music are the most trending categories
-Views and Likes have a strong correlation
-Early-published videos have a higher chance of trending
-Higher engagement increases the likelihood of a video trending

###Key Visuals
-Top 10 trending categories
-Scatter plot of Views vs Likes
-Top 10 most popular channels
-Correlation heatmap of engagement metrics
