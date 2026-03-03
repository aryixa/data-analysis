
# !pip install kagglehub --quiet
import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns, os, kagglehub
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, mean_absolute_error

path = kagglehub.dataset_download('algozee/spotyfy')
df = pd.read_csv(os.path.join(path,'spotify_global_trends.csv'))
df.head()

# Drop Missing Vals
df.dropna(inplace=True)
columns_to_encode = [col for col in ['genre', 'country'] if col in df.columns]
if columns_to_encode:
    df = pd.get_dummies(df, columns=columns_to_encode, prefix=['genre', 'country'])

# Creating Target Variables
df['Hit']=(df['pos']<=10).astype(int)
df['Trend_Label']=(df['stream_change']>0).astype(int)
df['stream_ratio'] = df['streams']/(df['7day']+1)
df['growth_rate'] = df['stream_change']/(df['streams']+1)

numerical_features = ['streams', 'stream_change', 'stream_ratio', 'growth_rate']
categorical_features_encoded = [col for col in df.columns if col.startswith('genre_') or col.startswith('country_')]
features = numerical_features + categorical_features_encoded

# X contains independent variables and y contains dependent variables.
X = df[features]
y_trend = df['Trend_Label']
y_hit = df['Hit']
y_viral = df['viral_score']

# Perform a single train_test_split to ensure consistency across all targets
X_train, X_test, y_trend_train, y_trend_test, y_hit_train, y_hit_test, y_viral_train, y_viral_test = \
    train_test_split(X, y_trend, y_hit, y_viral, test_size=0.2, random_state=42)

scaler = StandardScaler()
# Scale X_train and X_test
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

"""#### Predicting whether a song is trending or not"""

clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_scaled, y_trend_train)
pred_trend_test = clf.predict(X_test_scaled)
print('Trend Accuracy (Test):', accuracy_score(y_trend_test, pred_trend_test))

pred_trend_train = clf.predict(X_train_scaled)
print('Trend Accuracy (Train):', accuracy_score(y_trend_train, pred_trend_train))

"""#### Predicting whether a song is hit or not using RF classifier"""

rf = RandomForestClassifier(n_estimators=100, max_depth=3, min_samples_split=5, class_weight='balanced', random_state=42)
rf.fit(X_train, y_hit_train)
pred_hit_test = rf.predict(X_test)
print('Hit Accuracy (Test):', accuracy_score(y_hit_test, pred_hit_test))

pred_hit_train = rf.predict(X_train)
print('Hit Accuracy (Train):', accuracy_score(y_hit_train, pred_hit_train))

"""#### Predicting Viral Score"""

from sklearn.metrics import mean_squared_error, r2_score

reg = RandomForestRegressor(n_estimators=100, random_state=42)

reg.fit(X_train, y_viral_train)
pred_viral = reg.predict(X_test)

print('Viral MAE:', mean_absolute_error(y_viral_test, pred_viral))
print('Viral RMSE:', np.sqrt(mean_squared_error(y_viral_test, pred_viral)))
print('Viral R^2 Score:', r2_score(y_viral_test, pred_viral))

importance=pd.Series(rf.feature_importances_,index=features)
importance.sort_values().plot(kind='barh')
plt.title('Feature Importance')
plt.show()

sns.heatmap(df[features].corr(),annot=True,cmap='coolwarm')
plt.title('Correlation')
plt.show()

"""#### Clustering songs based on similarity of features"""

inertia=[]
for k in range(1,8):
    km=KMeans(n_clusters=k,random_state=42)
    km.fit(X)
    inertia.append(km.inertia_)
plt.plot(range(1,8),inertia)
plt.title('Elbow Method')
plt.show()

kmeans=KMeans(n_clusters=3,random_state=42)
df['Cluster']=kmeans.fit_predict(X)
df.groupby('Cluster')[features].mean()

"""#### Detecting Anomaly using Isolation Forest"""

iso=IsolationForest(contamination=0.05,random_state=42)
df['Anomaly']=iso.fit_predict(X)
df[df['Anomaly']==-1].head()

# For recommendation, apply prediction to the full dataset X
# RandomForest (rf) uses unscaled X
# LogisticRegression (clf) requires scaled data, so apply scaler.transform(X)
df['Recommend']=((rf.predict(X)==1)&(clf.predict(scaler.transform(X))==1)).astype(int)
df[df['Recommend']==1][['track_name','artist_name']].head()

# The 'genre' column was removed after one-hot encoding.
# To visualize genre distribution, we sum the one-hot encoded genre columns.
genre_counts = df.filter(like='genre_').sum().sort_values(ascending=False)
plt.figure(figsize=(12, 6))
sns.barplot(x=genre_counts.index, y=genre_counts.values)
plt.xticks(rotation=90)
plt.title('Genre Distribution')
plt.ylabel('Count')
plt.xlabel('Genre')
plt.tight_layout()
plt.show()

sns.scatterplot(x='streams',y='viral_score',data=df)
plt.title('Streams vs Viral Score')
plt.show()

# Use unscaled X for cross-validation with RandomForest
scores = cross_val_score(rf, X, y_hit, cv=5)
print('Cross-val Accuracy:', scores.mean())

# To predict with new data, preprocess in the same way as training data.


new_input_original_format = pd.DataFrame({
    'streams': [5000000],
    'stream_change': [200000],
    'stream_ratio': [0.2],
    'growth_rate': [0.04],
    'genre': ['K-Pop'], # Example genre
    'country': ['KR']   # Example country
})

new_data_processed = pd.DataFrame(0, index=[0], columns=X.columns)

#    Populate numerical features from new_input_original_format
for num_feat in numerical_features:
    new_data_processed[num_feat] = new_input_original_format[num_feat]

#    Apply get_dummies to the categorical columns of new_input_original_format
new_input_dummies = pd.get_dummies(new_input_original_format, columns=['genre', 'country'], prefix=['genre', 'country'])

#    Transfer the one-hot encoded values to the new_data_processed template
for col in new_input_dummies.columns:
    if col in new_data_processed.columns:
        new_data_processed[col] = new_input_dummies[col]

new_scaled_for_clf = scaler.transform(new_data_processed)

print('Prediction for New Data:')
print('Trend (Logistic Regression):', clf.predict(new_scaled_for_clf)[0])
print('Hit (Random Forest Classifier):', rf.predict(new_data_processed)[0])
print('Viral (Random Forest Regressor):', reg.predict(new_data_processed)[0])