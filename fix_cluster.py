import pandas as pd
import joblib

print("Recalculating Cluster Names based on Volume...")

# Load the hourly data and the saved K-means model
df_hourly = pd.read_csv('hourly_patterns.csv')
profile_df = df_hourly.pivot(index='household_ID', columns='hour', values='load_kw').fillna(0)

kmeans = joblib.load('saved_models/kmeans.joblib')
scaler = joblib.load('saved_models/scaler.joblib')

scaled_prof = scaler.transform(profile_df)
profile_df['Cluster'] = kmeans.predict(scaled_prof)

cluster_names = {}
for cluster_id in range(4):
    cluster_mean = profile_df[profile_df['Cluster'] == cluster_id].drop(columns=['Cluster']).mean()
    
    # Calculate volume of energy used in different time blocks
    day_load = cluster_mean[6:18].sum()   # 6 AM to 6 PM
    peak_load = cluster_mean[18:23].sum() # 6 PM to 11 PM
    total_load = cluster_mean.sum()
    
    # Proportional logic instead of absolute peak
    if (day_load / total_load) > 0.45:
        cluster_names[cluster_id] = "Daytime High Consumer"
    elif (peak_load / total_load) > 0.35:
        cluster_names[cluster_id] = "Evening Peak Heavy User"
    else:
        cluster_names[cluster_id] = "Balanced / Steady Consumer"

print(f"New Smart Cluster Mapping: {cluster_names}")

# Save the fixed dictionary back to disk
joblib.dump(cluster_names, 'saved_models/cluster_names.joblib')
print("✅ Successfully updated cluster_names.joblib!")