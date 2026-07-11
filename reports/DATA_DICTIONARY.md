# Data Dictionary - KKBox Churn Prediction Challenge

## 📁 Dataset Files

### 1. members_v3.csv - Member Information

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `msno` | string | User ID (primary key) | "4lxDYpCtDLd0k1u", "James***" |
| `city` | int | City code (1-22) | 1, 5, 13, 22 |
| `bd` | int | Age (BIRTH DATE) ⚠️ Has outliers | 0, 18, 25, 45, 100+ |
| `gender` | string | Gender | "male", "female", NaN |
| `registered_via` | int | Registration method | 1, 3, 4, 7, 9, 13, 16, 19, 22 |
| `registration_init_time` | int | Registration date (YYYYMMDD) | 20170131, 20151231 |

**Notes:**
- ~6.7 million unique members
- Age (bd) has outliers - values <0 or >87 need cleaning
- Gender has ~50% missing values

---

### 2. transactions.csv - Transaction History

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `msno` | string | User ID (foreign key) | "4lxDYpCtDLd0k1u" |
| `payment_method_id` | int | Payment method code | 1, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41 |
| `payment_plan_days` | int | Subscription length (days) | 1, 3, 7, 30, 31, 90, 365 |
| `plan_list_price` | int | Listed price (in local currency) | 0, 9, 29, 99, 149, 299 |
| `actual_amount_paid` | int | Actual amount paid | 0, 9, 29, 99, 149, 299 |
| `is_auto_renew` | int | Auto-renewal status | 0 (No), 1 (Yes) |
| `is_cancel` | int | Cancellation flag | 0 (No), 1 (Yes) |
| `transaction_date` | int | Transaction date (YYYYMMDD) | 20170131 |
| `membership_expire_date` | int | Membership expiry (YYYYMMDD) | 20170228 |

**Notes:**
- ~21.5 million transaction records
- Some users have multiple transactions
- is_cancel indicates if this specific transaction was a cancellation

---

### 3. user_logs.csv - Daily Activity Logs

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `msno` | string | User ID (foreign key) | "4lxDYpCtDLd0k1u" |
| `date` | int | Activity date (YYYYMMDD) | 20170131 |
| `num_25` | int | Songs played < 25% | 0, 5, 12, 100 |
| `num_50` | int | Songs played 25-50% | 0, 3, 8, 50 |
| `num_75` | int | Songs played 50-75% | 0, 2, 5, 30 |
| `num_985` | int | Songs played 75-98.5% | 0, 1, 3, 20 |
| `num_100` | int | Songs played 100% | 0, 10, 50, 200 |
| `num_unq` | int | Unique songs played | 0, 50, 200, 500 |
| `total_secs` | float | Total listening time (seconds) | 0.0, 1800.5, 7200.0 |

**Notes:**
- ~30 million log entries
- num_25 + num_50 + num_75 + num_985 + num_100 = total songs played
- total_secs / 60 = total minutes listened
- total_secs / (num_25+...+num_100) = avg seconds per song

---

### 4. train_v2.csv - Training Labels

| Column | Type | Description | Example Values |
|--------|------|-------------|----------------|
| `msno` | string | User ID (primary key) | "4lxDYpCtDLd0k1u" |
| `is_churn` | int | Target variable | 0 (Renewal), 1 (Churn) |

**Churn Definition:**
- `is_churn = 1`: Customer did NOT continue subscription within 30 days of expiration
- `is_churn = 0`: Customer renewed their subscription

**Class Distribution:**
- Not Churn: ~94%
- Churn: ~6%

---

## 🔧 Engineered Features

### Transaction Aggregations

| Feature | Description | Range |
|---------|-------------|-------|
| `num_transactions` | Total transactions per user | 1 - 100+ |
| `total_revenue` | Sum of actual_amount_paid | $0 - $10,000+ |
| `avg_actual_amount` | Mean transaction amount | $0 - $500 |
| `avg_plan_price` | Mean listed price | $0 - $500 |
| `num_cancels` | Total cancellation transactions | 0 - 10+ |
| `num_auto_renew` | Count of auto-renewed transactions | 0 - 50+ |
| `is_auto_renew_flag` | Ever auto-renewed (binary) | 0 or 1 |
| `is_cancel_flag` | Ever cancelled (binary) | 0 or 1 |
| `price_per_day` | Revenue / Payment days | $0 - $10 |
| `days_since_first_transaction` | Recency from first transaction | 0 - 2000+ |
| `days_since_last_transaction` | Recency from last transaction | 0 - 365 |
| `transaction_frequency` | Transactions per month | 0 - 10 |

### User Log Aggregations

| Feature | Description | Range |
|---------|-------------|-------|
| `num_logs` | Total activity days | 1 - 500+ |
| `mean_total_secs` | Avg daily listening time | 0 - 86400 |
| `max_total_secs` | Max daily listening time | 0 - 86400 |
| `total_unique_songs` | Total unique songs | 0 - 10,000+ |
| `total_num_100` | Total fully played songs | 0 - 50,000+ |
| `completion_rate` | Fully played / Total songs | 0 - 1 |
| `avg_min_per_song` | Avg minutes per song | 0 - 10 |
| `days_since_first_log` | Activity start | 0 - 2000+ |
| `days_since_last_log` | Activity recency | 0 - 365 |

### Temporal Features

| Feature | Description | Range |
|---------|-------------|-------|
| `tenure_days` | Days since registration | 0 - 3000+ |
| `tenure_months` | Months since registration | 0 - 100+ |
| `tenure_group` | Categorical tenure group | 0-30d, 31-90d, etc. |
| `registration_month` | Month of registration | 1-12 |
| `registration_dayofweek` | Day of week (1=Mon) | 1-7 |
| `is_new_customer` | Tenure < 30 days | 0 or 1 |
| `is_long_term_customer` | Tenure > 365 days | 0 or 1 |

### Binary Flags

| Feature | Description | Values |
|---------|-------------|--------|
| `is_city_1` | City 1 (most common) | 0 or 1 |
| `is_age_valid` | Age in valid range | 0 or 1 |
| `is_age_20_24` | Young adult | 0 or 1 |
| `is_auto_renew` | Auto-renew enabled | 0 or 1 |
| `has_cancelled` | Ever cancelled | 0 or 1 |
| `is_high_value` | Revenue > 90th percentile | 0 or 1 |

---

## 📊 Feature Correlations with Churn

### Strong Positive Correlations (Higher = More Likely to Churn)
1. `is_cancel_flag` - Previous cancellations
2. `num_cancels` - More cancellations = higher churn risk
3. `days_since_last_transaction` - Inactivity
4. `days_since_last_log` - No activity
5. `tenure_days` (at certain ranges) - 2-year customers

### Strong Negative Correlations (Higher = Less Likely to Churn)
1. `is_auto_renew_flag` - Auto-renew customers less likely to churn
2. `num_auto_renew` - More auto-renews = lower risk
3. `num_transactions` - More activity = lower risk
4. `total_revenue` - Higher spenders more engaged
5. `tenure_days` - Longer tenure = more loyal

### Weak/No Correlation
1. `city` - No strong pattern
2. `gender` - Minimal difference
3. `bd` (age) - Some pattern but weak

---

## 🔢 Data Quality Issues

| Issue | Affected Column | Solution |
|-------|-----------------|----------|
| Missing values (~50%) | gender | Fill with 'unknown' |
| Outliers (<0, >87) | bd (age) | Replace with -1 or cap to 0-87 |
| Duplicates | transactions, user_logs | Remove based on msno+date |
| Memory intensive | All files | Downcast dtypes, sample if needed |
| Large size | user_logs (30M+) | Process in chunks or sample |

---

## 📝 Example Data

### Sample Member Record
```csv
msno,city,bd,gender,registered_via,registration_init_time
4lxDYpCtDLd0k1u,1,25,male,9,20170131
```

### Sample Transaction Record
```csv
msno,payment_method_id,payment_plan_days,plan_list_price,actual_amount_paid,is_auto_renew,is_cancel,transaction_date,membership_expire_date
4lxDYpCtDLd0k1u,41,30,149,149,1,0,20170115,20170214
```

### Sample User Log Record
```csv
msno,date,num_25,num_50,num_75,num_985,num_100,num_unq,total_secs
4lxDYpCtDLd0k1u,20170131,2,3,5,10,20,35,1800.5
```

---

## 📌 References

- Original Dataset: [Kaggle KKBox Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge)
- Data Version: v3 (members), v2 (train)
- Competition Year: 2018 (WSDM Cup)
