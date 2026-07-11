-- ============================================================
-- KKBox Churn Prediction - SQL Analysis Queries
-- ============================================================
-- Note: These queries are designed for PostgreSQL
-- For large datasets like KKBox, consider using BigQuery/Spark
-- ============================================================

-- ============================================================
-- SCHEMA CREATION
-- ============================================================

-- Create members table
CREATE TABLE members (
    msno VARCHAR(50) PRIMARY KEY,
    city INTEGER,
    bd INTEGER,  -- age
    gender VARCHAR(20),
    registered_via INTEGER,
    registration_init_time DATE
);

-- Create transactions table
CREATE TABLE transactions (
    id SERIAL PRIMARY KEY,
    msno VARCHAR(50) REFERENCES members(msno),
    payment_method_id INTEGER,
    payment_plan_days INTEGER,
    plan_list_price INTEGER,
    actual_amount_paid INTEGER,
    is_auto_renew INTEGER,
    is_cancel INTEGER,
    transaction_date DATE,
    membership_expire_date DATE
);

-- Create user_logs table
CREATE TABLE user_logs (
    id SERIAL PRIMARY KEY,
    msno VARCHAR(50) REFERENCES members(msno),
    date DATE,
    num_25 INTEGER,
    num_50 INTEGER,
    num_75 INTEGER,
    num_985 INTEGER,
    num_100 INTEGER,
    num_unq INTEGER,
    total_secs FLOAT
);

-- Create train table (labels)
CREATE TABLE train (
    msno VARCHAR(50) PRIMARY KEY REFERENCES members(msno),
    is_churn INTEGER
);

-- ============================================================
-- BASIC CHURN ANALYSIS
-- ============================================================

-- Query 1: Overall Churn Rate
-- Calculates the percentage of customers who churned
SELECT 
    COUNT(*) AS total_customers,
    SUM(is_churn) AS churned_customers,
    COUNT(*) - SUM(is_churn) AS retained_customers,
    ROUND(SUM(is_churn) * 100.0 / COUNT(*), 2) AS churn_rate_pct,
    ROUND((COUNT(*) - SUM(is_churn)) * 100.0 / COUNT(*), 2) AS retention_rate_pct
FROM train;

-- Query 2: Churn by City
-- Shows churn rate distribution across cities
SELECT 
    m.city,
    COUNT(*) AS total_customers,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM members m
JOIN train t ON m.msno = t.msno
GROUP BY m.city
ORDER BY churn_rate DESC;

-- Query 3: Churn by Gender
-- Analyzes churn patterns by gender
SELECT 
    COALESCE(m.gender, 'Unknown') AS gender,
    COUNT(*) AS total_customers,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM members m
JOIN train t ON m.msno = t.msno
GROUP BY COALESCE(m.gender, 'Unknown')
ORDER BY churn_rate DESC;

-- Query 4: Churn by Age Group
-- Segments customers by age and analyzes churn
SELECT 
    CASE 
        WHEN m.bd < 0 OR m.bd > 100 THEN 'Invalid'
        WHEN m.bd < 18 THEN '0-17'
        WHEN m.bd < 25 THEN '18-24'
        WHEN m.bd < 35 THEN '25-34'
        WHEN m.bd < 45 THEN '35-44'
        WHEN m.bd < 55 THEN '45-54'
        ELSE '55+'
    END AS age_group,
    COUNT(*) AS total,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM members m
JOIN train t ON m.msno = t.msno
GROUP BY age_group
ORDER BY age_group;

-- Query 5: Churn by Registration Method
-- Identifies which registration channels have highest churn
SELECT 
    m.registered_via,
    COUNT(*) AS total_customers,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM members m
JOIN train t ON m.msno = t.msno
GROUP BY m.registered_via
ORDER BY total_customers DESC;

-- ============================================================
-- TRANSACTION ANALYSIS
-- ============================================================

-- Query 6: Transaction Statistics by Churn Status
-- Compares transaction patterns between churned and retained
SELECT 
    t.is_churn,
    COUNT(DISTINCT tr.msno) AS unique_customers,
    COUNT(*) AS total_transactions,
    AVG(tr.actual_amount_paid) AS avg_transaction_amount,
    SUM(tr.actual_amount_paid) AS total_revenue,
    AVG(tr.plan_list_price) AS avg_plan_price,
    SUM(tr.is_cancel) AS total_cancellations,
    ROUND(SUM(tr.is_cancel) * 100.0 / COUNT(*), 2) AS cancel_rate
FROM transactions tr
JOIN train t ON tr.msno = t.msno
GROUP BY t.is_churn;

-- Query 7: Revenue Analysis by Churn
-- Total and average revenue for churned vs retained customers
SELECT 
    t.is_churn,
    COUNT(DISTINCT tr.msno) AS customers,
    SUM(tr.actual_amount_paid) AS total_revenue,
    AVG(tr.actual_amount_paid) AS avg_revenue_per_customer,
    SUM(tr.actual_amount_paid) / COUNT(DISTINCT tr.msno) AS avg_revenue_per_user
FROM transactions tr
JOIN train t ON tr.msno = t.msno
GROUP BY t.is_churn;

-- Query 8: Auto-Renew Impact on Churn
-- Shows how auto-renewal affects churn rates
SELECT 
    CASE WHEN tr.is_auto_renew = 1 THEN 'Auto-Renew ON' ELSE 'Auto-Renew OFF' END AS auto_renew_status,
    COUNT(DISTINCT tr.msno) AS customers,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(DISTINCT tr.msno), 2) AS churn_rate
FROM transactions tr
JOIN train t ON tr.msno = t.msno
GROUP BY tr.is_auto_renew
ORDER BY churn_rate;

-- Query 9: Payment Method Analysis
-- Identifies payment methods with highest churn
SELECT 
    tr.payment_method_id,
    COUNT(DISTINCT tr.msno) AS customers,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(DISTINCT tr.msno), 2) AS churn_rate,
    AVG(tr.actual_amount_paid) AS avg_transaction
FROM transactions tr
JOIN train t ON tr.msno = t.msno
GROUP BY tr.payment_method_id
HAVING COUNT(DISTINCT tr.msno) > 100
ORDER BY churn_rate DESC;

-- Query 10: Tenure Analysis
-- Churn rate by customer tenure (days since registration)
SELECT 
    CASE 
        WHEN EXTRACT(DAY FROM (CURRENT_DATE - m.registration_init_time)) <= 30 THEN '0-30 days'
        WHEN EXTRACT(DAY FROM (CURRENT_DATE - m.registration_init_time)) <= 90 THEN '31-90 days'
        WHEN EXTRACT(DAY FROM (CURRENT_DATE - m.registration_init_time)) <= 180 THEN '91-180 days'
        WHEN EXTRACT(DAY FROM (CURRENT_DATE - m.registration_init_time)) <= 365 THEN '181-365 days'
        WHEN EXTRACT(DAY FROM (CURRENT_DATE - m.registration_init_time)) <= 730 THEN '1-2 years'
        ELSE '2+ years'
    END AS tenure_group,
    COUNT(*) AS total,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM members m
JOIN train t ON m.msno = t.msno
GROUP BY tenure_group
ORDER BY tenure_group;

-- ============================================================
-- USER ACTIVITY ANALYSIS
-- ============================================================

-- Query 11: Listening Behavior by Churn Status
-- Compares listening patterns between churned and retained
SELECT 
    t.is_churn,
    COUNT(DISTINCT ul.msno) AS active_users,
    AVG(ul.num_unq) AS avg_unique_songs,
    AVG(ul.num_100) AS avg_songs_completed,
    AVG(ul.total_secs / 60) AS avg_minutes_listened,
    AVG(ul.num_25 + ul.num_50 + ul.num_75 + ul.num_985 + ul.num_100) AS avg_total_songs
FROM user_logs ul
JOIN train t ON ul.msno = t.msno
GROUP BY t.is_churn;

-- Query 12: Activity Frequency Analysis
-- How often churned vs retained customers use the service
SELECT 
    t.is_churn,
    COUNT(DISTINCT ul.msno) AS users,
    COUNT(*) AS total_log_entries,
    COUNT(*) / COUNT(DISTINCT ul.msno) AS logs_per_user,
    AVG(ul.total_secs / 60) AS avg_daily_minutes
FROM user_logs ul
JOIN train t ON ul.msno = t.msno
GROUP BY t.is_churn;

-- ============================================================
-- HIGH-RISK CUSTOMER IDENTIFICATION
-- ============================================================

-- Query 13: High-Risk Customers (High Value but Churned)
-- Identifies valuable customers who churned
SELECT 
    t.msno,
    m.city,
    m.bd,
    m.gender,
    SUM(tr.actual_amount_paid) AS total_revenue,
    SUM(tr.is_cancel) AS num_cancellations,
    t.is_churn,
    COUNT(DISTINCT tr.transaction_date) AS num_transactions
FROM train t
JOIN members m ON t.msno = m.msno
JOIN transactions tr ON t.msno = tr.msno
WHERE t.is_churn = 1
GROUP BY t.msno, m.city, m.bd, m.gender, t.is_churn
HAVING SUM(tr.actual_amount_paid) > (
    SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY total_revenue)
    FROM (SELECT SUM(actual_amount_paid) AS total_revenue 
          FROM transactions GROUP BY msno) sub
)
ORDER BY total_revenue DESC
LIMIT 100;

-- Query 14: At-Risk High Revenue Customers
-- Customers with high revenue who haven't churned yet (priority retention)
WITH customer_revenue AS (
    SELECT 
        tr.msno,
        SUM(tr.actual_amount_paid) AS total_revenue,
        MAX(tr.is_auto_renew) AS has_auto_renew,
        SUM(tr.is_cancel) AS num_cancellations
    FROM transactions tr
    GROUP BY tr.msno
)
SELECT 
    cr.msno,
    m.city,
    m.bd,
    cr.total_revenue,
    cr.has_auto_renew,
    cr.num_cancellations,
    t.is_churn
FROM customer_revenue cr
JOIN train t ON cr.msno = t.msno
JOIN members m ON cr.msno = m.msno
WHERE cr.total_revenue > (
    SELECT PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY total_revenue)
    FROM customer_revenue
)
AND t.is_churn = 0
AND cr.has_auto_renew = 0  -- Not auto-renewing
AND cr.num_cancellations > 0  -- Has cancelled before
ORDER BY cr.total_revenue DESC;

-- Query 15: Customers with Declining Activity
-- Identifies customers showing signs of disengagement
WITH activity_trend AS (
    SELECT 
        msno,
        COUNT(*) AS log_count,
        AVG(total_secs) AS avg_daily_secs,
        MIN(date) AS first_activity,
        MAX(date) AS last_activity
    FROM user_logs
    GROUP BY msno
)
SELECT 
    at.msno,
    m.city,
    m.bd,
    at.log_count,
    at.avg_daily_secs,
    at.last_activity,
    CURRENT_DATE - at.last_activity AS days_since_last_activity,
    t.is_churn
FROM activity_trend at
JOIN train t ON at.msno = t.msno
JOIN members m ON at.msno = m.msno
WHERE CURRENT_DATE - at.last_activity > 30  -- Inactive for 30+ days
ORDER BY at.avg_daily_secs DESC;

-- ============================================================
-- COHORT ANALYSIS
-- ============================================================

-- Query 16: Monthly Cohort Churn Rate
-- Churn rate by registration month cohort
SELECT 
    TO_CHAR(m.registration_init_time, 'YYYY-MM') AS cohort_month,
    COUNT(*) AS customers,
    SUM(t.is_churn) AS churned,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM members m
JOIN train t ON m.msno = t.msno
WHERE m.registration_init_time IS NOT NULL
GROUP BY TO_CHAR(m.registration_init_time, 'YYYY-MM')
ORDER BY cohort_month DESC
LIMIT 24;

-- ============================================================
-- RETENTION CAMPAIGN TARGETING
-- ============================================================

-- Query 17: Priority Retention List
-- Customers to target for retention campaigns
SELECT 
    t.msno,
    m.city,
    m.bd,
    m.gender,
    COALESCE(SUM(tr.actual_amount_paid), 0) AS lifetime_value,
    MAX(tr.is_auto_renew) AS auto_renew,
    COUNT(DISTINCT tr.transaction_date) AS transaction_count,
    t.is_churn AS churn_probability_high
FROM train t
JOIN members m ON t.msno = m.msno
LEFT JOIN transactions tr ON t.msno = tr.msno
WHERE t.is_churn = 0  -- Not yet churned
GROUP BY t.msno, m.city, m.bd, m.gender, t.is_churn
HAVING 
    COALESCE(SUM(tr.actual_amount_paid), 0) > 500  -- High value
    OR COUNT(DISTINCT tr.transaction_date) < 3  -- Few transactions
ORDER BY lifetime_value DESC
LIMIT 500;

-- ============================================================
-- BUSINESS METRICS
-- ============================================================

-- Query 18: Monthly Revenue Trend
SELECT 
    TO_CHAR(tr.transaction_date, 'YYYY-MM') AS month,
    COUNT(DISTINCT tr.msno) AS paying_customers,
    SUM(tr.actual_amount_paid) AS monthly_revenue,
    AVG(tr.actual_amount_paid) AS avg_transaction_value
FROM transactions tr
GROUP BY TO_CHAR(tr.transaction_date, 'YYYY-MM')
ORDER BY month DESC
LIMIT 12;

-- Query 19: Customer Lifetime Value by City
SELECT 
    m.city,
    COUNT(DISTINCT t.msno) AS customers,
    COALESCE(SUM(tr.actual_amount_paid), 0) AS total_revenue,
    COALESCE(SUM(tr.actual_amount_paid), 0) / NULLIF(COUNT(DISTINCT t.msno), 0) AS clv,
    ROUND(SUM(t.is_churn) * 100.0 / COUNT(*), 2) AS churn_rate
FROM train t
JOIN members m ON t.msno = m.msno
LEFT JOIN transactions tr ON t.msno = tr.msno
GROUP BY m.city
ORDER BY clv DESC;

-- Query 20: Cancellation Impact Analysis
SELECT 
    CASE WHEN tr.is_cancel = 1 THEN 'Cancellation' ELSE 'Normal' END AS transaction_type,
    COUNT(*) AS transaction_count,
    SUM(tr.actual_amount_paid) AS revenue_impact,
    AVG(tr.actual_amount_paid) AS avg_amount
FROM transactions tr
GROUP BY CASE WHEN tr.is_cancel = 1 THEN 'Cancellation' ELSE 'Normal' END;

-- ============================================================
-- INDEXES FOR PERFORMANCE
-- ============================================================

CREATE INDEX idx_members_city ON members(city);
CREATE INDEX idx_members_gender ON members(gender);
CREATE INDEX idx_members_registration ON members(registration_init_time);
CREATE INDEX idx_transactions_msno ON transactions(msno);
CREATE INDEX idx_transactions_date ON transactions(transaction_date);
CREATE INDEX idx_transactions_auto_renew ON transactions(is_auto_renew);
CREATE INDEX idx_transactions_cancel ON transactions(is_cancel);
CREATE INDEX idx_user_logs_msno ON user_logs(msno);
CREATE INDEX idx_user_logs_date ON user_logs(date);
CREATE INDEX idx_train_churn ON train(is_churn);

-- ============================================================
-- VIEWS FOR COMMON ANALYSIS
-- ============================================================

CREATE VIEW customer_summary AS
SELECT 
    t.msno,
    m.city,
    m.bd,
    m.gender,
    m.registration_init_time,
    t.is_churn,
    COALESCE(SUM(tr.actual_amount_paid), 0) AS lifetime_value,
    COUNT(DISTINCT tr.transaction_date) AS transaction_count,
    MAX(tr.is_auto_renew) AS auto_renew,
    SUM(tr.is_cancel) AS cancellation_count,
    COUNT(DISTINCT ul.date) AS active_days
FROM train t
JOIN members m ON t.msno = m.msno
LEFT JOIN transactions tr ON t.msno = tr.msno
LEFT JOIN user_logs ul ON t.msno = ul.msno
GROUP BY t.msno, m.city, m.bd, m.gender, m.registration_init_time, t.is_churn;

-- ============================================================
-- SAMPLE EXPORT QUERIES
-- ============================================================

-- Export high-risk customers for analysis
COPY (
    SELECT 
        t.msno,
        m.city,
        m.bd,
        m.gender,
        SUM(tr.actual_amount_paid) AS lifetime_value,
        SUM(tr.is_cancel) AS cancellations,
        t.is_churn
    FROM train t
    JOIN members m ON t.msno = m.msno
    JOIN transactions tr ON t.msno = tr.msno
    GROUP BY t.msno, m.city, m.bd, m.gender, t.is_churn
    ORDER BY lifetime_value DESC
    LIMIT 10000
) TO '/tmp/high_value_customers.csv' WITH CSV HEADER;
