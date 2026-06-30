-- ==============================================================================
-- TELECOM CUSTOMER CHURN ANALYSIS MODULE (30 QUERIES)
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- PART 1: CHURN ANALYSIS & AGGREGATIONS
-- ------------------------------------------------------------------------------

-- 1. Overall Churn Rate
SELECT 
    COUNT(*) AS total_customers,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned_customers,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate_pct
FROM telco_churn;

-- 2. Churn Count and Rate by Gender
SELECT 
    gender,
    COUNT(*) as customer_count,
    SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) as churn_count,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY gender;

-- 3. Senior Citizen Churn Impact
SELECT 
    CASE WHEN senior_citizen = 1 THEN 'Senior' ELSE 'Non-Senior' END AS demographic,
    COUNT(*) as total,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY senior_citizen;

-- 4. Churn Rate by Contract Type
SELECT 
    contract,
    COUNT(*) as total_customers,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY contract
ORDER BY churn_rate DESC;

-- 5. Churn Rate by Internet Service Provider Type
SELECT 
    internet_service,
    COUNT(*) as total_customers,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY internet_service;

-- ------------------------------------------------------------------------------
-- PART 2: REVENUE ANALYSIS
-- ------------------------------------------------------------------------------

-- 6. Total Revenue Lost to Churn
SELECT 
    ROUND(SUM(total_charges), 2) AS total_historical_revenue_lost,
    ROUND(SUM(monthly_charges), 2) AS monthly_recurring_revenue_lost
FROM telco_churn
WHERE churn = 'Yes';

-- 7. Average Monthly Charges: Churned vs Retained
SELECT 
    churn,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_charge,
    ROUND(AVG(total_charges), 2) AS avg_total_charge
FROM telco_churn
GROUP BY churn;

-- 8. Total Revenue Breakdown by Payment Method
SELECT 
    payment_method,
    COUNT(*) as users,
    ROUND(SUM(total_charges), 2) AS total_revenue,
    ROUND(SUM(total_charges) / (SELECT SUM(total_charges) FROM telco_churn), 4) * 100 AS pct_of_total_revenue
FROM telco_churn
GROUP BY payment_method
ORDER BY total_revenue DESC;

-- 9. Revenue Distribution by Contract Type
SELECT 
    contract,
    ROUND(SUM(total_charges), 2) AS total_revenue,
    ROUND(AVG(tenure), 1) AS avg_tenure_months
FROM telco_churn
GROUP BY contract;

-- 10. Monthly Revenue Loss from Early Tenure Churners (<= 6 months)
SELECT 
    COUNT(*) AS early_churners,
    ROUND(SUM(monthly_charges), 2) AS mrr_lost_early_churn
FROM telco_churn
WHERE churn = 'Yes' AND tenure <= 6;

-- ------------------------------------------------------------------------------
-- PART 3: CUSTOMER SEGMENTATION (CASE & SUBQUERIES)
-- ------------------------------------------------------------------------------

-- 11. Customer Segmentation by Tenure Tiers
SELECT 
    CASE 
        WHEN tenure <= 12 THEN '1. New (0-1 yr)'
        WHEN tenure <= 36 THEN '2. Standard (1-3 yrs)'
        WHEN tenure <= 60 THEN '3. Loyal (3-5 yrs)'
        ELSE '4. Veteran (5+ yrs)'
    END AS tenure_tier,
    COUNT(*) as customer_count,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY tenure_tier
ORDER BY tenure_tier;

-- 12. Segment by Monthly Charge Tiers
SELECT 
    CASE 
        WHEN monthly_charges < 30 THEN 'Low (<$30)'
        WHEN monthly_charges BETWEEN 30 AND 70 THEN 'Medium ($30-$70)'
        ELSE 'High (>$70)'
    END AS charge_tier,
    COUNT(*) as count,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY charge_tier;

-- 13. Customers Paying Above Average Monthly Charges (Subquery)
SELECT 
    COUNT(*) AS high_paying_customers,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS high_payer_churn_rate
FROM telco_churn
WHERE monthly_charges > (SELECT AVG(monthly_charges) FROM telco_churn);

-- 14. Churn Risk Profiling Matrix
SELECT 
    contract,
    payment_method,
    COUNT(*) as user_count,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate,
    CASE 
        WHEN ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) > 40 THEN 'High Risk'
        WHEN ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) BETWEEN 20 AND 40 THEN 'Medium Risk'
        ELSE 'Low Risk'
    END AS risk_level
FROM telco_churn
GROUP BY contract, payment_method
ORDER BY churn_rate DESC;

-- 15. Family Dynamics Impact on Churn
SELECT 
    partner,
    dependents,
    COUNT(*) AS total,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
GROUP BY partner, dependents;

-- ------------------------------------------------------------------------------
-- PART 4: SERVICES & UPSell OPPORTUNITIES
-- ------------------------------------------------------------------------------

-- 16. Security & Backup Add-on Analysis
SELECT 
    online_security,
    online_backup,
    COUNT(*) AS count,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
WHERE internet_service != 'No'
GROUP BY online_security, online_backup;

-- 17. Tech Support Impact
SELECT 
    tech_support,
    COUNT(*) as users,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
WHERE internet_service != 'No'
GROUP BY tech_support;

-- 18. Multiple Lines vs Single Line Revenue
SELECT 
    multiple_lines,
    ROUND(AVG(monthly_charges), 2) AS avg_monthly_revenue,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS churn_rate
FROM telco_churn
WHERE phone_service = 'Yes'
GROUP BY multiple_lines;

-- 19. Streaming Services Correlation with Total Charges
SELECT 
    streaming_tv,
    streaming_movies,
    ROUND(AVG(total_charges), 2) AS avg_ltv
FROM telco_churn
WHERE internet_service != 'No'
GROUP BY streaming_tv, streaming_movies;

-- 20. Phone-Only vs Internet-Only Customers
SELECT 
    CASE 
        WHEN phone_service = 'Yes' AND internet_service = 'No' THEN 'Phone Only'
        WHEN phone_service = 'No' AND internet_service != 'No' THEN 'Internet Only'
        ELSE 'Bundled (Both)'
    END AS service_type,
    COUNT(*) as customer_count,
    ROUND(AVG(monthly_charges), 2) as avg_monthly_bill
FROM telco_churn
GROUP BY service_type;

-- ------------------------------------------------------------------------------
-- PART 5: ADVANCED ANALYTICS (CTEs, WINDOW FUNCTIONS, RANKING)
-- ------------------------------------------------------------------------------

-- 21. Rank Payment Methods by Total Revenue (Window Function)
SELECT 
    payment_method,
    ROUND(SUM(total_charges), 2) as total_revenue,
    RANK() OVER(ORDER BY SUM(total_charges) DESC) as revenue_rank
FROM telco_churn
GROUP BY payment_method;

-- 22. Top 3 Highest Paying Customers per Contract Type
WITH RankedCustomers AS (
    SELECT 
        customer_id,
        contract,
        total_charges,
        DENSE_RANK() OVER(PARTITION BY contract ORDER BY total_charges DESC) as rank
    FROM telco_churn
)
SELECT * FROM RankedCustomers WHERE rank <= 3;

-- 23. Cumulative Revenue by Tenure Months (CTE & Window)
WITH TenureRevenue AS (
    SELECT 
        tenure,
        SUM(total_charges) as revenue_at_tenure
    FROM telco_churn
    GROUP BY tenure
)
SELECT 
    tenure,
    ROUND(revenue_at_tenure, 2) AS revenue_at_tenure,
    ROUND(SUM(revenue_at_tenure) OVER(ORDER BY tenure ASC), 2) as cumulative_revenue
FROM TenureRevenue
LIMIT 20;

-- 24. Difference in Monthly Charges from Contract Average (Window Function)
SELECT 
    customer_id,
    contract,
    monthly_charges,
    ROUND(AVG(monthly_charges) OVER(PARTITION BY contract), 2) as avg_contract_charge,
    ROUND(monthly_charges - AVG(monthly_charges) OVER(PARTITION BY contract), 2) as variance_from_avg
FROM telco_churn
LIMIT 10;

-- 25. Customer Quartiles by Total Charges using NTILE
WITH QuartileData AS (
    SELECT 
        customer_id,
        total_charges,
        churn,
        NTILE(4) OVER(ORDER BY total_charges ASC) as revenue_quartile
    FROM telco_churn
)
SELECT 
    revenue_quartile,
    COUNT(*) as total_customers,
    ROUND(CAST(SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) as churn_rate
FROM QuartileData
GROUP BY revenue_quartile;

-- ------------------------------------------------------------------------------
-- PART 6: RETENTION & COHORT ANALYSIS
-- ------------------------------------------------------------------------------

-- 26. Retention Rate by Contract Type (Inverse of Churn)
SELECT 
    contract,
    ROUND(CAST(SUM(CASE WHEN churn = 'No' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS retention_rate_pct
FROM telco_churn
GROUP BY contract;

-- 27. Average Tenure of Churned vs Retained Cohorts
SELECT 
    churn,
    ROUND(AVG(tenure), 2) as avg_tenure_months,
    MAX(tenure) as max_tenure_months,
    MIN(tenure) as min_tenure_months
FROM telco_churn
GROUP BY churn;

-- 28. Anomalous Churners: Long-Term Contract Churners
SELECT 
    customer_id,
    contract,
    tenure,
    monthly_charges
FROM telco_churn
WHERE churn = 'Yes' AND contract IN ('One year', 'Two year')
ORDER BY tenure DESC
LIMIT 10;

-- 29. Cohort Analysis: Paperless Billing adoption over time
SELECT 
    CASE 
        WHEN tenure <= 12 THEN 'Year 1'
        WHEN tenure <= 24 THEN 'Year 2'
        WHEN tenure <= 36 THEN 'Year 3'
        ELSE 'Year 4+'
    END AS tenure_cohort,
    ROUND(CAST(SUM(CASE WHEN paperless_billing = 'Yes' THEN 1 ELSE 0 END) AS REAL) / COUNT(*) * 100, 2) AS paperless_adoption_rate
FROM telco_churn
GROUP BY tenure_cohort
ORDER BY tenure_cohort;

-- 30. Comprehensive Customer Dashboard View (CTE, Window, Subquery)
WITH CustomerBase AS (
    SELECT 
        customer_id,
        tenure,
        monthly_charges,
        contract,
        churn,
        PERCENT_RANK() OVER(ORDER BY total_charges) as revenue_percentile
    FROM telco_churn
)
SELECT 
    customer_id,
    contract,
    monthly_charges,
    CASE 
        WHEN revenue_percentile >= 0.90 THEN 'Top 10% VIP'
        WHEN revenue_percentile >= 0.75 THEN 'Top 25%'
        ELSE 'Standard'
    END as customer_value_segment,
    CASE 
        WHEN contract = 'Month-to-month' AND monthly_charges > (SELECT AVG(monthly_charges) FROM telco_churn) THEN 'Flight Risk'
        ELSE 'Stable'
    END as risk_flag,
    churn
FROM CustomerBase
LIMIT 15;