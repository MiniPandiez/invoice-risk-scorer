-- Point-in-time features for each row of a `targets` CTE (defined by the caller).
--
-- Only invoices that were already PAID before the target's issue date count as
-- history, so a feature can never see an outcome that was unknown at scoring time.
SELECT
    t.invoice_id,
    t.amount,
    t.terms_days,
    c.industry,
    CAST(strftime('%m', t.issue_date) AS INTEGER)              AS issue_month,
    COUNT(h.invoice_id)                                        AS prior_invoices,
    -- Smoothed so that a new customer is not treated as a perfect payer.
    (COALESCE(SUM(h.paid_date > h.due_date), 0) + 1.0)
        / (COUNT(h.invoice_id) + 3.0)                          AS prior_late_rate,
    COALESCE(AVG(MAX(julianday(h.paid_date) - julianday(h.due_date), 0)), 0)
                                                               AS prior_avg_days_late,
    COALESCE(t.amount / AVG(h.amount), 1.0)                    AS amount_vs_usual
FROM targets AS t
JOIN customers AS c
    ON c.customer_id = t.customer_id
LEFT JOIN invoices AS h
    ON  h.customer_id = t.customer_id
    AND h.paid_date < t.issue_date
GROUP BY t.invoice_id, t.amount, t.terms_days, c.industry, t.issue_date
ORDER BY t.issue_date, t.invoice_id
