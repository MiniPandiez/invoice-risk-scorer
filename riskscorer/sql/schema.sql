DROP TABLE IF EXISTS invoices;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    industry    TEXT NOT NULL
);

CREATE TABLE invoices (
    invoice_id  INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (customer_id),
    amount      REAL    NOT NULL CHECK (amount > 0),
    terms_days  INTEGER NOT NULL CHECK (terms_days > 0),
    issue_date  TEXT    NOT NULL,
    due_date    TEXT    NOT NULL,
    paid_date   TEXT    NOT NULL
);

-- Supports the point-in-time history join used to build features.
CREATE INDEX idx_invoices_customer_paid ON invoices (customer_id, paid_date);
