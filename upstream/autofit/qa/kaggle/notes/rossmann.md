# Rossmann Store Sales

- **Task:** each row is one store on one day; `Sales` is that day's turnover. The metric is RMSPE (root mean squared percentage error, lower is better), and days with zero sales are not scored. The submission holds `Id` and `Sales`.
- **Tables:** `store.csv` has one row per `Store`: store type, assortment, the distance to the nearest competitor and when it opened, and the `Promo2` schedule.
- **Time:** training runs from January 2013 to July 2015, and the test is the six weeks after it (August 1 to September 17, 2015), for 856 of the 1,115 stores. Validate on the last weeks of training.
- **Data quirk:** `Customers` is in training only. Closed days (`Open` 0) have zero sales; common practice is to train on days with sales and on the log of `Sales`. 180 stores have no rows for the second half of 2014.
