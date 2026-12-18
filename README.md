# CSCE 478: Uber and Lyft price prediction

Predicts a ride price from trip distance, cab type, product name, pickup and dropoff, surge, and time. Compares linear regression with k-nearest neighbors.

Felipe, Kylee, and Riya.

The write-up of the findings is [CSCE_478___Felipe__Kylee__and_Riya.pdf](https://github.com/user-attachments/files/34984698/CSCE_478___Felipe__Kylee__and_Riya.pdf).

## Setup

```bash
pip install pandas numpy scikit-learn matplotlib
```

`cab_rides.csv` is already in this folder.

## Run

Clean first. This drops rows with no price, drops `product_id` and `id`, and turns the timestamp into year, month, day of week, and hour.

```bash
python Uber_and_Lyft_Cleaning.py
```

That writes `cleaned_cab_rides.csv`. Then train and score both models:

```bash
python Uber_and_Lyft_Training_Testing.py
```

The script encodes cab type, source, destination, and product name, then uses an 80/20 split (`random_state=42`). Linear regression is fit on the raw features. KNN (`k=5`) is fit on features scaled with `StandardScaler` learned from the training set only. It prints MAE, MSE, RMSE, and R² for both models, plus the mean and variance of the absolute error, and opens two bar charts.

## Stack

Python, pandas, NumPy, scikit-learn, and Matplotlib.
