import pandas as pd
import numpy as np


class Order:
    def __init__(self, data):
        """
        data: Olist().get_data() çıktısı (dict of DataFrames)
        """
        self.data = data
        self.orders = data["orders"]
        self.reviews = data["order_reviews"]


    def get_wait_time(self):
        """
        Returns a DataFrame with:
        order_id, wait_time, expected_wait_time,
        delay_vs_expected, order_status
        """

        orders = self.orders.copy()

        # sadece delivered siparişler
        orders = orders[orders["order_status"] == "delivered"]

        # tarih kolonlarını datetime'a çevir
        date_cols = [
            "order_purchase_timestamp",
            "order_delivered_customer_date",
            "order_estimated_delivery_date"
        ]

        for col in date_cols:
            orders[col] = pd.to_datetime(orders[col])

        # wait_time (gün cinsinden, ondalıklı)
        orders["wait_time"] = (
            orders["order_delivered_customer_date"]
            - orders["order_purchase_timestamp"]
        ) / np.timedelta64(1, "D")

        # expected_wait_time
        orders["expected_wait_time"] = (
            orders["order_estimated_delivery_date"]
            - orders["order_purchase_timestamp"]
        ) / np.timedelta64(1, "D")

        # delay_vs_expected (erken geldiyse 0)
        orders["delay_vs_expected"] = (
            orders["wait_time"] - orders["expected_wait_time"]
        ).clip(lower=0)

        return orders[[
            "order_id",
            "wait_time",
            "expected_wait_time",
            "delay_vs_expected",
            "order_status"
        ]]

    def get_review_score(self):
        reviews = self.reviews[["order_id", "review_score"]].copy()

        reviews["dim_is_five_star"] = (reviews["review_score"] == 5).astype(int)
        reviews["dim_is_one_star"]  = (reviews["review_score"] == 1).astype(int)

        return reviews
