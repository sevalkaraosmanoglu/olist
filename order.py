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
        self.order_items = data['order_items']
        self.sellers = data['sellers']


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

    def get_number_items(self):
        """
        Her sipariş için toplam ürün sayısını döndürür.
        """
        df = self.data["order_items"]

        # order_id başına toplam ürün sayısı
        number_items = (
            df.groupby("order_id")["product_id"]
              .count()
              .reset_index()
              .rename(columns={"product_id": "number_of_items"})
        )

        return number_items

    def get_number_sellers(self):
        """
        Her sipariş için toplam satıcı sayısını döndürür.
        """
        df = self.data["order_items"]

        # order_id başına toplam satıcı sayısı
        number_sellers = (
            df.groupby("order_id")["seller_id"]
              .nunique()
              .reset_index()
              .rename(columns={"seller_id": "number_of_sellers"})
        )

        return number_sellers


    def get_price_and_freight(self):
        """
        Her sipariş için toplam ürün fiyatı ve toplam kargo ücretini döndürür.
        """
        df = self.data["order_items"]

        price_freight = (
            df.groupby("order_id")[["price", "freight_value"]]
              .sum()
              .reset_index()
        )

        return price_freight


    def get_training_data(self):
        """
        Tüm sipariş özelliklerini tek bir DataFrame'de toplar.
        """

        # 1. Temel tablolar
        wait_time = self.get_wait_time()
        reviews = self.get_review_score()
        number_items = self.get_number_items()
        number_sellers = self.get_number_sellers()
        price_freight = self.get_price_and_freight()

        # 2. Merge işlemleri (hepsi order_id üzerinden)
        df = wait_time.merge(reviews, on="order_id", how="left")
        df = df.merge(number_items, on="order_id", how="left")
        df = df.merge(number_sellers, on="order_id", how="left")
        df = df.merge(price_freight, on="order_id", how="left")

        # 3. NaN içeren satırları kaldır
        df = df.dropna()

        return df
