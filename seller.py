import pandas as pd
from olist.order import Order
from olist.data import Olist


class Seller:
    def __init__(self):
        self.data = Olist().get_data()
        self.orders = Order().get_training_data()

    def get_review_costs(self):
        """
        Order-level review cost based on review_score
        """
        review_cost_map = {
            1: 100,
            2: 50,
            3: 40,
            4: 0,
            5: 0
        }

        reviews = self.orders[['order_id', 'review_score']].copy()
        reviews['review_cost'] = reviews['review_score'].map(review_cost_map)

        return reviews[['order_id', 'review_cost']]

    def get_revenues(self):
        """
        Order-level revenues (10% sales fee)
        """
        revenues = self.orders[['order_id', 'price']].copy()
        revenues['revenue'] = revenues['price'] * 0.10
        return revenues[['order_id', 'revenue']]

    def get_training_data(self):
        """
        Seller-level aggregation of revenues and costs
        """
        order_items = self.data['order_items'][['order_id', 'seller_id']]

        revenues = self.get_revenues()
        review_costs = self.get_review_costs()

        order_level = (
            order_items
            .merge(revenues, on='order_id')
            .merge(review_costs, on='order_id')
        )

        seller_level = (
            order_level
            .groupby('seller_id', as_index=False)
            .agg({
                'revenue': 'sum',
                'review_cost': 'sum'
            })
        )

        seller_level['profits'] = (
            seller_level['revenue'] - seller_level['review_cost']
        )

        seller_level.rename(columns={
            'revenue': 'revenues',
            'review_cost': 'cost_of_reviews'
        }, inplace=True)

        return seller_level
