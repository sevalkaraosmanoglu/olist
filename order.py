import pandas as pd
import numpy as np
from olist.utils import haversine_distance
from olist.data import Olist


class Order:
    '''
    DataFrames containing all orders as index,
    and various properties of these orders as columns
    '''
    def __init__(self):
        # Assign an attribute ".data" to all new instances of Order
        self.data = Olist().get_data()

    def get_wait_time(self, is_delivered=True):
        """
        Returns a DataFrame with:
        [order_id, wait_time, expected_wait_time, delay_vs_expected, order_status]
        and filters out non-delivered orders unless specified
        """
        orders = self.data['orders'].copy()

        if is_delivered:
            orders = orders.query("order_status=='delivered'").copy()

        orders['order_delivered_customer_date'] = pd.to_datetime(orders['order_delivered_customer_date'])
        orders['order_estimated_delivery_date'] = pd.to_datetime(orders['order_estimated_delivery_date'])
        orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'])

        orders['delay_vs_expected'] = (
            (orders['order_delivered_customer_date'] -
             orders['order_estimated_delivery_date']) / np.timedelta64(24, 'h')
        )

        orders['delay_vs_expected'] = orders['delay_vs_expected'].apply(lambda x: x if x > 0 else 0)

        orders['wait_time'] = (
            (orders['order_delivered_customer_date'] -
             orders['order_purchase_timestamp']) / np.timedelta64(24, 'h')
        )

        orders['expected_wait_time'] = (
            (orders['order_estimated_delivery_date'] -
             orders['order_purchase_timestamp']) / np.timedelta64(24, 'h')
        )

        return orders[
            ['order_id', 'wait_time', 'expected_wait_time', 'delay_vs_expected', 'order_status']
        ]

    def get_review_score(self):
        reviews = self.data['order_reviews'].copy()

        reviews['dim_is_five_star'] = reviews['review_score'].apply(lambda x: 1 if x == 5 else 0)
        reviews['dim_is_one_star'] = reviews['review_score'].apply(lambda x: 1 if x == 1 else 0)

        return reviews[
            ['order_id', 'dim_is_five_star', 'dim_is_one_star', 'review_score']
        ]

    def get_number_items(self):
        items = (
            self.data['order_items']
            .groupby('order_id', as_index=False)
            .agg({'order_item_id': 'count'})
        )
        items.columns = ['order_id', 'number_of_items']
        return items

    def get_number_sellers(self):
        sellers = (
            self.data['order_items']
            .groupby('order_id')['seller_id']
            .nunique()
            .reset_index()
        )
        sellers.columns = ['order_id', 'number_of_sellers']
        return sellers

    def get_price_and_freight(self):
        return (
            self.data['order_items']
            .groupby('order_id', as_index=False)
            .agg({'price': 'sum', 'freight_value': 'sum'})
        )

    def get_distance_seller_customer(self):
        data = self.data

        orders = data['orders']
        order_items = data['order_items']
        sellers = data['sellers']
        customers = data['customers']

        geo = data['geolocation'].copy()
        geo = geo.groupby('geolocation_zip_code_prefix', as_index=False).first()

        sellers_geo = sellers.merge(
            geo,
            how='left',
            left_on='seller_zip_code_prefix',
            right_on='geolocation_zip_code_prefix'
        )

        customers_geo = customers.merge(
            geo,
            how='left',
            left_on='customer_zip_code_prefix',
            right_on='geolocation_zip_code_prefix'
        )

        customers_sellers = (
            customers
            .merge(orders, on='customer_id')
            .merge(order_items, on='order_id')
            .merge(sellers, on='seller_id')
            [['order_id', 'customer_id', 'customer_zip_code_prefix',
              'seller_id', 'seller_zip_code_prefix']]
        )

        matching_geo = (
            customers_sellers
            .merge(sellers_geo, on='seller_id')
            .merge(customers_geo, on='customer_id', suffixes=('_seller', '_customer'))
            .dropna()
        )

        matching_geo['distance_seller_customer'] = matching_geo.apply(
            lambda row: haversine_distance(
                row['geolocation_lng_seller'],
                row['geolocation_lat_seller'],
                row['geolocation_lng_customer'],
                row['geolocation_lat_customer']
            ),
            axis=1
        )

        return (
            matching_geo
            .groupby('order_id', as_index=False)
            .agg({'distance_seller_customer': 'mean'})
        )

    def get_training_data(self, is_delivered=True, with_distance_seller_customer=False):

        training_set = (
            self.get_wait_time(is_delivered)
            .merge(self.get_review_score(), on='order_id')
            .merge(self.get_number_items(), on='order_id')
            .merge(self.get_number_sellers(), on='order_id')
            .merge(self.get_price_and_freight(), on='order_id')
        )

        if with_distance_seller_customer:
            training_set = training_set.merge(
                self.get_distance_seller_customer(),
                on='order_id'
            )

        return training_set.dropna()
