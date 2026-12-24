import datetime
from typing import List

# Product base class
class Product:
    def __init__(self, name: str, stock: int = 0, low_stock_threshold: int = 5):
        self.name = name
        self._stock = 0
        self.low_stock_threshold = low_stock_threshold
        self.stock = stock

    @property
    def stock(self) -> int:
        return self._stock

    @stock.setter
    def stock(self, value: int):
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"Stock value should be a non-negative value. Got: {value}")
        self._stock = value

    def add_stock(self, quantity):
        if quantity <= 0:
            raise ValueError(f"Quantity should be a positive integer. Got: {quantity}")
        self.stock += quantity
        print(f"Quantity {quantity} is added for {self.name}. New stock: {self.stock}")

    def remove_stock(self, quantity):
        if quantity <= 0:
            raise ValueError("Quantity should be a positive number.")
        elif(quantity > self.stock):
            raise ValueError("Not enough for the quantity available.")
        self.stock -= quantity
        print(f"{quantity} removed from {self.name}'s stock. Now, stock: {self.stock}")

    def is_low_stock(self):
        return self.stock <= self.low_stock_threshold
    
    def low_inventory_alerts(self):
        if self.stock == 0:
            print(f"ALERT! {self.name} is OUT OF STOCK!!")
        elif self.is_low_stock():
            print(f"ALERT! {self.name} is LOW! The current stock: {self.stock}! The threshold: {self.low_stock_threshold}!! BE AWARE!!")
        else:
            print(f"{self.name}'s stock is healthy. Stock: {self.stock}")

    def __str__(self) -> str:
        status = "OUT" if self.stock == 0 else ("LOW" if self.is_low_stock() else "OK")
        return f"{self.name}: stock={self.stock} [{status}]"

class ProductWithExpiryDate(Product):
    def __init__(self, name: str, stock: int, expiry_date: datetime.date, low_stock_threshold: int = 5):
        super().__init__(name, stock, low_stock_threshold)
        self.expiry_date = expiry_date

    def is_expired(self):
        return datetime.date.today() > self.expiry_date

    def days_until_expired(self):
        return (self.expiry_date - datetime.date.today()).days

    def check_if_expired(self):
        if self.is_expired():
            print(f"EXPIRED! {self.name} expired on {self.expiry_date}")
        else:
            print(f"{self.name} expires on {self.days_until_expired()} days ({self.expiry_date}) !")

    def __str__(self):
        base = super().__str__()
        expiry_status = "EXPIRED" if self.is_expired() else f"Expires on {self.expiry_date}"
        return f"{base} | {expiry_status}" 

class Inventory:
    def __init__(self):
        self.products: List[Product] = []

    def add_product(self, product: Product):
        self.products.append(product)

    def gen_report(self):
        print("\n" + "="*50)
        print("INVENTORY REPORT")
        print("="*50)
        if not self.products:
            print("No products in the inventory currently.")
            return
        for p in self.products:
            if isinstance(p, ProductWithExpiryDate):
                p.check_if_expired()
            p.low_inventory_alerts()
            print("-" * 40)
        print("="*50 + "\n")

# Demo
if __name__ == "__main__":
    inv = Inventory()

    # Apple -> Product
    apple = Product("Apple", stock = 10, low_stock_threshold = 3)
    inv.add_product(apple)
    
    # Milk -> ProductWithExpiryDate
    milk = ProductWithExpiryDate("Milk", stock = 5, expiry_date=datetime.date(2026, 12, 25))
    inv.add_product(milk)

    # Operations
    apple.add_stock(5)
    apple.remove_stock(10)
    milk.remove_stock(3)

    # Generate report
    inv.gen_report()

    # Milk
    print(milk)
    milk.check_if_expired()
