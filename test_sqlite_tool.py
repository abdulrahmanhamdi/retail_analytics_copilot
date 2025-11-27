from agent.tools.sqlite_tool import SQLiteTool

db = SQLiteTool("data/northwind.sqlite")

print("Tables:")
print(db.list_tables())

print("\nOrders columns:")
for col in db.get_table_columns("Orders"):
    print(col)

print("\nSample rows from Orders:")
res = db.execute_select("SELECT OrderID, CustomerID, OrderDate FROM Orders LIMIT 5;")
print(res)
